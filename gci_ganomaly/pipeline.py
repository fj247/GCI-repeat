"""Training, scoring and threshold-based evaluation."""

import csv
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader

from .data import CountDataset, load_manifest
from .model import (
    COSINE_EPS, Discriminator, Generator, anomaly_score,
    discriminator_loss, generator_losses, initialize_weights,
)

LOSS_WEIGHTS = (50.0, 1.0, 1.0)
ADAM_BETAS = (0.5, 0.999)
CHECKPOINT_VERSION = 1


def write_json(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def new_run(root):
    directory = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True)
    return directory


def runtime_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if name == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return torch.device(name)


def train_batch(image, generator, discriminator, generator_optimizer, discriminator_optimizer):
    reconstruction, latent, reconstructed_latent = generator(image)
    discriminator.train().requires_grad_(True)
    discriminator_optimizer.zero_grad(set_to_none=True)
    real_logits, fake_logits = discriminator(torch.cat((image, reconstruction.detach()))).chunk(2)
    d_loss = discriminator_loss(real_logits, fake_logits)
    d_loss.backward()
    discriminator_optimizer.step()

    discriminator.eval().requires_grad_(False)
    generator_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        real_features = discriminator.features(image)
    fake_features = discriminator.features(reconstruction)
    losses = generator_losses(image, reconstruction, latent, reconstructed_latent, real_features, fake_features)
    g_loss = sum(weight * loss for weight, loss in zip(LOSS_WEIGHTS, losses))
    g_loss.backward()
    generator_optimizer.step()
    return [float(loss.detach()) for loss in (g_loss, d_loss, *losses)]


def save_checkpoint(path, generator, discriminator, configuration, epoch, validation):
    pending = path.with_suffix(".tmp")
    try:
        torch.save({
            "version": CHECKPOINT_VERSION,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "config": configuration,
            "epoch": epoch,
            "validation": validation,
        }, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def validation_metrics(samples, generator, device, batch_size):
    # Freeze batch normalization even when the validation set has a short final batch.
    generator.eval()
    try:
        rows = score_samples(samples, generator, device, batch_size)
    finally:
        generator.train()
    scores, labels = scores_and_labels(rows)
    threshold, _ = choose_threshold(scores, labels)
    return {"threshold": threshold, **test_metrics(scores, labels, threshold)}


def train(args):
    manifest, digest = load_manifest(args.manifest)
    samples = [sample for sample in manifest["samples"] if sample["split"] == "train"]
    if not samples or any(sample["label"] != "authentic" for sample in samples):
        raise ValueError("Training requires at least one GCI and only authentic training inputs.")
    validation = []
    if args.validate:
        validation = [s for s in manifest["samples"] if s["split"] == "validation"]
        if {s["label"] for s in validation} != {"authentic", "spoofed"}:
            raise ValueError("Per-epoch validation requires both authentic and spoofed validation samples with known labels.")
    device = runtime_device(args.device)
    torch.manual_seed(args.seed)
    loader = DataLoader(
        CountDataset(samples), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    generator = Generator().apply(initialize_weights).to(device)
    discriminator = Discriminator().apply(initialize_weights).to(device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=ADAM_BETAS)
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=ADAM_BETAS)
    directory = new_run(args.output_root)
    configuration = {
        "manifest_sha256": digest,
        "manifest": str(args.manifest.resolve()),
        "feature_settings": manifest["settings"],
        "train_samples": len(samples),
        "validation_samples": len(validation),
        "select_by_validation_auc": args.validate,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "adam_betas": ADAM_BETAS,
        "loss_weights": dict(zip(("contextual", "encoding", "adversarial"), LOSS_WEIGHTS)),
        "model": "table_I_binary_discriminator",
        "contextual_reduction": "mean_pixel_absolute_error",
        "adversarial_reduction": "mean_real_distance_to_mean_fake_features",
        "weight_initialization": "dcgan_normal_0.02",
        "cosine_epsilon": COSINE_EPS,
        "discriminator_output": ["original", "reconstructed"],
        "generator_step_discriminator_batch_norm": "frozen",
    }
    write_json(directory / "config.json", configuration)
    write_json(directory / "data_manifest.json", manifest)
    print(f"Training output: {directory}", flush=True)
    best = None
    metrics = None
    progress_auc = -np.inf
    stale_epochs = 0
    validation_log = nullcontext()
    if validation:
        validation_log = (directory / "validation.csv").open("x", encoding="utf-8", newline="")
    with validation_log as log, (directory / "losses.csv").open("x", encoding="utf-8", newline="") as stream:
        if validation:
            fields = ["epoch", "threshold", "auc", "accuracy", "tpr", "fpr", "f1", "tp", "tn", "fp", "fn"]
            validation_writer = csv.DictWriter(log, fieldnames=fields)
            validation_writer.writeheader()
        writer = csv.writer(stream)
        writer.writerow(["epoch", "generator", "discriminator", "contextual", "encoding", "adversarial"])
        for epoch in range(1, args.epochs + 1):
            totals = np.zeros(5)
            for batch in loader:
                losses = train_batch(batch.to(device), generator, discriminator, g_optimizer, d_optimizer)
                if not np.isfinite(losses).all():
                    raise ValueError(f"Nonfinite loss at epoch {epoch}. See the saved training configuration.")
                totals += np.asarray(losses) * len(batch)
            averages = totals / len(samples)
            writer.writerow([epoch, *averages])
            stream.flush()
            message = f"Epoch {epoch}/{args.epochs}  G={averages[0]:.6g}  D={averages[1]:.6g}"
            if validation:
                metrics = validation_metrics(validation, generator, device, args.batch_size)
                validation_writer.writerow({"epoch": epoch, **metrics})
                log.flush()
                auc = metrics["auc"]
                message += f"  val_AUC={auc:.5f}  val_F1={metrics['f1']:.5f}  val_FPR={metrics['fpr']:.5f}"
                # Keep the true maximum even when the gain is too small to reset patience.
                if best is None or auc > best["auc"]:
                    best = {"epoch": epoch, **metrics}
                    save_checkpoint(directory / "best.pt", generator, discriminator, configuration, epoch, metrics)
                    message += "  *best"
                if auc > progress_auc and auc >= progress_auc + args.min_delta:
                    progress_auc = auc
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            print(message, flush=True)
            if args.patience and stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch} after {stale_epochs} epochs without sufficient AUC gain.")
                break
    checkpoint = directory / "model.pt"
    save_checkpoint(checkpoint, generator, discriminator, configuration, epoch, metrics)
    if best is not None:
        write_json(directory / "training_summary.json", {
            "best": best, "last": {"epoch": epoch, **metrics},
            "stopped_early": epoch < args.epochs,
        })
        print(f"Best checkpoint (epoch {best['epoch']}, AUC={best['auc']:.5f}): {directory / 'best.pt'}")
        try:
            from .curves import plot_curves
            plot_curves(directory, best["epoch"])
        except (ImportError, OSError) as error:
            print(f"Could not plot training curves: {error}. Metrics are available in the CSV files.")
    print(f"Checkpoint: {checkpoint}")
    return checkpoint


def load_generator(path, manifest, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported GCI-GANomaly checkpoint.")
    config = checkpoint["config"]
    if config["feature_settings"] != manifest["settings"]:
        raise ValueError("GCI settings do not match the model training configuration.")
    model = Generator()
    model.load_state_dict(checkpoint["generator"])
    return model.to(device).eval(), config


@torch.inference_mode()
def score_samples(samples, model, device, batch_size):
    # Do not advance training's global RNG when running per-epoch validation.
    loader = DataLoader(CountDataset(samples), batch_size=batch_size, generator=torch.Generator())
    rows = []
    position = 0
    for images in loader:
        images = images.to(device)
        reconstruction, latent, reconstructed_latent = model(images)
        scores = anomaly_score(latent, reconstructed_latent)
        if not torch.isfinite(scores).all() or not torch.isfinite(reconstruction).all():
            raise ValueError("Checkpoint produced nonfinite scores or reconstructions.")
        pixel_error = (reconstruction - images).abs().flatten(1)
        occupied = (images > -1).flatten(1)
        occupied_error = (pixel_error * occupied).sum(1) / occupied.sum(1)
        for score, global_l1, occupied_l1 in zip(scores.cpu(), pixel_error.mean(1).cpu(), occupied_error.cpu()):
            rows.append({
                **samples[position],
                "score": float(score),
                "mean_absolute_reconstruction_error": float(global_l1),
                "occupied_bin_absolute_reconstruction_error": float(occupied_l1),
            })
            position += 1
    return rows


def write_scores(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "preamble_starts": json.dumps(row["preamble_starts"], ensure_ascii=False)})


def scores_and_labels(rows):
    scores = np.asarray([row["score"] for row in rows], dtype=float)
    labels = np.asarray([row["label"] == "spoofed" for row in rows], dtype=bool)
    return scores, labels


def choose_threshold(scores, labels):
    # Eq. (13) uses 'score > threshold'. Include the candidate below the minimum.
    order = np.argsort(scores)
    values, ordered_labels = scores[order], labels[order]
    accepted = np.flatnonzero(np.r_[values[:-1] != values[1:], True]) + 1
    thresholds = np.r_[np.nextafter(values[0], -np.inf), values[accepted - 1]]
    predicted_positive = len(values) - np.r_[0, accepted]
    true_positive = labels.sum() - np.r_[0, ordered_labels.cumsum()[accepted - 1]]
    f1 = 2 * true_positive / (predicted_positive + labels.sum())
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best]), float(f1[best])


def test_metrics(scores, labels, threshold):
    predicted = scores > threshold
    tp = int(np.sum(predicted & labels))
    tn = int(np.sum(~predicted & ~labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "accuracy": (tp + tn) / len(labels),
        "tpr": tp / (tp + fn),
        "fpr": fp / (tn + fp),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def balanced_test(samples, seed):
    classes = [[index for index, item in enumerate(samples) if item["label"] == label]
               for label in ("authentic", "spoofed")]
    count = min(map(len, classes))
    if count == 0:
        raise ValueError("Test requires both authentic and spoofed GCI.")
    rng = np.random.default_rng(seed)
    indices = sorted(index for group in classes for index in rng.choice(group, count, replace=False))
    return [samples[index] for index in indices]


def run_inference(args):
    manifest, digest = load_manifest(args.manifest)
    device = runtime_device(args.device)
    model, config = load_generator(args.checkpoint, manifest, device)
    if args.command == "score":
        samples = [sample for sample in manifest["samples"] if sample["split"] == args.split]
        if not samples:
            raise ValueError(f"No {args.split} samples in manifest.")
        rows = score_samples(samples, model, device, args.batch_size)
        write_scores(args.output, rows)
        print(f"Scored {len(rows)} GCI: {args.output}")
        return
    if config["manifest_sha256"] != digest:
        raise ValueError("Evaluation requires the same prepared manifest used for training.")
    validation = [sample for sample in manifest["samples"] if sample["split"] == "validation"]
    test = [sample for sample in manifest["samples"] if sample["split"] == "test"]
    for name, samples in (("Validation", validation), ("Test", test)):
        if {item["label"] for item in samples} != {"authentic", "spoofed"}:
            raise ValueError(f"{name} requires labeled authentic and spoofed samples. Use score for unlabeled data.")
    before_balance = len(test)
    if not args.unbalanced_test:
        test = balanced_test(test, args.seed)
    validation_rows = score_samples(validation, model, device, args.batch_size)
    test_rows = score_samples(test, model, device, args.batch_size)
    threshold, validation_f1 = choose_threshold(*scores_and_labels(validation_rows))
    report = {
        "threshold": threshold, "validation_f1": validation_f1,
        "validation_samples": len(validation), "test_samples_before_balance": before_balance,
        "test_samples": len(test), "balanced_test": not args.unbalanced_test,
        "seed": args.seed, "feature_settings": manifest["settings"], "manifest_sha256": digest,
        "checkpoint": str(args.checkpoint.resolve()),
        **test_metrics(*scores_and_labels(test_rows), threshold),
    }
    output = new_run(args.output_root)
    write_scores(output / "validation_scores.csv", validation_rows)
    write_scores(output / "test_scores.csv", test_rows)
    write_json(output / "metrics.json", report)
    print(f"Metrics: {output / 'metrics.json'}")
