"""Render epoch diagnostics on a headless training machine."""

from matplotlib.figure import Figure
import numpy as np


def plot_curves(directory, best_epoch):
    losses = np.genfromtxt(directory / "losses.csv", names=True, delimiter=",", ndmin=1)
    validation = np.genfromtxt(directory / "validation.csv", names=True, delimiter=",", ndmin=1)
    figure = Figure(figsize=(11, 7), layout="constrained")
    figure.suptitle(f"Best validation ROC AUC at epoch {best_epoch}")
    panels = [
        (losses, "generator", "Generator loss", "#14679b"),
        (losses, "discriminator", "Discriminator loss", "#14679b"),
        (validation, "auc", "Validation ROC AUC", "#00785e"),
        (validation, "f1", "Validation F1 at each epoch's threshold", "#00785e"),
    ]
    for axis, (data, field, title, color) in zip(figure.subplots(2, 2).flat, panels):
        axis.plot(data["epoch"], data[field], color=color, linewidth=1.5)
        axis.axvline(best_epoch, color="#b65019", linestyle="--", linewidth=1)
        axis.scatter(best_epoch, data[field][best_epoch - 1], color="#b65019", zorder=3)
        axis.set(title=title, xlabel="Epoch")
        if field in ("auc", "f1"):
            axis.set_ylim(-0.02, 1.02)
        elif field == "discriminator":
            axis.set_yscale("symlog", linthresh=1e-5)
        axis.grid(axis="y", alpha=0.2)
    figure.savefig(directory / "training_curves.png", dpi=160)
