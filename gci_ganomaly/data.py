"""Prepare and read sample manifests from the existing GCI output directories."""

import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath

import numpy as np

SPLITS = ("train", "validation", "test")
LABELS = ("authentic", "spoofed", "unlabeled")
FEATURE_FIELDS = ("k", "a", "iq_pairs_per_preamble", "axis_bounds", "grid_size")
PREAMBLE_SECONDS = 0.160
INPUT_MAPPING = "count_fraction_to_minus_one_plus_one"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_key(path):
    # Source files need not be present on the training computer.
    if PureWindowsPath(path).is_absolute():
        return PureWindowsPath(path).as_posix().casefold()
    return Path(path).resolve().as_posix()


def numeric_time(value, dataset):
    if dataset == "self_collected":
        time = datetime.fromisoformat(value)
        if time.tzinfo is not None:
            raise ValueError("Self-collected timestamps must match the timezone-free DAT timestamps.")
        return (time - datetime(1970, 1, 1)).total_seconds()
    seconds = float(value)
    if not math.isfinite(seconds):
        raise ValueError("TEXBAT timestamps must be finite seconds from the recording start.")
    return seconds


def settings_for(summary):
    settings = {field: summary[field] for field in FEATURE_FIELDS if field in summary}
    settings["a"] = settings.get("a", 1.0)  # Manifests generated before the gain option.
    settings["dataset"] = summary.get("dataset", "texbat")
    settings["input_mapping"] = INPUT_MAPPING
    if settings["dataset"] not in ("texbat", "self_collected") or settings.get("grid_size") != 64:
        raise ValueError("Expected a supported dataset and a 64 by 64 GCI.")
    return settings


def samples_from_run(run, selection):
    summary = read_json(run / "run_summary.json")
    if summary["schema_version"] != 1:
        raise ValueError(f"Unknown GCI run summary version: {run}")
    settings = settings_for(summary)
    dataset = settings["dataset"]
    if dataset == "self_collected":
        if selection["label"] not in (summary["mode"], "unlabeled"):
            raise ValueError(f"Label conflicts with this self-collected run's mode: {run}")
        input_path = summary["input_path"]
        input_directory = input_path.replace("\\", "/")
        if input_directory.lower().endswith(".dat"):
            input_directory = input_directory.rpartition("/")[0]
    else:
        raw = read_json(Path(summary["input_run"]) / "run_summary.json")
        recording = source_key(raw["recording"])

    specified = bool(selection.get("start") or selection.get("end"))
    if specified and not (selection.get("start") and selection.get("end")):
        raise ValueError("Provide both start and end for a time-restricted selection.")
    start, end = [numeric_time(selection[key], dataset) for key in ("start", "end")] if specified else (-math.inf, math.inf)
    if start >= end:
        raise ValueError("Selection start must precede end.")

    samples = []
    for prn, record in summary["prns"].items():
        for image in record["images"]:
            if dataset == "self_collected":
                recording = source_key(f"{input_directory}/{image['source_file']}")
                times = image["start_times"]
            else:
                times = image["start_seconds"]
            if len(times) != settings["k"]:
                raise ValueError(f"Unexpected preamble count for {image['counts']}")
            positions = [numeric_time(time, dataset) for time in times]
            if min(positions) < start or max(positions) + PREAMBLE_SECONDS > end:
                continue
            counts_path = (run / image["counts"]).resolve()
            if not counts_path.is_relative_to(run) or not counts_path.is_file():
                raise ValueError(f"Missing or invalid count matrix: {image['counts']}")
            expected_pairs = settings["k"] * settings["iq_pairs_per_preamble"]
            if image["iq_pairs"] != expected_pairs:
                raise ValueError(f"Unexpected I/Q point count for {image['counts']}")
            samples.append({
                "counts": str(counts_path), "split": selection["split"], "label": selection["label"],
                "source": recording, "prn": prn, "preamble_starts": times, "iq_pairs": expected_pairs,
            })
    if not samples:
        raise ValueError(f"No matching GCIs for {selection['split']}/{selection['label']} in {run}")
    return settings, samples, (start, end)


def prepare(selection_file):
    samples, identities, paths, source_ranges = [], set(), set(), {}
    settings = None
    with selection_file.open(encoding="utf-8-sig", newline="") as stream:
        selections = csv.DictReader(stream)
        if not {"split", "label", "run"} <= set(selections.fieldnames or []):
            raise ValueError("Selection CSV must contain split,label,run columns.")
        for row in selections:
            selection = {key: (row.get(key) or "").strip() for key in ("split", "label", "run", "start", "end")}
            split, label = selection["split"], selection["label"]
            if split not in SPLITS or label not in LABELS or not selection["run"]:
                raise ValueError(f"Invalid split, label, or run on line {selections.line_num}.")
            if split == "train" and label != "authentic":
                raise ValueError("Only authentic GCI may be used for training.")
            run = (selection_file.parent / selection["run"]).resolve()
            current, entries, (start, end) = samples_from_run(run, selection)
            if settings is not None and current != settings:
                raise ValueError(f"Incompatible dataset or GCI parameters in {run}. Keep dataset, k, a, grid and point count fixed.")
            settings = current
            for source in {item["source"] for item in entries}:
                ranges = source_ranges.setdefault(source, [])
                if any(split != other and max(start, lo) < min(end, hi) for other, lo, hi in ranges):
                    raise ValueError(f"One source is shared across splits without disjoint time ranges: {source}")
                ranges.append((split, start, end))
            for item in entries:
                starts = item["preamble_starts"]
                keys = {(item["source"], item["prn"], time) for time in starts}
                if item["counts"] in paths or len(keys) != len(starts) or identities.intersection(keys):
                    raise ValueError(f"A preamble or GCI was selected more than once: {item['counts']}")
                identities.update(keys)
                paths.add(item["counts"])
                samples.append(item)
    if not samples:
        raise ValueError("No GCI samples were selected.")
    return {"schema_version": 1, "settings": settings, "samples": samples}


def load_manifest(path):
    contents = path.read_bytes()
    manifest = json.loads(contents)
    if manifest["schema_version"] != 1 or manifest["settings"]["input_mapping"] != INPUT_MAPPING:
        raise ValueError("Unsupported model data manifest.")
    return manifest, hashlib.sha256(contents).hexdigest()


def read_counts(sample):
    counts = np.loadtxt(sample["counts"], dtype=np.float64, delimiter=",")
    if (
        counts.shape != (64, 64) or not np.isfinite(counts).all()
        or np.any(counts < 0) or np.any(counts != np.floor(counts))
        or sample["iq_pairs"] <= 0 or counts.sum() != sample["iq_pairs"]
    ):
        raise ValueError(f"Expected a valid 64 by 64 nonnegative integer count matrix: {sample['counts']}")
    return counts


class CountDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        counts = read_counts(sample)
        return (2 * counts / sample["iq_pairs"] - 1).astype(np.float32)[None, :, :]
