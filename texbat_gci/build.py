"""Build batches of GCI images from one TEXBAT preamble extraction run."""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .files import run_directory, write_json

BINS = 64
BOUNDARY = 15_000


def count_grid(iq):
    normalized = (np.clip(iq, -BOUNDARY, BOUNDARY) + BOUNDARY) / (2 * BOUNDARY)
    bins = np.floor(normalized * BINS).astype(int)
    row = np.maximum(BINS - bins[:, 1], 1) - 1
    col = np.minimum(bins[:, 0] + 1, BINS) - 1
    counts = np.zeros((BINS, BINS), dtype=np.int64)
    np.add.at(counts, (row, col), 1)
    return counts


def to_grayscale(counts, white_threshold):
    ratio = np.clip(counts / white_threshold, 0, 1)
    return np.floor(255 * ratio + 0.5).astype(np.uint8)


def read_preamble(folder, entry, expected_count):
    path = (folder / entry["file"]).resolve()
    if not path.is_relative_to(folder) or entry["iq_pairs"] != expected_count:
        raise ValueError(f"Invalid path or sample count in the manifest: {entry['file']}")
    with path.open("r", encoding="utf-8") as stream:
        if stream.readline().strip() != "i,q":
            raise ValueError(f"Expected i,q header in {path}")
        iq = np.loadtxt(stream, delimiter=",", ndmin=2)
    if iq.shape != (expected_count, 2) or not np.isfinite(iq).all():
        raise ValueError(f"Expected {expected_count} finite I/Q pairs in {path}")
    return iq


def build(input_run, output_root, k, count, t):
    input_run = input_run.resolve()
    with (input_run / "run_summary.json").open(encoding="utf-8") as stream:
        source = json.load(stream)
    if source["schema_version"] != 1:
        raise ValueError("Unsupported extraction manifest version.")
    expected_count = source["iq_pairs_per_preamble"]
    if not isinstance(expected_count, int) or expected_count < 1:
        raise ValueError("Expected a positive I/Q count per preamble.")
    white = t * expected_count * k
    output = run_directory(output_root, f"_k{k}_n{count}")
    summary = {
        "schema_version": 1,
        "input_run": str(input_run),
        "k": k,
        "target_per_prn": count,
        "t": t,
        "white_threshold": white,
        "iq_pairs_per_preamble": expected_count,
        "axis_bounds": [-BOUNDARY, BOUNDARY],
        "grid_size": BINS,
        "prns": {},
    }
    for prn, record in sorted(source["prns"].items()):
        if re.fullmatch(r"PRN_(0[1-9]|[12][0-9]|3[0-2])", prn) is None:
            raise ValueError(f"Unexpected PRN directory: {prn}")
        entries = sorted(record["preambles"], key=lambda entry: entry["start_sample"])
        if any(b["start_sample"] <= a["start_sample"] for a, b in zip(entries, entries[1:])):
            raise ValueError(f"Duplicate preamble times for {prn}")
        available = len(entries)
        actual = min(count, available // k)
        images = []
        prn_dir = output / prn
        if actual:
            prn_dir.mkdir()
        for index in range(actual):
            group = entries[index * k : (index + 1) * k]
            iq = np.concatenate([read_preamble(input_run, entry, expected_count) for entry in group])
            counts = count_grid(iq)
            png = prn_dir / f"gci_{index + 1:04d}.png"
            csv = png.with_name(png.stem + "_counts.csv")
            Image.fromarray(to_grayscale(counts, white)).save(png)
            np.savetxt(csv, counts, fmt="%d", delimiter=",")
            times = [entry["start_sample"] / source["sample_rate_hz"] for entry in group]
            images.append({
                "png": png.relative_to(output).as_posix(),
                "counts": csv.relative_to(output).as_posix(),
                "preambles": [entry["file"] for entry in group],
                "start_seconds": times,
                "gaps_seconds": [b - a for a, b in zip(times, times[1:])],
                "iq_pairs": len(iq),
                "nonempty_bins": int(np.count_nonzero(counts)),
                "clipped_pairs": int(np.count_nonzero(np.any(np.abs(iq) > BOUNDARY, axis=1))),
            })
        remaining = available - actual * k
        reason = "insufficient_preambles" if actual < count else "target_reached"
        summary["prns"][prn] = {
            "available_preambles": available,
            "generated": actual,
            "unused_preambles": remaining,
            "status": reason,
            "images": images,
        }
        print(f"{prn}: generated {actual}/{count} GCI, used {actual * k}/{available} preambles, "
              f"left {remaining} unused ({reason}).")
    write_json(output / "run_summary.json", summary)
    if not source["prns"]:
        print("The extraction run has no acquired PRNs.")
    print(f"Summary: {output / 'run_summary.json'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_run", type=Path, help="Extraction directory containing run_summary.json")
    parser.add_argument("--k", type=int, default=1, help="Preambles per GCI (default: 1)")
    parser.add_argument("--count", type=int, required=True, help="Target number of GCIs per PRN")
    parser.add_argument("--t", type=float, default=0.5, help="Fraction of total points giving white (default: 0.5)")
    parser.add_argument("--output-root", type=Path, default=Path("gci_runs"))
    args = parser.parse_args()
    if args.k < 1 or args.count < 1:
        parser.error("--k and --count must be positive integers.")
    if not math.isfinite(args.t) or not 0 < args.t <= 1:
        parser.error("--t must be in (0, 1].")
    try:
        build(args.input_run, args.output_root, args.k, args.count, args.t)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"GCI generation failed: {error}\n")


if __name__ == "__main__":
    main()
