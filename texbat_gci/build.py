"""Build batches of GCI images from one TEXBAT preamble extraction run."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .files import run_directory, write_json
from .images import BINS, BOUNDARY, add_build_options, save_gci, validate_build_options
from .images import count_grid as count_grid, to_grayscale as to_grayscale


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


def build(input_run, output_root, k, count, t, a=1.0):
    input_run = input_run.resolve()
    with (input_run / "run_summary.json").open(encoding="utf-8") as stream:
        source = json.load(stream)
    if source["schema_version"] != 1:
        raise ValueError("Unsupported extraction manifest version.")
    expected_count = source["iq_pairs_per_preamble"]
    if not isinstance(expected_count, int) or expected_count < 1:
        raise ValueError("Expected a positive I/Q count per preamble.")
    white = t * expected_count * k
    output = run_directory(output_root, f"_k{k}_n{count}_a{a:g}_t{t:g}")
    summary = {
        "schema_version": 1,
        "input_run": str(input_run),
        "k": k,
        "target_per_prn": count,
        "t": t,
        "a": a,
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
        for index in range(actual):
            group = entries[index * k : (index + 1) * k]
            iq = np.concatenate([read_preamble(input_run, entry, expected_count) for entry in group])
            image = save_gci(iq, output, prn, index + 1, boundary=BOUNDARY, white=white, a=a)
            times = [entry["start_sample"] / source["sample_rate_hz"] for entry in group]
            images.append({
                **image,
                "preambles": [entry["file"] for entry in group],
                "start_seconds": times,
                "gaps_seconds": [later - earlier for earlier, later in zip(times, times[1:])],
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
    add_build_options(parser)
    parser.add_argument("--output-root", type=Path, default=Path("gci_runs"))
    args = parser.parse_args()
    validate_build_options(parser, args)
    try:
        build(args.input_run, args.output_root, args.k, args.count, args.t, args.a)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"GCI generation failed: {error}\n")


if __name__ == "__main__":
    main()
