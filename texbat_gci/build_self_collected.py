"""Build GCI images directly from the authors' self-collected .dat files."""

import argparse
from ast import literal_eval
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re

import numpy as np

from .files import run_directory, write_json
from .images import BINS, SELF_COLLECTED_BOUNDARY, add_build_options, save_gci, validate_build_options

IQ_PAIRS = 160
WINDOWS_OUTPUT_ROOT = Path(
    "D:/2030/GCI复现/数据集/Post-despreading preamble data of GPS satellites/"
    "Post-despreading preamble data of GPS satellites/gci_runs"
)
DAT_NAME = re.compile(r"prn_(\d+)_(\d{8})\.dat", re.IGNORECASE)
RECORD_START = re.compile(r"#\{Time:|^\s*Time:")
IQ_FIELD = "Preamble prompt IQ:"


@dataclass(frozen=True)
class Preamble:
    time: datetime
    line: int
    iq: np.ndarray


def dat_records(path):
    """Keep record boundaries even when a new header follows a truncated array."""
    current = None
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            marker = RECORD_START.search(line)
            if current is not None:
                prefix = line[:marker.start()] if marker else line
                prefix = prefix.strip()
                if prefix.startswith(IQ_FIELD):
                    current[2].append(prefix.removeprefix(IQ_FIELD).strip())
            if marker:
                if current is not None:
                    yield current
                current = (line_number, line[marker.end():].strip(), [])
    if current is not None:
        yield current


def load_preambles(path, *, lines=None):
    valid, skipped = [], []
    for line, timestamp, fields in dat_records(path):
        if lines is not None and line not in lines:
            continue
        try:
            if len(fields) != 1:
                raise ValueError("Expected one Preamble prompt IQ field.")
            time = datetime.strptime(timestamp, "%a %b %d %H:%M:%S %Y")
            iq = np.asarray(literal_eval(fields[0]), dtype=np.float64)
            if iq.shape != (IQ_PAIRS, 2) or not np.isfinite(iq).all():
                raise ValueError(f"Expected {IQ_PAIRS} finite I/Q pairs.")
        except (SyntaxError, TypeError, ValueError, OverflowError) as error:
            reason = "Truncated or malformed I/Q array." if isinstance(error, SyntaxError) else str(error)
            skipped.append({"line": line, "time": timestamp, "reason": reason})
            continue
        valid.append(Preamble(time, line, iq))
    if not valid and not skipped:
        skipped.append({"line": None, "time": None, "reason": "No preamble records found."})
    return sorted(valid, key=lambda record: (record.time, record.line)), skipped


def find_inputs(input_path, mode):
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = [path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() == ".dat"]
    else:
        raise ValueError(f"Input does not exist: {input_path}")
    grouped = {}
    for path in sorted(paths, key=lambda item: item.name.casefold()):
        match = DAT_NAME.fullmatch(path.name)
        if match is None or not 1 <= int(match[1]) <= 32:
            raise ValueError(f"Expected a GPS DAT file named prn_<1–32>_<YYYYMMDD>.dat: {path.name}")
        grouped.setdefault(int(match[1]), []).append((match[2], path))
    if not grouped:
        raise ValueError(f"No .dat files found in {input_path}")
    if mode == "authentic" and len(grouped) > 1:
        raise ValueError("Authentic mode requires a single PRN. Select a PRN folder or one .dat file.")
    return {prn: [path for _, path in sorted(items)] for prn, items in sorted(grouped.items())}


def build_self_collected(input_path, output_root, mode, k, count, t, a):
    grouped = find_inputs(input_path, mode)
    output = run_directory(output_root, f"_{mode}_k{k}_n{count}_a{a:g}_t{t:g}")
    boundary = SELF_COLLECTED_BOUNDARY
    white = t * IQ_PAIRS * k
    summary = {
        "schema_version": 1,
        "dataset": "self_collected",
        "mode": mode,
        "input_path": str(input_path.resolve()),
        "k": k,
        "target_per_prn": count,
        "a": a,
        "t": t,
        "white_threshold": white,
        "iq_pairs_per_preamble": IQ_PAIRS,
        "axis_bounds": [-boundary, boundary],
        "grid_size": BINS,
        "prns": {},
    }
    for prn, paths in grouped.items():
        name = f"PRN_{prn:02d}"
        images, files = [], []
        for path in paths:
            preambles, skipped = load_preambles(path)
            groups_available, remainder = divmod(len(preambles), k)
            generated = min(count - len(images), groups_available)
            for start in range(0, generated * k, k):
                group = preambles[start : start + k]
                iq = np.concatenate([p.iq for p in group])
                image = save_gci(iq, output, name, len(images) + 1, boundary=boundary, white=white, a=a)
                image.update({
                    "source_file": path.name,
                    "source_lines": [p.line for p in group],
                    "start_times": [p.time.isoformat() for p in group],
                    "gaps_seconds": [(later.time - earlier.time).total_seconds()
                                     for earlier, later in zip(group, group[1:])],
                })
                images.append(image)
            files.append({
                "file": path.name,
                "valid_preambles": len(preambles),
                "skipped": skipped,
                "generated": generated,
                "unused_file_tail": remainder,
                "unused_target_limit": (groups_available - generated) * k,
            })
        valid = sum(file["valid_preambles"] for file in files)
        tail = sum(file["unused_file_tail"] for file in files)
        limited = sum(file["unused_target_limit"] for file in files)
        skipped = sum(len(file["skipped"]) for file in files)
        status = "insufficient_file_local_groups" if len(images) < count else "target_reached"
        summary["prns"][name] = {
            "available_preambles": valid,
            "skipped_records": skipped,
            "generated": len(images),
            "unused_preambles": tail + limited,
            "unused_file_tail": tail,
            "unused_target_limit": limited,
            "status": status,
            "images": images,
            "files": files,
        }
        print(f"{name}: generated {len(images)}/{count} GCI from {valid} valid preambles; "
              f"{tail} in incomplete file-local groups, {limited} unused at target limit, {skipped} skipped ({status}).")
    write_json(output / "run_summary.json", summary)
    print(f"Summary: {output / 'run_summary.json'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One .dat file or a folder of .dat files (non-recursive)")
    parser.add_argument("--mode", choices=("authentic", "spoofed"), required=True)
    add_build_options(parser)
    parser.add_argument("--output-root", type=Path, help="Override the output folder")
    args = parser.parse_args()
    validate_build_options(parser, args)
    parent = args.input if args.input.is_dir() else args.input.parent
    default_root = WINDOWS_OUTPUT_ROOT if os.name == "nt" else parent / "gci_runs"
    try:
        build_self_collected(args.input, args.output_root or default_root, args.mode, args.k, args.count, args.t, args.a)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Self-collected GCI generation failed: {error}\n")


if __name__ == "__main__":
    main()
