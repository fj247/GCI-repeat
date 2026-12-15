"""Build a fixed-quota, source-aware dataset from the authors' D1 DAT files (k=1, a=1)."""

import argparse
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from random import Random

from texbat_gci.build_self_collected import DAT_NAME, IQ_PAIRS, dat_records, load_preambles
from texbat_gci.files import run_directory, write_json
from texbat_gci.images import BINS, SELF_COLLECTED_BOUNDARY as BOUNDARY, save_gci

from .data import PREAMBLE_SECONDS, SPLITS, prepare

TARGETS = {"train": 2400, "validation": 300, "test": 300}
END_OFFSET = timedelta(seconds=PREAMBLE_SECONDS)


@dataclass(frozen=True)
class DatFile:
    path: Path
    prn: int
    date: str


@dataclass(frozen=True)
class Sample:
    path: Path
    prn: int
    line: int
    time: datetime


@dataclass(frozen=True)
class Window:
    path: Path
    batch: str
    start: datetime
    end: datetime

    def includes(self, sample):
        return self.start <= sample.time and sample.time + END_OFFSET <= self.end


def find_dat(root):
    files = []
    seen = set()
    for path in sorted(root.rglob("*")):
        name = DAT_NAME.fullmatch(path.name)
        if name is None or not path.is_file() or not 1 <= int(name[1]) <= 32:
            continue
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"DAT resolves outside its input directory: {path}")
        if path not in seen:
            files.append(DatFile(path, int(name[1]), name[2]))
            seen.add(path)
    if not files:
        raise ValueError(f"No extracted prn_<number>_<YYYYMMDD>.dat files under {root}")
    return files


def inventory(roots, output):
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("label", "path", "prn", "file_date", "timestamped_records", "first_time", "last_time"))
        for label, root in roots.items():
            for record in find_dat(root):
                times = []
                for _, timestamp, _ in dat_records(record.path):
                    try:
                        times.append(datetime.strptime(timestamp, "%a %b %d %H:%M:%S %Y"))
                    except ValueError:
                        continue
                writer.writerow((label, record.path.relative_to(root).as_posix(), record.prn, record.date,
                                 len(times), min(times).isoformat() if times else "",
                                 max(times).isoformat() if times else ""))
    print(f"Inventory: {output} (counts are timestamp headers, before I/Q validation)")


def naive_time(value):
    time = datetime.fromisoformat(value)
    if time.tzinfo is not None:
        raise ValueError("Use DAT clock times without a timezone offset.")
    return time


def overlaps(a, b):
    return max(a.start, b.start) < min(a.end, b.end)


def read_plan(path, spoof_root):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    targets = TARGETS | config.get("targets", {})
    if set(targets) != set(SPLITS) or any(type(n) is not int or n < 1 for n in targets.values()):
        raise ValueError("targets must specify positive integer GCI counts for train, validation, test.")
    dates = {}
    for split in SPLITS:
        selected = config["authentic_dates"][split]
        if not isinstance(selected, list) or not selected:
            raise ValueError(f"Provide at least one authentic date for {split}.")
        for date in selected:
            if datetime.strptime(date, "%Y%m%d").strftime("%Y%m%d") != date or date in dates:
                raise ValueError(f"Invalid or repeated authentic date: {date}")
            dates[date] = split

    windows = {}
    for split in ("validation", "test"):
        windows[split] = []
        for rule in config["spoofed"][split]:
            source = (spoof_root / rule["path"]).resolve()
            if not source.is_relative_to(spoof_root) or not source.exists():
                raise ValueError(f"Invalid spoofed plan path: {source}")
            batch = rule["batch"].strip()
            start = naive_time(rule["start"]) if "start" in rule else datetime.min
            end = naive_time(rule["end"]) if "end" in rule else datetime.max
            if not batch or start >= end or ("start" in rule) != ("end" in rule):
                raise ValueError("A spoofed rule needs a batch and either two ordered times or neither.")
            windows[split].append(Window(source, batch, start, end))
        if not windows[split]:
            raise ValueError(f"Provide at least one spoofed rule for {split}.")
    for a in windows["validation"]:
        for b in windows["test"]:
            shared_path = a.path.is_relative_to(b.path) or b.path.is_relative_to(a.path)
            if (a.batch == b.batch or shared_path) and overlaps(a, b):
                raise ValueError(f"Spoofed validation/test windows overlap for a shared source or batch: {a.batch}, {b.batch}")

    prns = config.get("prns")
    if prns is not None and (not isinstance(prns, list) or not prns
                             or any(type(p) is not int or not 1 <= p <= 32 for p in prns)):
        raise ValueError("prns must be a nonempty list of GPS PRNs 1–32, or omitted.")
    return targets, dates, windows, set(prns) if prns else None, config


def candidates(roots, dates, windows, prns):
    pools = defaultdict(list)
    audit = []
    for label, root in roots.items():
        for source in find_dat(root):
            if prns is not None and source.prn not in prns:
                continue
            if label == "authentic":
                if source.date not in dates:
                    continue
            else:
                rules = [(split, rule) for split, rules in windows.items() for rule in rules
                         if source.path.is_relative_to(rule.path)]
                if not rules:
                    continue
            valid, skipped = load_preambles(source.path)
            seen = set()
            counts = defaultdict(int)
            duplicate_times = 0
            for preamble in valid:
                if preamble.time in seen:
                    duplicate_times += 1
                    continue
                seen.add(preamble.time)
                sample = Sample(source.path, source.prn, preamble.line, preamble.time)
                if label == "authentic":
                    # Enforce the same date assignment across PRNs; exclude mismatching headers.
                    splits = {dates[source.date]} if sample.time.strftime("%Y%m%d") == source.date else set()
                else:
                    splits = {split for split, rule in rules if rule.includes(sample)}
                if len(splits) > 1:
                    raise ValueError(f"Preamble selected for multiple splits: {sample.path}:{sample.line}")
                for split in splits:
                    pools[split, label].append(sample)
                    counts[split] += 1
            audit.append({"label": label, "file": str(source.path), "valid_iq": len(valid),
                          "malformed": len(skipped), "duplicate_times": duplicate_times,
                          "eligible": dict(counts)})
    return pools, audit


def round_robin(groups, limit):
    queues = deque(deque(group) for group in groups if group)
    while queues and limit > 0:
        queue = queues.popleft()
        yield queue.popleft()
        limit -= 1
        if queue:
            queues.append(queue)


def by_prn(samples):
    result = defaultdict(list)
    for sample in samples:
        result[sample.prn].append(sample)
    return result


def allocate(pools, targets, rng):
    chosen = {}
    for split in SPLITS:
        authentic = by_prn(pools[split, "authentic"])
        spoofed = by_prn(pools[split, "spoofed"])
        prns = sorted(authentic if split == "train" else authentic.keys() & spoofed.keys())
        rng.shuffle(prns)
        capacities = {p: len(authentic[p]) if split == "train" else min(len(authentic[p]), len(spoofed[p])) for p in prns}
        quotas = defaultdict(int)
        # Reuse the same per-PRN quotas for both evaluation classes.
        for prn in round_robin(([p] * min(capacities[p], targets[split]) for p in prns), targets[split]):
            quotas[prn] += 1
        for label, group in (("authentic", authentic), ("spoofed", spoofed)):
            if split == "train" and label == "spoofed":
                continue
            selected = []
            for prn, quota in quotas.items():
                files = defaultdict(list)
                for sample in group[prn]:
                    files[sample.path].append(sample)
                for entries in files.values():
                    rng.shuffle(entries)
                order = list(files.values())
                rng.shuffle(order)
                selected.extend(round_robin(order, quota))
            chosen[split, label] = selected
    return chosen


def export_run(directory, source_root, label, samples):
    directory.mkdir()
    records = defaultdict(lambda: {"images": []})
    by_file = defaultdict(list)
    for sample in samples:
        by_file[sample.path].append(sample)
    for path, entries in by_file.items():
        data, _ = load_preambles(path, lines={entry.line for entry in entries})
        by_line = {preamble.line: preamble for preamble in data}
        for sample in entries:
            preamble = by_line.get(sample.line)
            if preamble is None or preamble.time != sample.time:
                raise ValueError(f"Input changed during dataset generation: {path}:{sample.line}")
            prn = f"PRN_{sample.prn:02d}"
            images = records[prn]["images"]
            image = save_gci(preamble.iq, directory, prn, len(images) + 1, boundary=BOUNDARY, white=IQ_PAIRS / 2, a=1)
            image.update({"source_file": path.relative_to(source_root).as_posix(),
                          "source_lines": [sample.line], "start_times": [sample.time.isoformat()]})
            images.append(image)
    write_json(directory / "run_summary.json", {
        "schema_version": 1, "dataset": "self_collected", "mode": label, "input_path": str(source_root),
        "k": 1, "a": 1.0, "t": 0.5, "iq_pairs_per_preamble": IQ_PAIRS,
        "axis_bounds": [-BOUNDARY, BOUNDARY], "grid_size": BINS, "prns": records,
    })


def build(roots, plan, output_root, allow_shortfall):
    targets, dates, windows, prns, config = read_plan(plan, roots["spoofed"])
    pools, audit = candidates(roots, dates, windows, prns)
    chosen = allocate(pools, targets, Random(config.get("seed", 42)))
    output = run_directory(output_root, "_d1")
    audit_entries = []
    for (split, label), samples in chosen.items():
        entry = {"split": split, "label": label, "target": targets[split], "selected": len(samples),
                 "eligible_before_prn_matching": len(pools[split, label]),
                 "by_prn": {prn: len(items) for prn, items in sorted(by_prn(samples).items())},
                 "source_files": len({sample.path for sample in samples})}
        audit_entries.append(entry)
        print(f"{split}/{label}: {len(samples)}/{targets[split]} selected "
              f"from {entry['eligible_before_prn_matching']} eligible ({len(entry['by_prn'])} PRNs)")
    batches = {split: sorted({rule.batch for rule in rules}) for split, rules in windows.items()}
    shared_batches = sorted(set(batches["validation"]) & set(batches["test"]))
    if shared_batches:
        print(f"Same-batch time holdout for: {', '.join(shared_batches)}")
    write_json(output / "audit.json", {"plan": config, "counts": audit_entries, "files": audit,
                                      "planned_spoofed_batches": batches, "shared_batches": shared_batches})
    print(f"Audit: {output / 'audit.json'}")
    if any(not samples for samples in chosen.values()):
        raise ValueError("A required split/class has no usable samples after PRN matching. Review the audit.")
    if any(len(samples) < targets[split] for (split, _), samples in chosen.items()) and not allow_shortfall:
        raise ValueError("Below target; review the audit and adjust the plan, or explicitly use --allow-shortfall.")
    selection = output / "selection.csv"
    with selection.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "label", "run", "start", "end"))
        for (split, label), samples in chosen.items():
            if label == "authentic":
                name = f"{split}_{label}"
                export_run(output / name, roots[label], label, samples)
                writer.writerow((split, label, name, "", ""))
                continue
            # Separate runs keep one rule's paths and time range together in the
            # portable selection, including when multiple source folders share a clock.
            remaining = samples
            for index, rule in enumerate(windows[split], 1):
                selected = [sample for sample in remaining
                            if sample.path.is_relative_to(rule.path) and rule.includes(sample)]
                if not selected:
                    continue
                selected_set = set(selected)
                remaining = [sample for sample in remaining if sample not in selected_set]
                name = f"{split}_{label}_{index:02d}"
                export_run(output / name, roots[label], label, selected)
                start = "" if rule.start == datetime.min else rule.start.isoformat()
                end = "" if rule.end == datetime.max else rule.end.isoformat()
                writer.writerow((split, label, name, start, end))
    manifest = prepare(selection)
    write_json(output / "model_dataset.json", manifest)
    print(f"Manifest: {output / 'model_dataset.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "build"):
        command = commands.add_parser(name)
        command.add_argument("--authentic-root", required=True, type=Path)
        command.add_argument("--spoofed-root", required=True, type=Path)
        if name == "inventory":
            command.add_argument("--output", required=True, type=Path)
        else:
            command.add_argument("--plan", required=True, type=Path)
            command.add_argument("--output-root", required=True, type=Path)
            command.add_argument("--allow-shortfall", action="store_true")
    args = parser.parse_args()
    roots = {"authentic": args.authentic_root.resolve(), "spoofed": args.spoofed_root.resolve()}
    try:
        if any(not root.is_dir() for root in roots.values()):
            raise ValueError("Both input roots must be directories.")
        a, b = roots.values()
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("The authentic and spoofed input directories must be separate.")
        if args.command == "inventory":
            inventory(roots, args.output)
        else:
            build(roots, args.plan, args.output_root, args.allow_shortfall)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        parser.exit(1, f"D1 dataset generation failed: {error}\n")


if __name__ == "__main__":
    main()
