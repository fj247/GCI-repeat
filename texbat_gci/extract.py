"""Extract verified GPS L1 C/A preamble I/Q from a raw TEXBAT recording."""

import argparse
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import signal

import numpy as np

from .files import run_directory, write_json
from .navigation import NavigationBuffer, PREAMBLE_MS
from .receiver import ACQUISITION_SAMPLES, EPOCH, PRNS, SAMPLE_RATE, Tracker, acquire, read_iq

BLOCK_SAMPLES = 100 * EPOCH
BYTES_PER_SAMPLE = 4


@dataclass
class Channel:
    tracker: Tracker
    navigation: NavigationBuffer = field(default_factory=NavigationBuffer)


class Extraction:
    def __init__(self, output, subdivisions):
        self.output = output
        self.subdivisions = subdivisions
        self.active = {}
        self.records = {}
        self.events = []
        self.pending = {}

    def capture(self, window, window_start, start_tracking_at, *, initial=False):
        prns = [prn for prn in PRNS if prn not in self.active]
        for prn, (a, b) in acquire(window, prns).items():
            offset = a.delay if initial else b.delay
            first = start_tracking_at + (window_start + offset - start_tracking_at) % EPOCH
            event = "reacquired" if prn in self.records else "acquired"
            self.records.setdefault(prn, [])
            self._event(event, prn, start_tracking_at, first_epoch_sample=first, peak=asdict(a if initial else b))
            self.active[prn] = Channel(Tracker(prn, first, a.doppler_hz, self.subdivisions))
            print(f"PRN {prn:02d}: {event} at {start_tracking_at / SAMPLE_RATE:.3f} s", flush=True)

    def advance(self, samples, start):
        end = start + len(samples)
        for prn, channel in list(self.active.items()):
            tracker = channel.tracker
            while tracker.next_sample + EPOCH <= end:
                sample = tracker.next_sample
                offset = sample - start
                prompt, detail = tracker.update(samples[offset : offset + EPOCH])
                if tracker.lost:
                    self._finish_channel(prn, channel)
                    self._event("lost", prn, sample)
                    print(f"PRN {prn:02d}: lost at {sample / SAMPLE_RATE:.3f} s", flush=True)
                    del self.active[prn]
                    break
                channel.navigation.append(sample, prompt, detail)
            else:
                self._save(prn, channel.navigation.scan())

    def finish(self):
        for prn, channel in self.active.items():
            self._finish_channel(prn, channel)

    def _event(self, name, prn, sample, **detail):
        self.events.append({"event": name, "prn": prn, "sample": sample, "seconds": sample / SAMPLE_RATE, **detail})

    def _finish_channel(self, prn, channel):
        self._save(prn, channel.navigation.scan(final=True))
        self.pending[prn] = self.pending.get(prn, 0) + channel.navigation.pending_candidates()

    def _save(self, prn, preambles):
        entries = self.records[prn]
        for start, match, iq in preambles:
            if len(iq) != PREAMBLE_MS * self.subdivisions:
                raise ValueError("Incomplete preamble reached the output stage.")
            relative = Path(f"PRN_{prn:02d}") / f"preamble_{len(entries) + 1:06d}.csv"
            path = self.output / relative
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix(".tmp")
            np.savetxt(temporary, np.column_stack((iq.real, iq.imag)), delimiter=",", header="i,q", comments="")
            temporary.replace(path)
            entries.append({
                "file": relative.as_posix(),
                "start_sample": start,
                "seconds": start / SAMPLE_RATE,
                "iq_pairs": len(iq),
                "output_interval_ms": 1 / self.subdivisions,
                "subframe_id": match.subframe_id,
                "how_count": match.how_count,
            })


def extract(recording, output_root, seconds, subdivisions, periodic_scan, scan_interval):
    size = recording.stat().st_size
    if size % BYTES_PER_SAMPLE:
        raise ValueError("The input has trailing bytes that do not form a complete I/Q pair.")
    available = size // BYTES_PER_SAMPLE
    limit = available
    if seconds is not None and seconds < available / SAMPLE_RATE:
        limit = math.floor(seconds * SAMPLE_RATE)
    if not limit:
        raise ValueError("The input duration contains no complete samples.")
    output = run_directory(output_root)
    extraction = Extraction(output, subdivisions)
    whole_seconds = int(scan_interval)
    interval = (1000 * whole_seconds + round(1000 * (scan_interval - whole_seconds))) * EPOCH
    next_scan = interval
    processed = 0
    next_progress = 5 * SAMPLE_RATE
    stop_requested = False
    scan_times = []
    history = np.empty(0, dtype=np.complex64)

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            print("\nStop requested. Finishing the current block and saving verified preambles.", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        print(f"Run directory: {output}", flush=True)
        with recording.open("rb") as stream:
            while processed < limit and not stop_requested:
                read_end = min(processed + BLOCK_SAMPLES, limit)
                if periodic_scan:
                    read_end = min(read_end, next_scan)
                block = read_iq(stream, read_end - processed)
                if processed == 0:
                    extraction.capture(block, 0, 0, initial=True)
                # History contains the preceding samples needed by code epochs that straddle blocks.
                joined = np.concatenate((history, block))
                extraction.advance(joined, processed - len(history))
                processed = read_end
                history = joined[-ACQUISITION_SAMPLES:].copy()
                if periodic_scan and processed == next_scan and processed < limit and not stop_requested:
                    scan_times.append(processed / SAMPLE_RATE)
                    extraction.capture(history, processed - len(history), processed)
                    next_scan += interval
                if processed >= next_progress:
                    print(f"Processed {processed / SAMPLE_RATE:.1f} s", flush=True)
                    next_progress += 5 * SAMPLE_RATE
        extraction.finish()
        summary = {
            "schema_version": 1,
            "recording": str(recording.resolve()),
            "sample_rate_hz": SAMPLE_RATE,
            "requested_seconds": seconds,
            "processed_samples": processed,
            "processed_seconds": processed / SAMPLE_RATE,
            "completion": "interrupted" if stop_requested else "complete",
            "output_interval_ms": 1 / subdivisions,
            "iq_pairs_per_preamble": PREAMBLE_MS * subdivisions,
            "periodic_scan": periodic_scan,
            "scan_interval_seconds": scan_interval,
            "periodic_scans_seconds": scan_times,
            "events": extraction.events,
            "prns": {
                f"PRN_{prn:02d}": {
                    "exported": len(entries),
                    "unverified_tail_candidates": extraction.pending.get(prn, 0),
                    "preambles": entries,
                }
                for prn, entries in sorted(extraction.records.items())
            },
        }
        write_json(output / "run_summary.json", summary)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    for prn, item in summary["prns"].items():
        print(f"{prn}: {item['exported']} verified preambles, "
              f"{item['unverified_tail_candidates']} recognizable tail candidates not saved.")
    if not summary["prns"]:
        print("No PRN passed acquisition. At least 58 ms is needed for the two-window search.")
    print("Only complete preambles from parity-verified subframes were saved.")
    print(f"Summary: {output / 'run_summary.json'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--seconds", type=float, help="Read this many seconds from the start (default: entire recording)")
    parser.add_argument("--output-root", type=Path, default=Path("iq_runs"))
    parser.add_argument("--subdivisions", type=int, choices=(1, 2, 4, 5, 8, 10), default=1,
                        help="Prompt outputs per 1 ms epoch (default: 1)")
    parser.add_argument("--periodic-scan", action="store_true", help="Scan for inactive PRNs during the recording")
    parser.add_argument("--scan-interval", type=float, default=15.0, help="Periodic scan interval in seconds (default: 15)")
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be finite and positive.")
    if not math.isfinite(args.scan_interval) or args.scan_interval < 0.1:
        parser.error("--scan-interval must be finite and at least 0.1 seconds.")
    try:
        extract(args.recording, args.output_root, args.seconds, args.subdivisions, args.periodic_scan, args.scan_interval)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Extraction failed: {error}\n")


if __name__ == "__main__":
    main()
