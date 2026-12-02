"""Shared GCI binning, parameter options, and output."""

import math

import numpy as np
from PIL import Image

BINS = 64
BOUNDARY = 15_000
SELF_COLLECTED_BOUNDARY = 1_000_000


def count_grid(iq, boundary=BOUNDARY):
    normalized = (np.clip(iq, -boundary, boundary) + boundary) / (2 * boundary)
    bins = np.floor(normalized * BINS).astype(int)
    row = np.maximum(BINS - bins[:, 1], 1) - 1
    col = np.minimum(bins[:, 0] + 1, BINS) - 1
    counts = np.zeros((BINS, BINS), dtype=np.int64)
    np.add.at(counts, (row, col), 1)
    return counts


def to_grayscale(counts, white_threshold):
    with np.errstate(over="ignore"):
        ratio = np.clip(counts / white_threshold, 0, 1)
    return np.floor(255 * ratio + 0.5).astype(np.uint8)


def add_build_options(parser):
    parser.add_argument("--k", type=int, default=1, help="Preambles per GCI (default: 1)")
    parser.add_argument("--count", "--n", type=int, required=True, help="Target number of GCIs per PRN")
    parser.add_argument("--t", type=float, default=0.5, help="Fraction of total points giving white (default: 0.5)")
    parser.add_argument("--a", type=float, default=1.0, help="Fixed gain applied to I and Q before binning (default: 1)")


def validate_build_options(parser, args):
    if args.k < 1 or args.count < 1:
        parser.error("--k and --count must be positive integers.")
    if not math.isfinite(args.t) or not 0 < args.t <= 1:
        parser.error("--t must be in (0, 1].")
    if not math.isfinite(args.a) or args.a <= 0:
        parser.error("--a must be finite and positive.")


def save_gci(iq, output, prn, index, *, boundary, white, a):
    # Overflow of finite products means those coordinates clip to the boundary.
    with np.errstate(over="ignore"):
        scaled = iq * a
    counts = count_grid(scaled, boundary)
    png = output / prn / f"gci_{index:04d}.png"
    csv = png.with_name(png.stem + "_counts.csv")
    png.parent.mkdir(exist_ok=True)
    Image.fromarray(to_grayscale(counts, white)).save(png)
    np.savetxt(csv, counts, fmt="%d", delimiter=",")
    center = BINS // 2
    return {
        "png": png.relative_to(output).as_posix(),
        "counts": csv.relative_to(output).as_posix(),
        "iq_pairs": len(iq),
        "nonempty_bins": int(np.count_nonzero(counts)),
        "center_pairs": int(counts[center - 1 : center + 1, center - 1 : center + 1].sum()),
        "clipped_pairs": int(np.count_nonzero(np.any(np.abs(scaled) > boundary, axis=1))),
    }
