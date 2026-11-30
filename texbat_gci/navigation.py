"""Discover LNAV subframes and extract verified preamble intervals."""

from dataclasses import dataclass, field

import numpy as np

from .receiver import EPOCH

BIT_MS = 20
PREAMBLE_MS = 8 * BIT_MS
SUBFRAME_MS = 300 * BIT_MS
PARITY_MASKS = (0xBB1F3480, 0x5D8F9A40, 0xAEC7CD00, 0x5763E680, 0x6BB1F340, 0x8B7A89C0)
PREAMBLE_WEIGHTS = 1 << np.arange(7, -1, -1)


def _integer(bits):
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _decode_word(bits, previous):
    raw = _integer(bits) | (previous << 30)
    if previous & 1:
        raw ^= 0x3FFFFFC0
    parity = _integer((raw & mask).bit_count() % 2 for mask in PARITY_MASKS)
    return (raw >> 6) & 0xFFFFFF if parity == (raw & 63) else None


@dataclass(frozen=True)
class NavigationMatch:
    offset: int
    subframe_id: int
    how_count: int
    score: float


def _candidates(prompt_i, word_count):
    matches = []
    bit_count = word_count * 30
    for phase in range(BIT_MS):
        length = (len(prompt_i) - phase) // BIT_MS * BIT_MS
        if length < bit_count * BIT_MS:
            continue
        sums = prompt_i[phase : phase + length].reshape(-1, BIT_MS).sum(axis=1)
        bits = sums > 0
        preambles = np.lib.stride_tricks.sliding_window_view(bits, 8) @ PREAMBLE_WEIGHTS
        possible = np.flatnonzero(
            (preambles[: len(bits) - bit_count + 1] == 0x8B)
            | (preambles[: len(bits) - bit_count + 1] == 0x74)
        )
        for start in possible:
            for polarity in (bits, ~bits):
                for previous in (_integer(polarity[start - 2 : start]),) if start >= 2 else range(4):
                    words = []
                    for index in range(start, start + bit_count, 30):
                        word = _decode_word(polarity[index : index + 30], previous)
                        if word is None or (not words and word >> 16 != 0x8B):
                            break
                        words.append(word)
                        previous = _integer(polarity[index + 28 : index + 30])
                    if len(words) == word_count:
                        how = words[1]
                        subframe_id = (how >> 2) & 7
                        how_count = how >> 7
                        if 1 <= subframe_id <= 5 and how_count < 100800:
                            score = float(np.abs(sums[start : start + 8]).sum())
                            matches.append(NavigationMatch(phase + start * BIT_MS, subframe_id, how_count, score))
    return matches


def _distinct_matches(matches):
    group = []
    for match in sorted(matches, key=lambda match: match.offset):
        if group and match.offset - group[0].offset >= BIT_MS:
            yield max(group, key=lambda match: match.score)
            group = []
        group.append(match)
    if group:
        yield max(group, key=lambda match: match.score)


@dataclass
class NavigationBuffer:
    """Retain enough tracking history to verify all ten words across read blocks."""

    prompt: list = field(default_factory=list)
    detail: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    last_saved: int | None = None

    def append(self, sample, prompt, detail):
        self.samples.append(sample)
        self.prompt.append(prompt)
        self.detail.append(detail)

    def scan(self, final=False):
        size = len(self.prompt)
        if size < SUBFRAME_MS or (not final and size < SUBFRAME_MS + 1000):
            return []
        eligible = size - SUBFRAME_MS - (0 if final else BIT_MS)
        values = np.asarray(self.prompt).real
        saved = []
        for match in _distinct_matches(_candidates(values, word_count=10)):
            if match.offset > eligible:
                continue
            sample = self.samples[match.offset]
            if self.last_saved is not None and sample - self.last_saved < BIT_MS * EPOCH:
                continue
            iq = np.concatenate(self.detail[match.offset : match.offset + PREAMBLE_MS])
            saved.append((sample, match, iq))
            self.last_saved = sample
        # Keep two predecessor bits and a full margin for comparing bit phases.
        if not final:
            trim = max(0, eligible - 3 * BIT_MS)
            del self.prompt[:trim]
            del self.detail[:trim]
            del self.samples[:trim]
        return saved

    def pending_candidates(self):
        """Count tail candidates with verified TLM and HOW but insufficient trailing data."""
        size = len(self.prompt)
        skipped = 0
        for match in _distinct_matches(_candidates(np.asarray(self.prompt).real, word_count=2)):
            if match.offset + SUBFRAME_MS <= size:
                continue
            sample = self.samples[match.offset]
            if self.last_saved is None or sample - self.last_saved >= BIT_MS * EPOCH:
                skipped += 1
        return skipped
