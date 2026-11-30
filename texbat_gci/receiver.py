"""GPS L1 C/A acquisition and tracking for 25 Msps TEXBAT recordings."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.fft import fft, ifft

SAMPLE_RATE = 25_000_000
EPOCH = SAMPLE_RATE // 1000
SAMPLES_PER_CHIP = EPOCH / 1023
ACQUISITION_SAMPLES = 58 * EPOCH
PRN_TAPS = (
    (2, 6), (3, 7), (4, 8), (5, 9), (1, 9), (2, 10), (1, 8), (2, 9),
    (3, 10), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
    (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (1, 3), (4, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 6), (2, 7), (3, 8), (4, 9),
)
PRNS = range(1, len(PRN_TAPS) + 1)
DOPPLER_BINS = range(-7500, 7501, 500)
MIN_PEAK_RATIO = 2.0
MAX_DELAY_DIFFERENCE = 3
SAMPLE_INDEX = np.arange(EPOCH)
LOCAL_TIME = SAMPLE_INDEX / SAMPLE_RATE
CORRELATOR_OFFSETS = np.array([-0.5, 0, 0.5])[:, None]


@lru_cache(maxsize=32)
def ca_code(prn):
    tap_a, tap_b = PRN_TAPS[prn - 1]
    g1 = [1] * 10
    g2 = [1] * 10
    code = np.empty(1023, dtype=np.float64)
    for index in range(code.size):
        code[index] = 1 - 2 * (g1[-1] ^ g2[tap_a - 1] ^ g2[tap_b - 1])
        g1 = [g1[2] ^ g1[9]] + g1[:-1]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]] + g2[:-1]
    return code


@lru_cache(maxsize=32)
def code_spectrum(prn):
    codes = ca_code(prn)[SAMPLE_INDEX * 1023 // EPOCH]
    return fft(codes.astype(np.float32)).conj()


@dataclass(frozen=True)
class Peak:
    doppler_hz: int
    delay: int
    power: float
    ratio: float


def _peaks(blocks, prns):
    peaks = {}
    for doppler in DOPPLER_BINS:
        carrier = np.exp(-2j * np.pi * doppler * LOCAL_TIME).astype(np.complex64)
        spectrum = fft(blocks * carrier, axis=-1)
        for prn in prns:
            corr = ifft(spectrum * code_spectrum(prn), axis=-1)
            power = np.sum(np.abs(corr) ** 2, axis=0)
            delay = int(np.argmax(power))
            strongest = float(power[delay])
            if prn in peaks and strongest <= peaks[prn].power:
                continue
            distance = (SAMPLE_INDEX - delay + EPOCH // 2) % EPOCH - EPOCH // 2
            sidelobe = float(power[np.abs(distance) > 2 * SAMPLES_PER_CHIP].max())
            ratio = strongest / sidelobe if sidelobe else 0.0
            peaks[prn] = Peak(doppler, delay, strongest, ratio)
    return peaks


def acquire(signal, prns):
    """Confirm a peak independently in 0–8 and 50–58 ms of a window."""
    if len(signal) < ACQUISITION_SAMPLES or not prns:
        return {}
    first, second = [
        _peaks(signal[start * EPOCH : (start + 8) * EPOCH].reshape(8, EPOCH), prns)
        for start in (0, 50)
    ]
    confirmed = {}
    for prn, a in first.items():
        b = second[prn]
        delay_difference = (a.delay - b.delay + EPOCH // 2) % EPOCH - EPOCH // 2
        if (
            a.doppler_hz == b.doppler_hz
            and abs(delay_difference) <= MAX_DELAY_DIFFERENCE
            and min(a.ratio, b.ratio) >= MIN_PEAK_RATIO
        ):
            confirmed[prn] = a, b
    return confirmed


def read_iq(stream, count):
    raw = np.fromfile(stream, dtype="<i2", count=2 * count)
    if raw.size != 2 * count:
        raise OSError(f"Expected {count} I/Q pairs, got {raw.size // 2}.")
    return raw[::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)


@dataclass
class Tracker:
    prn: int
    next_sample: int
    doppler_hz: float
    subdivisions: int
    phase: float = 0.0
    code_delay: float = 0.0
    lost: bool = False
    _carrier_quality: list = field(default_factory=list)
    _weak_windows: int = 0

    def update(self, signal):
        """Advance the 1 ms loop and return diagnostic subdivisions of Prompt."""
        wiped = signal * np.exp(-1j * (self.phase + 2 * np.pi * self.doppler_hz * LOCAL_TIME))
        chip_index = np.floor(
            (SAMPLE_INDEX - self.code_delay) / SAMPLES_PER_CHIP - CORRELATOR_OFFSETS
        ).astype(int)
        products = ca_code(self.prn)[chip_index % 1023] * wiped
        early, prompt, late = products.mean(axis=1)
        phase_error = 0.5 * np.angle(prompt**2)
        envelope = abs(late) + abs(early)
        code_error = (abs(late) - abs(early)) / envelope if envelope else 0.0

        self.phase = (self.phase + 2 * np.pi * self.doppler_hz / 1000 + 0.65 * phase_error) % (2 * np.pi)
        self.doppler_hz += 30 * phase_error
        self.code_delay += 0.15 * SAMPLES_PER_CHIP * code_error
        self.next_sample += EPOCH

        # A bit polarity flip does not affect this Costas-loop coherence metric.
        self._carrier_quality.append(float(np.cos(2 * phase_error)) if abs(prompt) else 0.0)
        if len(self._carrier_quality) == 500:
            weak = np.mean(self._carrier_quality) < 0.45
            self._weak_windows = self._weak_windows + 1 if weak else 0
            self._carrier_quality.clear()
            self.lost = self._weak_windows >= 2

        if self.subdivisions == 1:
            return prompt, np.array([prompt])
        return prompt, products[1].reshape(self.subdivisions, -1).mean(axis=1)
