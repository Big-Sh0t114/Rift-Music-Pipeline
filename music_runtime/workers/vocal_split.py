"""Resolve strong disagreement between two lead/backing separators."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path


BACKING_REFINEMENT_MODEL = "UVR_MDXNET_KARA_2.onnx"
BACKING_REFINEMENT_SHA256 = "bf32e15105a09c0f7dddd2b67346146334d6f3ecb399ed7638eba2ab07cbf5f4"
BACKING_REFINEMENT_VERSION = 1
_ANALYSIS_RATE = 20
_MIN_REGION_FRAMES = 12  # 600 ms
# The pinned MDX model applies this compensation when subtracting backing
# to produce its secondary (lead) output.
_KARA2_BACKING_GAIN = 1.065


def _measure(source: Path, lead: Path, backing: Path, *, backing_gain: float = 1.0):
    """Measure local stem power and mixture error while keeping memory bounded."""
    import numpy as np
    import soundfile as sf

    with ExitStack() as stack:
        files = [stack.enter_context(sf.SoundFile(p)) for p in (source, lead, backing)]
        ref = files[0]
        expected = (ref.frames, ref.samplerate, ref.channels)
        if ref.samplerate != 44100 or not ref.frames or any(
            (f.frames, f.samplerate, f.channels) != expected or f.subtype != "PCM_16" for f in files
        ):
            return None
        frame = ref.samplerate // _ANALYSIS_RATE
        block = ref.samplerate
        result = []
        for offset in range(0, ref.frames, block):
            count = min(block, ref.frames - offset)
            padding = (-count) % frame
            vocal, front, rear = (f.read(count, dtype="float32", always_2d=True) for f in files)
            rear *= backing_gain
            error = vocal - front - rear
            values = np.stack((vocal, front, rear, error), axis=1)
            powers = np.sum(values * values, axis=-1) / ref.channels
            if padding:
                powers = np.pad(powers, ((0, padding), (0, 0)))
            result.append(powers.reshape(-1, frame, 4).mean(axis=1))
    track = np.concatenate(result, axis=0)
    # A quarter-second envelope is less sensitive to syllable gaps than a
    # sample or STFT bin, and distinct voices can share any particular bin.
    padded = np.pad(track, ((2, 2), (0, 0)), mode="edge")
    return sum(padded[i:i + len(track)] for i in range(5)).T / 5.0


def _runs(mask):
    import numpy as np

    edges = np.flatnonzero(np.diff(np.pad(mask, (1, 1))))
    return zip(edges[::2], edges[1::2])


def lead_gaps(source: Path, lead: Path, backing: Path):
    """Find prominent vocal passages bracketed by confident lead activity."""
    import numpy as np

    measures = _measure(source, lead, backing)
    if measures is None:
        return None
    vocal, front, _, error = measures
    floor = 10.0 ** (-48 / 10)
    active_power = vocal[vocal >= floor]
    if not len(active_power):
        return None
    active = vocal >= max(floor, np.percentile(active_power, 75) * 10.0 ** (-18 / 10))
    aligned = error <= vocal / 16
    leading = active & aligned & (front >= 0.6 * vocal)
    # Demand nearby lead on both sides. An isolated backing-only intro,
    # breakdown, or outro should not trigger a whole-track role reversal.
    context = 30 * _ANALYSIS_RATE
    minimum_context = int(0.75 * _ANALYSIS_RATE)
    indices = np.arange(len(vocal))
    cumulative = np.r_[0, np.cumsum(leading)]
    before = cumulative[indices] - cumulative[np.maximum(0, indices - context)]
    after = cumulative[np.minimum(len(vocal), indices + context + 1)] - cumulative[indices + 1]
    gaps = active & aligned & (front <= 0.1 * vocal) & (before >= minimum_context) & (after >= minimum_context)
    return gaps if any(end - start >= _MIN_REGION_FRAMES for start, end in _runs(gaps)) else None


def refine_vocal_split(source: Path, baseline: dict, candidate: dict, gaps, output: Path) -> list[list[float]]:
    """Move supported audio between the original stems without changing their sum."""
    import numpy as np
    import soundfile as sf

    alternative = _measure(source, candidate["lead"], candidate["backing"], backing_gain=_KARA2_BACKING_GAIN)
    if alternative is None:
        return []
    vocal, front, rear, error = alternative
    supported = gaps & (front >= 0.6 * vocal) & (rear <= 0.25 * front) & (error <= vocal / 16)
    regions = [(start, end) for start, end in _runs(supported) if end - start >= _MIN_REGION_FRAMES]
    if not regions:
        return []

    with ExitStack() as stack:
        old_lead, old_backing, new_lead = [
            stack.enter_context(sf.SoundFile(path))
            for path in (baseline["lead"], baseline["backing"], candidate["lead"])
        ]
        rate = old_lead.samplerate
        span = rate // _ANALYSIS_RATE
        fade = rate // 10
        starts = np.array([a * span for a, _ in regions])
        ends = np.minimum(old_lead.frames, np.array([b * span for _, b in regions]))
        lead_out, backing_out = [
            stack.enter_context(sf.SoundFile(output / f"{role}.wav", "x", rate, old_lead.channels, "PCM_16", format="WAV"))
            for role in ("lead", "backing")
        ]
        for offset in range(0, old_lead.frames, rate):
            lead, backing, proposed = [
                f.read(rate, dtype="int16", always_2d=True).astype(np.int32)
                for f in (old_lead, old_backing, new_lead)
            ]
            frames = np.arange(offset, offset + len(lead))
            region = np.maximum(0, np.searchsorted(starts, frames, side="right") - 1)
            distance = np.minimum(frames - starts[region], ends[region] - 1 - frames)
            blend = (0.5 - 0.5 * np.cos(np.pi * np.clip(distance / fade, 0, 1)))[:, None]
            change = np.rint((proposed - lead) * blend).astype(np.int32)
            # Keep enough headroom in the complementary stem to avoid clipping.
            # Integer arithmetic makes the two PCM outputs sum exactly.
            change = np.clip(change, backing - 32767, backing + 32768)
            lead_out.write((lead + change).astype(np.int16))
            backing_out.write((backing - change).astype(np.int16))
    return [[float(a) / rate, float(b) / rate] for a, b in zip(starts, ends)]
