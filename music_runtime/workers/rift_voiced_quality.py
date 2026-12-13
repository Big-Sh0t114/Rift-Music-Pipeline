"""Pitch-aligned acoustic measurements for comparing rendered dry vocals."""

import numpy as np
from scipy import signal

if __package__:
    from .rift_sections import analysis_audio
else:
    from rift_sections import analysis_audio


_RATE = 16000
_PITCH_HOP = _RATE // 100
_FRAME = 960
_HALF_FRAME = _FRAME // 2
_MIN_PAIRED_FRAMES = 30
_FFT_SIZE = 1024
_WINDOW = signal.windows.hann(_FRAME, sym=False)
_FREQUENCIES = np.fft.rfftfreq(_FFT_SIZE, 1 / _RATE)
_FLATNESS_BAND = (_FREQUENCIES >= 1500) & (_FREQUENCIES <= 5000)
_QUEFRENCY = np.arange(round(.001 * _RATE), round(.024 * _RATE))
_CENTERED_QUEFRENCY = _QUEFRENCY - np.mean(_QUEFRENCY)


def voiced_quality_frames(audio, source_track, output_track, expected_shift):
    """Return F0-conditioned cepstral prominence and flatness at 20 ms intervals.

    Scores are computed only on frames where both tracks voice the intended note.
    The prominence is an unsmoothed, pitch-guided measure on the power cepstrum.
    """
    source_f0, source_conf = source_track
    output_f0, output_conf = output_track
    audio16 = analysis_audio(audio)
    count = min(len(source_f0), len(source_conf), len(output_f0), len(output_conf),
                (len(audio16) + _PITCH_HOP - 1) // _PITCH_HOP)
    scores = np.full((2, (count + 1) // 2), np.nan)
    source_f0 = np.asarray(source_f0[:count:2], dtype=np.float64)
    output_f0 = np.asarray(output_f0[:count:2], dtype=np.float64)
    source_conf = np.asarray(source_conf[:count:2])
    output_conf = np.asarray(output_conf[:count:2])
    valid = (
        (source_f0 >= 45.0) & (source_f0 <= 1000.0) & np.isfinite(source_conf) & (source_conf >= .3)
        & (output_f0 >= 45.0) & (output_f0 <= 1000.0) & np.isfinite(output_conf) & (output_conf >= .3)
    )
    valid_indices = np.flatnonzero(valid)
    shift = 12 * np.log2(output_f0[valid_indices] / source_f0[valid_indices])
    indices = valid_indices[np.abs(shift - expected_shift) <= 1.0]
    centers = indices * (2 * _PITCH_HOP)
    inside = (centers >= _HALF_FRAME) & (centers + _HALF_FRAME <= len(audio16))
    indices, centers = indices[inside], centers[inside]
    if not len(indices):
        return scores

    frames = np.lib.stride_tricks.sliding_window_view(audio16, _FRAME)[centers - _HALF_FRAME]
    audible = np.isfinite(frames).all(axis=1) & (np.mean(frames ** 2, axis=1) >= 1e-8)
    frames, indices = frames[audible], indices[audible]
    if not len(indices):
        return scores
    spectrum = np.abs(np.fft.rfft((frames - frames.mean(axis=1, keepdims=True)) * _WINDOW,
                                 n=_FFT_SIZE, axis=1)) ** 2
    normalized = spectrum / np.maximum(spectrum.max(axis=1, keepdims=True), 1e-20)
    band = np.maximum(normalized[:, _FLATNESS_BAND], 1e-10)
    flatness = 10 * (np.mean(np.log10(band), axis=1) - np.log10(np.mean(band, axis=1)))

    cepstrum = np.fft.irfft(np.log(np.maximum(normalized, 1e-10)), axis=1)[:, _QUEFRENCY]
    cepstrum_db = 20 * np.log10(np.maximum(np.abs(cepstrum), 1e-8))
    slope = (cepstrum_db @ _CENTERED_QUEFRENCY) / np.sum(_CENTERED_QUEFRENCY ** 2)
    baseline = cepstrum_db.mean(axis=1, keepdims=True) + slope[:, None] * _CENTERED_QUEFRENCY
    period = _RATE / output_f0[indices, None]
    near_period = np.abs(_QUEFRENCY - period) <= np.maximum(1.0, .10 * period)
    prominence = np.max(np.where(near_period, cepstrum_db - baseline, -np.inf), axis=1)
    scores[:, indices] = np.stack((prominence, flatness))
    return scores


def compare_voiced_quality(baseline, candidate):
    """Compare the same frames and reject sparse or substantially disjoint evidence."""
    length = min(baseline.shape[1], candidate.shape[1])
    baseline, candidate = baseline[:, :length], candidate[:, :length]
    measured_baseline = np.isfinite(baseline).all(axis=0)
    measured_candidate = np.isfinite(candidate).all(axis=0)
    paired = measured_baseline & measured_candidate
    count = int(paired.sum())
    coverage = count / max(int(measured_baseline.sum()), int(measured_candidate.sum()), 1)
    result = {"paired_frames": count, "paired_coverage": round(coverage, 4)}
    if count < _MIN_PAIRED_FRAMES or coverage < .65:
        return {**result, "status": "insufficient_paired_voiced_frames"}
    base = baseline[:, paired]
    trial = candidate[:, paired]
    for idx, metric in enumerate(("cepstral_prominence_db", "flatness_1500_5000_db")):
        result[metric] = {
            "baseline_median": round(float(np.median(base[idx])), 3),
            "candidate_median": round(float(np.median(trial[idx])), 3),
            "median_paired_delta": round(float(np.median(trial[idx] - base[idx])), 3),
        }
    return {**result, "status": "measured"}


def _periodic_energy_frames(audio, output_track, valid, cycles_per_period):
    """Measure the repeated waveform against its residual in matching time spans."""
    f0, _ = output_track
    indices = np.flatnonzero(valid)
    samples_per_period = 32 * cycles_per_period
    cycles = 4
    offsets = (np.arange(cycles * samples_per_period) + .5) / samples_per_period - cycles / 2
    positions = indices[:, None] * _PITCH_HOP + offsets * (cycles_per_period * _RATE / f0[indices, None])
    inside = (positions[:, 0] >= 0) & (positions[:, -1] < len(audio) - 1)
    positions, indices = positions[inside], indices[inside]
    left = positions.astype(np.intp)
    frames = audio[left] + (positions - left) * (audio[left + 1] - audio[left])
    waves = frames.reshape(-1, cycles, samples_per_period)
    waves -= waves.mean(axis=2, keepdims=True)
    average = waves.mean(axis=1, keepdims=True)
    repeated = np.mean(average ** 2, axis=(1, 2))
    residual = np.mean((waves - average) ** 2, axis=(1, 2))
    audible = (repeated + residual >= 1e-8) & np.isfinite(repeated + residual)
    result = np.full(len(valid), np.nan, dtype=np.float64)
    result[indices[audible]] = np.clip(
        10 * np.log10((repeated[audible] + 1e-10) / (residual[audible] + 1e-10)), -25, 35,
    )
    return result


def compare_shifted_periodicity(baseline, candidate, source_track, baseline_track, candidate_track, shift):
    """Compare periodic energy at the same voiced time and physical lag.

    An octave uses a 2:1 ratio. The equal-tempered fourth is within 0.12% of
    4:3, so compare three periods of the lower note and four of the higher
    note. A single-period window would systematically favor higher pitches.
    """
    periods = {-12: (2, 1), -5: (4, 3), 0: (1, 1), 5: (3, 4), 12: (1, 2)}.get(shift)
    if periods is None:
        raise ValueError("The periodicity comparison requires matched pitch, a fourth, or an octave.")
    count = min(len(values) for track in (source_track, baseline_track, candidate_track) for values in track)
    source_f0, source_conf = (np.asarray(values)[:count] for values in source_track)
    reference = (source_f0 >= 45) & (source_f0 <= 1000) & (source_conf >= .3)
    valid = reference.copy()
    tracks = []
    # A tight pitch match prevents unrelated harmonics from improving the score.
    tolerance = 2 ** (1 / 12)
    for track, expected in ((baseline_track, source_f0), (candidate_track, source_f0 * 2 ** (shift / 12))):
        f0, confidence = (np.asarray(values)[:count] for values in track)
        valid &= (confidence >= .3) & (f0 >= expected / tolerance) & (f0 <= expected * tolerance)
        tracks.append((f0, confidence))
    reference_frames = int(np.count_nonzero(reference))
    if np.count_nonzero(valid) < _MIN_PAIRED_FRAMES:
        return None
    original = _periodic_energy_frames(analysis_audio(baseline), tracks[0], valid, periods[0])
    shifted = _periodic_energy_frames(analysis_audio(candidate), tracks[1], valid, periods[1])
    paired = np.isfinite(original) & np.isfinite(shifted)
    paired_frames = int(np.count_nonzero(paired))
    if paired_frames < _MIN_PAIRED_FRAMES or paired_frames / reference_frames < .65:
        return None
    return {
        "paired_frames": paired_frames,
        "paired_coverage": paired_frames / reference_frames,
        "median_gain_db": float(np.median(shifted[paired] - original[paired])),
    }
