"""Bounded FFmpeg rubberband pitch retuning for RIFT domain alignment."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal


@dataclass(frozen=True)
class RetuneResult:
    samples: np.ndarray
    input_samples: int
    output_samples: int
    drift_samples: int
    upper_partial_cut_db: float = 0.0


class RetuneError(RuntimeError):
    """The requested FFmpeg pitch retune could not be trusted."""


def retune_pitch(samples, semitones, ffmpeg, *, sample_rate=44100, timeout_seconds=120):
    """Retune mono float32 audio without changing its published sample count.

    Rubber Band can return a few milliseconds of length drift. Small drift is
    trimmed or zero padded at the tail; larger drift fails closed so callers
    can rerender without a virtual lift.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not len(audio) or not np.isfinite(audio).all():
        raise RetuneError("Retune input must contain finite mono samples.")
    if not isinstance(ffmpeg, str) or not ffmpeg.strip():
        raise RetuneError("No FFmpeg executable was configured for virtual pitch retuning.")
    if type(sample_rate) is not int or sample_rate < 8000 or sample_rate > 192000:
        raise RetuneError("Retune sample rate is invalid.")
    if type(semitones) not in (int, float) or not np.isfinite(semitones) or abs(semitones) > 24:
        raise RetuneError("Retune semitone amount is invalid.")
    if type(timeout_seconds) not in (int, float) or not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise RetuneError("Retune timeout is invalid.")

    pitch_ratio = 2.0 ** (float(semitones) / 12.0)
    audio_filter = f"rubberband=pitch={pitch_ratio:.12g}:formant=preserved:pitchq=quality:transients=smooth"
    retuned = _filter_audio(audio, ffmpeg, audio_filter, sample_rate, timeout_seconds)
    drift = len(retuned) - len(audio)
    allowed_drift = max(sample_rate // 50, int(round(len(audio) * 0.01)))
    if abs(drift) > allowed_drift:
        raise RetuneError(f"FFmpeg output length drifted by {drift} samples.")
    exact = np.pad(retuned, (0, max(0, -drift)))[:len(audio)]
    return RetuneResult(exact, len(audio), len(retuned), drift)


def _filter_audio(audio, ffmpeg, audio_filter, sample_rate, timeout_seconds):
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-af", audio_filter,
        "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "pipe:1",
    ]
    try:
        result = subprocess.run(command, input=audio.tobytes(), capture_output=True,
                                timeout=float(timeout_seconds), check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RetuneError(f"FFmpeg pitch retuning failed: {exc}") from exc
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace")[-1200:]
        raise RetuneError(f"FFmpeg pitch retuning exited with status {result.returncode}: {error}")
    if len(result.stdout) % np.dtype(np.float32).itemsize:
        raise RetuneError("FFmpeg returned a partial float32 sample.")
    retuned = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)
    if not len(retuned) or not np.isfinite(retuned).all():
        raise RetuneError("FFmpeg returned empty or invalid samples.")

    return retuned


def shift_upper_octave_waveform(samples, pitch, sample_rate, ffmpeg, *, trailing_context=0):
    """Raise an octave by resampling, then restore duration with overlap-add."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not len(audio) or not np.isfinite(audio).all():
        raise RetuneError("The converted waveform must be nonempty and finite.")
    f0, confidence = pitch(audio)
    voiced = _reliable_octave_input(f0, confidence)
    if np.count_nonzero(voiced) < 50:
        raise RetuneError("The converted waveform has insufficient reliable pitch for octave shifting.")
    audio_filter = f"asetrate={2 * sample_rate},aresample={sample_rate},atempo=.5"
    # Preserve the filter's output when any missing tail is outside the
    # kept section. Flush it with silence when that tail includes the section.
    input_audio = audio
    output = _filter_audio(input_audio, ffmpeg, audio_filter, sample_rate, 120)
    minimum = len(audio) - trailing_context
    if len(output) < minimum:
        input_audio = np.pad(audio, (0, round(.15 * sample_rate)))
        output = _filter_audio(input_audio, ffmpeg, audio_filter, sample_rate, 120)
    drift = len(output) - len(input_audio)
    if len(output) < minimum or abs(drift) > sample_rate // 10:
        raise RetuneError(f"Octave waveform output length drifted by {drift} samples.")
    exact = np.pad(output, (0, max(0, len(audio) - len(output))))[:len(audio)]
    mixed = _retain_unvoiced(exact, audio, voiced, sample_rate)
    return RetuneResult(mixed.astype(np.float32), len(audio), len(audio) + drift, drift)


def _reliable_octave_input(f0, confidence):
    return np.isfinite(f0) & (f0 >= 40) & (f0 <= 1000) & np.isfinite(confidence) & (confidence >= 0.3)


def _retain_unvoiced(shifted, audio, voiced, sample_rate):
    voiced_context = ndimage.maximum_filter1d(voiced.astype(float), size=5)
    crossfade = np.interp(np.arange(len(audio)) / sample_rate, np.arange(len(voiced)) / 100.,
                          ndimage.gaussian_filter1d(voiced_context, sigma=1.))
    return shifted * crossfade + audio * (1 - crossfade)


def _soften_dominant_upper_partials(audio, f0, sample_rate, *, tame_upper_harmonics=False):
    """Soft-limit isolated harmonic peaks on very high resynthesized notes."""
    if not np.any(f0 >= 1100):
        return audio, 0.0

    hop = round(sample_rate / 100)
    window = 2048
    overlap = window - hop
    frequencies, times, spectrum = signal.stft(audio, fs=sample_rate, nperseg=window, noverlap=overlap, nfft=4096)
    f0 = np.interp(times, np.arange(len(f0)) / 100, f0, right=0)
    high = f0 >= 1100
    power = np.abs(spectrum) ** 2
    total = np.maximum(power.sum(axis=0), 1e-20)
    gain_db = np.zeros_like(power)
    peak_cut = 0.0
    for index in (1, 2, 3):
        center = index * f0
        distance = frequencies[:, None] - center
        band = np.abs(distance) <= np.maximum(38., .045 * center)
        share = (power * band).sum(axis=0) / total
        if tame_upper_harmonics and index > 1:
            # Prevent energy from accumulating in the sensitive 2.5–5 kHz
            # bands when a very high note is resynthesized. Leave weak
            # harmonics and out-of-band notes alone.
            in_band = (center >= 2500.) & (center <= 5000.)
            cut = np.where(high & in_band, np.clip(25 * (share - .08), 0., 6.), 0.)
        else:
            cut = np.where(high, np.clip(18 * (share - .5), 0., 7.), 0.)
        cut = ndimage.gaussian_filter1d(cut, sigma=1.) * high
        width = np.maximum(26., .028 * center)
        gain_db += np.exp(-.5 * (distance / width) ** 2) * cut
        peak_cut = max(peak_cut, float(cut.max(initial=0.0)))
    if peak_cut <= 0.0:
        return audio, 0.0
    _, corrected = signal.istft(spectrum * 10 ** (-gain_db / 20), fs=sample_rate, nperseg=window,
                                noverlap=overlap, nfft=4096)
    return corrected[:len(audio)], peak_cut


def resynthesize_upper_octave(samples, pitch, sample_rate):
    """Render the octave from the converted voice's pitch and spectral envelope."""
    import pyworld

    audio = np.ascontiguousarray(samples, dtype=np.float64)
    f0, confidence = pitch(samples)
    voiced = _reliable_octave_input(f0, confidence)
    if not np.isfinite(audio).all() or np.count_nonzero(voiced) < 50:
        raise RetuneError("The converted audio has insufficient reliable pitch for octave resynthesis.")
    f0 = np.ascontiguousarray(np.where(voiced, f0, 0.0), dtype=np.float64)
    timestamps = np.arange(len(f0), dtype=np.float64) / 100
    spectrum = pyworld.cheaptrick(audio, f0, timestamps, sample_rate)
    noise = pyworld.d4c(audio, f0, timestamps, sample_rate)
    shifted_f0 = 2 * f0
    # A near-fixed spectral envelope at very high F0 can leave almost all the
    # power in the first harmonic. Progressively lift the envelope so the
    # higher harmonics retain energy, then bound any remaining dominant peak.
    high = np.clip((shifted_f0 - 1100.) / 500., 0., 1.)
    ratios = 1.15 + .85 * high
    frequencies = np.linspace(0, sample_rate / 2, spectrum.shape[1])
    spectrum = np.array([np.interp(frequencies / ratio, frequencies, row)
                         for row, ratio in zip(spectrum, ratios, strict=True)])
    fundamental_band = np.exp(-.5 * ((frequencies - shifted_f0[:, None]) / 650.) ** 2)
    noise = np.maximum(noise, .45 * high[:, None] * fundamental_band)
    output = pyworld.synthesize(shifted_f0, spectrum, noise, sample_rate, frame_period=10.)
    drift = len(output) - len(audio)
    if abs(drift) > sample_rate // 50 or not np.isfinite(output).all():
        raise RetuneError("Octave resynthesis returned unusable audio or length.")
    exact = np.pad(output, (0, max(0, -drift)))[:len(audio)]
    corrected, cut = _soften_dominant_upper_partials(exact, shifted_f0, sample_rate, tame_upper_harmonics=True)
    # Keep the original converted consonants well away from voiced boundaries.
    corrected = _retain_unvoiced(corrected, audio, voiced, sample_rate)
    return RetuneResult(corrected.astype(np.float32), len(audio), len(output), drift, cut)
