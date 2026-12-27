"""Deterministic pitch-planning and retry tests, without checkpoints or FFmpeg."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from music_runtime.workers import rift_domain as domain, rift_phrase_quality as pq
from music_runtime.workers.rift_sections import Phrase, RATE


def track(hz, frames=400):
    return np.full(frames, hz, dtype=float), np.ones(frames)


def metrics(source, output, shift=0):
    return pq._upper_register_metrics(*source, *output, expected_shift=shift)


class RegisterTests(unittest.TestCase):
    def test_rejects_wrong_direction_with_pooled_and_phrase_agreement(self):
        for hz, direction in [(110, 12), (523.25, -12)]:
            tracks = [track(hz)] * 5
            risk = domain.song_register_risk(tracks, [54, 60, 66])
            self.assertTrue(risk[-direction]["reject"])
            self.assertFalse(risk[direction]["reject"])
            self.assertEqual(domain.plan_song_octave(tracks, [54, 60, 66]).octave_shift, direction)
        self.assertEqual(domain.song_register_risk(tracks[:3], [54, 60, 66]), {})
        self.assertEqual(domain.song_register_risk(tracks, []), {})

    def test_one_long_phrase_does_not_veto_other_phrases(self):
        tracks = [track(440, 1200)] + [track(110, 120)] * 4
        risk = domain.song_register_risk(tracks, [54, 60, 66])
        self.assertGreater(risk[12]["tail_cost_increase"], 1.5)
        self.assertFalse(risk[12]["reject"])

    def test_audition_rejects_higher_scoring_wrong_direction(self):
        phrases = [Phrase(i * 4 * RATE, (i + 1) * 4 * RATE, "pause") for i in range(4)]
        for hz, desired in [(110, 12), (523.25, -12)]:
            mono = np.full(phrases[-1].end, hz, dtype=np.float32)

            def preview(audio, excerpt, shift, *args, **kwargs):
                return np.full(1, hz * 2 ** (shift / 12))

            def compare(*args):
                return {"median_gain_db": 2. if args[-1] == desired else 4.}

            with patch.object(pq, "_octave_probe_render_candidate", side_effect=preview), \
                    patch.object(pq, "compare_shifted_periodicity", side_effect=compare):
                selected, report = pq._trial_song_octaves(
                    mono, phrases, [track(hz)] * 4, lambda audio: track(audio[0]), None,
                    {"pitch_range": [54, 60, 66]}, None, None, None,
                )
            self.assertEqual(selected, desired)
            self.assertEqual(report["candidates"][str(-desired)]["rejection_reason"],
                             "candidate_worsens_speaker_register")
            json.dumps(report, allow_nan=False)

    def test_short_phrases_retain_reliable_song_plan_without_audition(self):
        samples = (.1 * np.sin(2 * np.pi * 110 * np.arange(8 * RATE) / RATE)).astype(np.float32)
        models = Mock()
        models.embedding.return_value = np.ones(3)
        cfg = dict(key_shift=0, domain_alignment=True, pitch_range=[54, 60, 66],
                   song_fourth_available=True, allow_octave_jump=True, allow_song_octave_detection=True,
                   _song_octave_trial_preserve_rng=Mock(), robust_f0=1,
                   spk_cfg_strength=.55, ds_cfg_strength=.1, cfg_rescale=.7)
        phrases = [Phrase(i * 2 * RATE, (i + 1) * 2 * RATE, "pause") for i in range(4)]
        infer = Mock(return_value=[(0, samples, None)])
        with patch.object(pq, "phrase_boundaries", return_value=phrases):
            _, report = pq.convert_phrases(samples, lambda audio: track(220 if infer.called else 110,
                                           len(audio) // 441), infer, cfg, models, None)
        self.assertEqual(report["song_octave_shift"], 12)
        self.assertEqual(report["song_octave_source"], "automatic")
        self.assertEqual(report["song_octave_trials"]["reason"], "insufficient_spaced_voiced_excerpts")

    def test_previews_capture_sustained_extremes_at_phrase_edges(self):
        phrases = [Phrase(i * 12 * RATE, (i + 1) * 12 * RATE, "pause") for i in range(5)]
        tracks = [track(220, 1200) for _ in phrases]
        tracks[1][0][:100] = 110
        tracks[3][0][-100:] = 660
        tracks[0][0][200:203] = 1200
        audio = np.zeros(phrases[-1].end, dtype=np.float32)
        excerpts = pq._select_octave_probe_excerpts(audio, phrases, tracks, cover_song=True)
        self.assertEqual(len(excerpts), 5)
        self.assertEqual(excerpts[0]["start"], phrases[1].start)
        self.assertEqual(excerpts[1]["end"], phrases[3].end)
        self.assertEqual(len({e["phrase_index"] for e in excerpts}), len(excerpts))

    def test_local_octave_flip_with_full_voicing(self):
        source, distorted = track(220, 1000), track(220, 1000)
        distorted[0][700:740] = 440
        bad = metrics(source, distorted)
        clean = metrics(source, source)
        self.assertEqual(bad["voiced_frame_loss"], 0)
        self.assertGreater(bad["expected_octave_coverage"], .95)
        self.assertIn("localized_pitch_loss", pq._pitch_faults(bad, 0))
        self.assertTrue(pq._pitch_recovered(clean, bad, 0))
        self.assertFalse(pq._pitch_safe(bad, clean, 0))
        pairs = [(clean, bad, {"median_gain_db": 3.})] * 4
        self.assertEqual(pq._rendered_octave_assessment(pairs, 4, 0)[1], "candidate_local_pitch_regression")

    def test_sparse_breaths_and_timing_jitter_do_not_trigger(self):
        source = track(180)
        source[1][:380] = .1
        self.assertFalse(pq._pitch_faults(metrics(source, track(0)), 0))
        delayed = track(180)
        delayed[0][:3] = 0
        self.assertFalse(pq._pitch_faults(metrics(track(180), delayed), 0))

    def test_time_windows_avoid_a_long_unvoiced_gap(self):
        f0, confidence = track(220, 1200)
        confidence[200:1000] = 0
        window = pq._register_windows(f0, confidence >= .3)
        start = window["time_start"]
        self.assertGreaterEqual(confidence[start:start + 400].sum(), 180)

    def test_failed_half_speed_measurement_keeps_native_pitch(self):
        native = track(1200)
        pitch = Mock(side_effect=[native, RuntimeError("pitch unavailable")])
        result = pq._upper_register_pitch(np.ones(RATE), pitch, *track(600))
        np.testing.assert_array_equal(result, native)

    def test_both_directions_preserve_final_pitch(self):
        for hz, shift, expected in [(200, -12, (4, 8)), (500, 0, (-4,)), (100, 0, (4,))]:
            source = track(hz)
            primary = metrics(source, track(0), shift)
            self.assertEqual(pq._support_lifts(primary, shift, [54, 60, 66]), expected)
            for error in (0, 12):
                candidate = metrics(source, track(hz * 2 ** ((shift + error) / 12)), shift)
                accepted, _, _ = pq._rescue_candidate_quality(candidate, primary, expected_shift=shift)
                self.assertEqual(accepted, error == 0)

    def test_weak_evidence_never_overrides_manual_shift(self):
        settings = dict(key_shift=-3, domain_alignment=True, pitch_range=[54, 60, 66],
                        domain_ffmpeg="ffmpeg", allow_octave_jump=True, allow_song_octave_detection=True)
        result = pq._song_octave_choice([track(110)] * 5, None, settings, domain)
        self.assertEqual(result[2], "manual_key_shift_priority")
        plan = pq._phrase_domain_plan(domain, None, track(110), 12, None, settings)
        self.assertEqual((plan.octave_shift, plan.virtual_lift), (-3, 0))

    def test_low_register_pipeline_retries_and_restores_or_keeps_primary(self):
        samples = (.1 * np.sin(2 * np.pi * 200 * np.arange(4 * RATE) / RATE)).astype(np.float32)
        models = Mock()
        models.embedding.return_value = np.ones(3)
        cfg = dict(key_shift=0, song_octave_shift=-12, domain_alignment=True, pitch_range=[54, 60, 66],
                   domain_ffmpeg="ffmpeg", robust_f0=1, spk_cfg_strength=.55, ds_cfg_strength=.1, cfg_rescale=.7)
        for broken in (False, True):
            calls = []

            def infer(segments, guidance, shift, **options):
                calls.append(shift)
                return [(0, samples.copy(), None)]

            def pitch(audio):
                if not calls:
                    return track(200)
                if calls[-1] == -12:
                    result = track(100)
                    result[0][150:195] = 0
                    return result
                return track(200 if broken else 100)

            with patch.object(pq, "phrase_boundaries", return_value=[Phrase(0, len(samples), "end")]), \
                    patch.object(pq, "_retune_candidate", return_value=(samples, {})):
                audio, report = pq.convert_phrases(samples, pitch, infer, cfg, models, None)
            check = report["sections"][0]
            self.assertEqual(len(audio), len(samples))
            self.assertEqual(calls, [-12, -12, -8, -4] if broken else [-12, -12, -8])
            self.assertEqual(check["domain_register_rescue"]["candidate_applied"], not broken)
            self.assertEqual(check["key_shift"], -12)
            self.assertEqual(bool(check["pitch_faults"]), broken)
            json.dumps(report, allow_nan=False)

    def test_severe_ensemble_loss_can_recover_without_retuning(self):
        samples = (.1 * np.sin(2 * np.pi * 220 * np.arange(4 * RATE) / RATE)).astype(np.float32)
        models = Mock()
        models.embedding.return_value = np.ones(3)
        cfg = dict(key_shift=0, domain_alignment=True, pitch_range=[], robust_f0=1,
                   spk_cfg_strength=.55, ds_cfg_strength=.1, cfg_rescale=.7)
        calls = []

        def infer(segments, guidance, shift, **options):
            calls.append((guidance.robust_f0, shift))
            return [(0, samples, None)]

        def pitch(audio):
            result = track(220)
            if calls and calls[-1][0]:
                result[0][150:200] = 0
            return result

        with patch.object(pq, "phrase_boundaries", return_value=[Phrase(0, len(samples), "end")]):
            _, report = pq.convert_phrases(samples, pitch, infer, cfg, models, None)
        self.assertEqual(calls, [(1, 0), (2, 0), (0, 0)])
        self.assertTrue(report["sections"][0]["domain_register_rescue"]["candidate_applied"])
        self.assertFalse(report["needs_review"])

        cfg["cpu_optimized"] = True
        calls.clear()
        with patch.object(pq, "phrase_boundaries", return_value=[Phrase(0, len(samples), "end")]):
            _, report = pq.convert_phrases(samples, pitch, infer, cfg, models, None)
        self.assertEqual(calls, [(1, 0)])
        self.assertFalse(report["sections"][0]["domain_register_rescue"]["candidate_attempted"])
        self.assertTrue(report["needs_review"])

    def test_cpu_still_retries_severe_loss(self):
        samples = (.1 * np.sin(2 * np.pi * 220 * np.arange(4 * RATE) / RATE)).astype(np.float32)
        models = Mock()
        models.embedding.return_value = np.ones(3)
        cfg = dict(key_shift=0, domain_alignment=True, pitch_range=[], robust_f0=1, cpu_optimized=True,
                   spk_cfg_strength=.55, ds_cfg_strength=.1, cfg_rescale=.7)
        calls = []

        def infer(segments, guidance, shift, **options):
            calls.append(shift)
            return [(0, samples, None)]

        def pitch(audio):
            result = track(220)
            if len(calls) == 1:
                result[0][100:300] = 0
            return result

        with patch.object(pq, "phrase_boundaries", return_value=[Phrase(0, len(samples), "end")]):
            _, report = pq.convert_phrases(samples, pitch, infer, cfg, models, None)
        self.assertEqual(calls, [0, 0])
        self.assertTrue(report["sections"][0]["accepted_retry"])


if __name__ == "__main__":
    unittest.main()
