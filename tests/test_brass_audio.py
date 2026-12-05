"""Acoustic and behavioral tests for monophonic brass synthesis in brass_demo.audio."""

from __future__ import annotations

import math
import struct
import unittest

from brass_demo.audio import _BRASS_PROFILES, BrassAudioSynth, synthesize_brass_pcm
from brass_demo.models import ActiveNote, midi_to_freq, midi_to_note_name


def _note(
    midi: int,
    duration_beats: float = 1.0,
    velocity: int = 100,
    articulation: str = "legato",
) -> ActiveNote:
    return ActiveNote(
        midi=midi,
        note_name=midi_to_note_name(midi),
        voice="V1",
        duration_beats=duration_beats,
        remaining_beats=duration_beats,
        velocity=velocity,
        articulation=articulation,
    )


def _unpack(pcm: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


def _rms(samples: tuple[int, ...]) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _goertzel_power(samples: tuple[int, ...], freq_hz: float, sample_rate: int) -> float:
    if not samples:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / sample_rate
    coeff = 2.0 * math.cos(omega)
    q1 = 0.0
    q2 = 0.0
    for s in samples:
        q0 = coeff * q1 - q2 + float(s)
        q2 = q1
        q1 = q0
    power = q1 * q1 + q2 * q2 - coeff * q1 * q2
    return power / (len(samples) * len(samples))


def _upper_harmonic_ratio(
    samples: tuple[int, ...],
    f0: float,
    sample_rate: int,
    max_harmonic: int = 6,
) -> float:
    p1 = max(1.0, _goertzel_power(samples, f0, sample_rate))
    upper = sum(
        _goertzel_power(samples, f0 * h, sample_rate)
        for h in range(3, max_harmonic + 1)
        if f0 * h < sample_rate * 0.45
    )
    return upper / p1


class TestBrassAcousticProfiles(unittest.TestCase):
    def test_distinct_spectral_brightness_trumpet_gt_euphonium_gt_tuba(self) -> None:
        sr = 22050
        # Bb3 (MIDI 58, ~233.08 Hz) is in the shared playable range of Tuba, Euphonium, and Trumpet.
        midi = 58
        f0 = midi_to_freq(midi)
        n = _note(midi, velocity=105, articulation="legato")

        tuba_s = _unpack(synthesize_brass_pcm([n], 0.40, sample_rate=sr, instrument="tuba"))
        euph_s = _unpack(synthesize_brass_pcm([n], 0.40, sample_rate=sr, instrument="euphonium"))
        trp_s = _unpack(synthesize_brass_pcm([n], 0.40, sample_rate=sr, instrument="trumpet"))

        # Measure steady sustain window [0.10s .. 0.32s]
        sl = slice(int(0.10 * sr), int(0.32 * sr))
        r_tuba = _upper_harmonic_ratio(tuba_s[sl], f0, sr)
        r_euph = _upper_harmonic_ratio(euph_s[sl], f0, sr)
        r_trp = _upper_harmonic_ratio(trp_s[sl], f0, sr)

        self.assertGreater(r_euph, r_tuba * 1.25)
        self.assertGreater(r_trp, r_euph * 2.0)

    def test_sustained_breath_envelope_vs_staccato(self) -> None:
        sr = 22050
        legato_note = _note(58, velocity=100, articulation="legato")
        stacc_note = _note(58, velocity=100, articulation="staccato")

        legato_s = _unpack(synthesize_brass_pcm([legato_note], 0.80, sample_rate=sr, instrument="euphonium"))
        stacc_s = _unpack(synthesize_brass_pcm([stacc_note], 0.80, sample_rate=sr, instrument="euphonium"))

        early_rms = _rms(legato_s[int(0.10 * sr) : int(0.28 * sr)])
        late_rms = _rms(legato_s[int(0.42 * sr) : int(0.68 * sr)])
        self.assertGreater(early_rms, 1500.0)
        # True sustained breath: late sustain stays strong (> 75% of early sustain), not percussive decay.
        self.assertGreater(late_rms, early_rms * 0.75)

        # Staccato ends much earlier and is silent in the late window.
        stacc_late_rms = _rms(stacc_s[int(0.35 * sr) : int(0.65 * sr)])
        self.assertLess(stacc_late_rms, 50.0)

    def test_dynamic_brightness_bloom_on_attack(self) -> None:
        sr = 22050
        midi = 60  # C4
        f0 = midi_to_freq(midi)
        n = _note(midi, velocity=115, articulation="legato")

        samples = _unpack(synthesize_brass_pcm([n], 0.35, sample_rate=sr, instrument="trumpet"))

        # Very early onset [0 .. 12ms] should be warmer (lower upper-harmonic ratio) than bloomed sustain [60ms .. 220ms].
        early = samples[0 : int(0.012 * sr)]
        sustain = samples[int(0.06 * sr) : int(0.22 * sr)]
        r_early = _upper_harmonic_ratio(early, f0, sr)
        r_sustain = _upper_harmonic_ratio(sustain, f0, sr)
        self.assertGreater(r_sustain, r_early * 1.15)

    def test_velocity_controls_brass_brightness_and_level(self) -> None:
        sr = 22050
        midi = 60
        f0 = midi_to_freq(midi)
        sl = slice(int(0.08 * sr), int(0.26 * sr))

        pp_s = _unpack(synthesize_brass_pcm([_note(midi, velocity=40)], 0.30, sample_rate=sr, instrument="trumpet"))
        ff_s = _unpack(synthesize_brass_pcm([_note(midi, velocity=120)], 0.30, sample_rate=sr, instrument="trumpet"))

        self.assertGreater(_rms(ff_s[sl]), _rms(pp_s[sl]) * 1.8)
        self.assertGreater(_upper_harmonic_ratio(ff_s[sl], f0, sr), _upper_harmonic_ratio(pp_s[sl], f0, sr) * 1.25)

    def test_no_clipping_and_instrument_switching_headless_safe(self) -> None:
        sr = 22050
        for inst, midi in (("tuba", 36), ("euphonium", 52), ("trumpet", 72)):
            pcm = synthesize_brass_pcm(
                [_note(midi, velocity=127, articulation="accent")],
                0.25,
                sample_rate=sr,
                instrument=inst,
            )
            samples = _unpack(pcm)
            self.assertTrue(all(-32767 <= s <= 32767 for s in samples))
            self.assertGreater(max(abs(s) for s in samples), 1500)

        synth = BrassAudioSynth(enabled=False, sample_rate=sr, instrument="tuba")
        self.assertEqual(synth.instrument, "tuba")
        synth.set_instrument("euphonium")
        self.assertEqual(synth.instrument, "euphonium")
        synth.set_instrument("trumpet")
        self.assertEqual(synth.instrument, "trumpet")
        synth.play_notes([_note(67)], bpm=120)
        synth.stop_all()
        synth.close()

    def test_steady_wind_sustain_no_percussive_decay(self) -> None:
        for profile in _BRASS_PROFILES.values():
            self.assertFalse(hasattr(profile, "sustain_decay_rate"))

        sr = 22050
        held = _note(58, duration_beats=4.0, velocity=100, articulation="legato")
        samples = _unpack(synthesize_brass_pcm([held], 2.0, sample_rate=sr, instrument="tuba"))
        early_rms = _rms(samples[int(0.20 * sr) : int(0.50 * sr)])
        late_rms = _rms(samples[int(1.30 * sr) : int(1.80 * sr)])
        self.assertGreater(early_rms, 1500.0)
        # Steady wind-supported sustain should not decay exponentially like a struck percussive string.
        self.assertGreater(late_rms, early_rms * 0.95)

    def test_articulations_non_legato_gate_and_marcato_punch(self) -> None:
        sr = 22050
        dur = 1.0
        non_leg = _unpack(
            synthesize_brass_pcm([_note(60, velocity=100, articulation="non_legato")], dur, sample_rate=sr, instrument="trumpet")
        )
        # ~80% gate: strong in middle, silent in final 15%.
        self.assertGreater(_rms(non_leg[int(0.15 * sr) : int(0.65 * sr)]), 1500.0)
        self.assertLess(_rms(non_leg[int(0.86 * sr) : int(0.98 * sr)]), 50.0)

        marc = _unpack(
            synthesize_brass_pcm([_note(60, velocity=100, articulation="marcato")], 0.50, sample_rate=sr, instrument="trumpet")
        )
        leg = _unpack(
            synthesize_brass_pcm([_note(60, velocity=100, articulation="legato")], 0.50, sample_rate=sr, instrument="trumpet")
        )
        # Marcato has a punchier, higher-energy attack window than legato.
        marc_attack_rms = _rms(marc[0 : int(0.045 * sr)])
        leg_attack_rms = _rms(leg[0 : int(0.045 * sr)])
        self.assertGreater(marc_attack_rms, leg_attack_rms * 1.15)

    def test_low_tuba_notes_audible_with_strong_harmonics(self) -> None:
        sr = 22050
        for midi in (28, 29, 34):  # E1 (41.2 Hz), F1 (43.7 Hz), Bb1 (58.3 Hz)
            f0 = midi_to_freq(midi)
            samples = _unpack(
                synthesize_brass_pcm(
                    [_note(midi, velocity=100, articulation="legato")],
                    0.45,
                    sample_rate=sr,
                    instrument="tuba",
                )
            )
            self.assertTrue(all(-32767 <= s <= 32767 for s in samples))
            sustain = samples[int(0.10 * sr) : int(0.35 * sr)]
            self.assertGreater(_rms(sustain), 4000.0)

            p1 = _goertzel_power(sustain, f0, sr)
            p2 = _goertzel_power(sustain, f0 * 2.0, sr)
            p3 = _goertzel_power(sustain, f0 * 3.0, sr)
            p4 = _goertzel_power(sustain, f0 * 4.0, sr)
            self.assertGreater(p1, 0.0)
            # Strong 2nd, 3rd, and 4th harmonics ensure 41-58 Hz tuba notes speak audibly.
            self.assertGreater(p2, p1 * 0.65)
            self.assertGreater(p3, p1 * 0.25)
            self.assertGreater(p4, p1 * 0.05)

            # Short staccato low notes should also speak clearly without attack starving.
            short_samples = _unpack(
                synthesize_brass_pcm(
                    [_note(midi, duration_beats=0.25, velocity=100, articulation="staccato")],
                    0.08,
                    sample_rate=sr,
                    instrument="tuba",
                )
            )
            self.assertGreater(_rms(short_samples), 1500.0)


if __name__ == "__main__":
    unittest.main()
