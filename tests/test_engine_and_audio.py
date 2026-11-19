"""Unit tests for piano_demo.models, piano_demo.audio, and piano_demo.decision_tree."""

from __future__ import annotations

from array import array
import math
import struct
import threading
import time
import unittest

from piano_demo.audio import PianoAudioSynth, synthesize_chord_pcm
from piano_demo.config import AppConfig
from piano_demo.decision_client import (
    DecisionAnswer,
    DecisionModelError,
    DecisionQuestion,
    DecisionResponse,
)
from piano_demo.decision_tree import (
    _BASS_PITCH_CRITERIA,
    _BEAT_16TH_MASK_CRITERIA,
    _BEAT_16TH_MASKS,
    _CHORD_INTERVALS,
    _CHORD_INVERSION_CRITERIA,
    _DURATION_BEATS,
    _DURATION_CRITERIA,
    _TREBLE_PITCH_CRITERIA,
    PianoDecisionEngine,
    build_chord_pitches,
)
from piano_demo.models import (
    MAX_NOTES_PER_VOICE,
    MIDI_MAX,
    MIDI_MIN,
    ActiveNote,
    DecisionTraceEntry,
    PedalState,
    PianoStateSnapshot,
    ScheduledEvent,
    ScrollNote,
    format_beat_subdivision,
    is_black_key,
    midi_to_freq,
    midi_to_note_name,
    note_name_to_midi,
)


class FakeDecisionClient:
    """Deterministic fake SystemOneDecisionClient driven by stage handlers."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver
        self.calls: list[tuple[dict, list[str]]] = []
        self._lock = threading.Lock()

    def decide(self, state, questions, cancel_event=None) -> DecisionResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise DecisionModelError("Decision request cancelled")

        qlist = list(questions.values()) if isinstance(questions, dict) else list(questions)
        with self._lock:
            self.calls.append((dict(state), [q.key for q in qlist]))
            call_no = len(self.calls)
        answers = self._resolver(state, qlist, call_no, cancel_event)
        return DecisionResponse(model="jev-1.13-free", answers=answers, latency_ms=1.0)


def _choice(key: str, choice: str, conf: float = 0.9) -> DecisionAnswer:
    return DecisionAnswer(
        key=key,
        qtype="choice",
        choice=choice,
        probabilities={choice: conf},
        confidence=conf,
    )


def _noul(key: str, val: float) -> DecisionAnswer:
    return DecisionAnswer(key=key, qtype="noul", noul=val, confidence=val)


class TestModels(unittest.TestCase):
    def test_88_key_range_and_names(self) -> None:
        self.assertEqual(MIDI_MIN, 21)
        self.assertEqual(MIDI_MAX, 108)
        self.assertEqual(MAX_NOTES_PER_VOICE, 4)
        self.assertEqual(midi_to_note_name(21), "A0")
        self.assertEqual(midi_to_note_name(60), "C4")
        self.assertEqual(midi_to_note_name(61), "C#4")
        self.assertEqual(midi_to_note_name(108), "C8")

        self.assertEqual(note_name_to_midi("A0"), 21)
        self.assertEqual(note_name_to_midi("C4"), 60)
        self.assertEqual(note_name_to_midi("C#4"), 61)
        self.assertEqual(note_name_to_midi("Db4"), 61)
        self.assertEqual(note_name_to_midi("Bb3"), 58)
        self.assertEqual(note_name_to_midi("Cb4"), 59)
        self.assertEqual(note_name_to_midi("B#3"), 60)

        for m in range(MIDI_MIN, MIDI_MAX + 1):
            self.assertEqual(note_name_to_midi(midi_to_note_name(m)), m)

    def test_invalid_midi_and_names_raise(self) -> None:
        for bad_midi in (20, 109, -1, True):
            with self.assertRaises(ValueError):
                midi_to_note_name(bad_midi)  # type: ignore[arg-type]
        for bad_name in ("G#0", "C#8", "H4", "C", ""):
            with self.assertRaises(ValueError):
                note_name_to_midi(bad_name)

    def test_black_keys_and_frequencies(self) -> None:
        self.assertFalse(is_black_key(21))  # A0
        self.assertTrue(is_black_key(22))   # A#0
        self.assertFalse(is_black_key(60))  # C4
        self.assertTrue(is_black_key(61))   # C#4
        self.assertFalse(is_black_key(64))  # E4
        self.assertFalse(is_black_key(65))  # F4

        self.assertAlmostEqual(midi_to_freq(69), 440.0, places=5)
        self.assertAlmostEqual(midi_to_freq(57), 220.0, places=5)
        self.assertAlmostEqual(midi_to_freq(81), 880.0, places=5)

    def test_snapshot_defaults_scroll_note_and_scheduled_event(self) -> None:
        snap = PianoStateSnapshot()
        self.assertEqual(snap.bpm, 0)
        self.assertEqual(snap.v1_clef, "Treble")
        self.assertEqual(snap.v2_clef, "Bass")
        self.assertEqual(snap.v1_active_count, 0)
        self.assertEqual(snap.v2_active_count, 0)
        self.assertEqual(snap.v1_max_notes, MAX_NOTES_PER_VOICE)
        self.assertEqual(snap.v2_max_notes, MAX_NOTES_PER_VOICE)
        self.assertEqual(snap.v1_style, "idle")
        self.assertEqual(snap.v2_style, "idle")
        self.assertEqual(snap.opening_dynamic, "mp")
        self.assertFalse(snap.pickup_measure)
        self.assertEqual(snap.queued_events, 0)
        self.assertEqual(snap.prebuffer_target, 8)
        self.assertEqual(snap.playhead_tick, 0)
        self.assertEqual(snap.scroll_notes, [])
        self.assertEqual(snap.abc_score, "")
        self.assertEqual(snap.subdivision_index, 0)
        self.assertEqual(snap.subdivision_label, "1")
        self.assertEqual(snap.superposition_score, 0.0)
        self.assertEqual(snap.composition_beats_count, 0)
        self.assertEqual(snap.unresolved_tension_beats, 0)
        self.assertEqual(snap.superposition_retries, 0)
        self.assertEqual(snap.sound_good_verdict, "")
        self.assertFalse(hasattr(snap, "lh_free_fingers"))
        self.assertFalse(hasattr(snap, "rh_free_fingers"))

        note = ActiveNote(60, "C4", "V1", 1.0, 1.0, 80, "legato")
        self.assertEqual(note.voice, "V1")
        self.assertEqual(note.onset_offset_sec, 0.0)
        self.assertFalse(hasattr(note, "hand"))
        self.assertFalse(hasattr(note, "finger"))

        s_note = ScrollNote(
            start_tick=4,
            duration_ticks=6,
            midi=64,
            note_name="E4",
            voice="V1",
            measure=1,
        )
        self.assertEqual(s_note.articulation, "legato")
        self.assertFalse(s_note.rolled)

        ev = ScheduledEvent(event_index=1, is_ending=True)
        self.assertEqual(ev.event_index, 1)
        self.assertEqual(ev.tick_index, 0)
        self.assertTrue(ev.is_ending)
        self.assertEqual(ev.step_beats, 0.25)
        self.assertEqual(ev.v1_style, "idle")
        self.assertEqual(ev.v2_style, "idle")
        self.assertEqual(ev.v1_clef, "Treble")
        self.assertEqual(ev.v2_clef, "Bass")
        self.assertEqual(ev.roll_frames, [])
        self.assertEqual(ev.subdivision_index, 0)
        self.assertEqual(ev.subdivision_label, "1")

    def test_format_beat_subdivision(self) -> None:
        self.assertEqual(format_beat_subdivision(1.0), (0, "1"))
        self.assertEqual(format_beat_subdivision(1.25), (1, "1e"))
        self.assertEqual(format_beat_subdivision(1.5), (2, "1&"))
        self.assertEqual(format_beat_subdivision(1.75), (3, "1a"))
        self.assertEqual(format_beat_subdivision(2.0), (0, "2"))
        self.assertEqual(format_beat_subdivision(4.75), (3, "4a"))
        self.assertEqual(format_beat_subdivision(1.9999), (0, "2"))


class TestAudioSynth(unittest.TestCase):
    @staticmethod
    def _rms(pcm: bytes) -> float:
        samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples))

    def test_synthesize_silence_and_empty_duration(self) -> None:
        self.assertEqual(synthesize_chord_pcm([], 0.0, sample_rate=22050), b"")
        silence = synthesize_chord_pcm([], 0.1, sample_rate=22050)
        self.assertEqual(len(silence), 2205 * 2)
        self.assertEqual(self._rms(silence), 0.0)

    def test_synthesize_chord_and_soft_pedal_scaling(self) -> None:
        chord = [
            ActiveNote(60, "C4", "V1", 1.0, 1.0, 100, "legato"),
            ActiveNote(64, "E4", "V1", 1.0, 1.0, 100, "legato"),
            ActiveNote(67, "G4", "V1", 1.0, 1.0, 100, "legato"),
        ]
        loud_pcm = synthesize_chord_pcm(chord, 0.25, sample_rate=22050, soft=False)
        soft_pcm = synthesize_chord_pcm(chord, 0.25, sample_rate=22050, soft=True)

        self.assertEqual(len(loud_pcm), int(round(0.25 * 22050)) * 2)
        self.assertEqual(len(soft_pcm), len(loud_pcm))
        loud_rms = self._rms(loud_pcm)
        soft_rms = self._rms(soft_pcm)
        self.assertGreater(loud_rms, 500.0)
        self.assertGreater(loud_rms, soft_rms * 1.25)

    def test_clipping_prevention_on_eight_note_ff_chord(self) -> None:
        eight_notes = [
            ActiveNote(36 + i * 3, midi_to_note_name(36 + i * 3), "V1" if i >= 4 else "V2", 1.0, 1.0, 127, "accent")
            for i in range(8)
        ]
        pcm = synthesize_chord_pcm(eight_notes, 0.15, sample_rate=22050)
        arr = array("h")
        arr.frombytes(pcm)
        self.assertTrue(all(-32767 <= s <= 32767 for s in arr))
        self.assertGreater(max(abs(s) for s in arr), 1000)

    def test_piano_audio_synth_headless_safe(self) -> None:
        synth = PianoAudioSynth(enabled=True, sample_rate=22050)
        note = ActiveNote(60, "C4", "V1", 0.5, 0.5, 90, "legato")
        synth.play_notes([note], bpm=120, pedals=PedalState(sustain=False, soft=False))
        synth.set_enabled(False)
        self.assertFalse(synth.enabled)
        synth.play_notes([note], bpm=120, pedals=PedalState())
        synth.stop_all()
        synth.close()


class TestDecisionEngine(unittest.TestCase):
    def _fast_config(
        self,
        prebuffer_events: int = 2,
        queue_maxsize: int = 16,
    ) -> AppConfig:
        return AppConfig(
            audio_enabled=False,
            prebuffer_events=prebuffer_events,
            queue_maxsize=queue_maxsize,
        )

    @staticmethod
    def _setup_defaults(overrides: dict[str, str] | None = None) -> dict[str, str]:
        defaults = {
            "key_signature": "C major",
            "musical_style": "classical_lyrical",
            "time_signature": "4/4",
            "tempo_bpm": "124",
            "v1_clef": "Treble",
            "v2_clef": "Bass",
            "pickup_measure": "beat_1",
            "opening_dynamic": "mp",
        }
        if overrides:
            defaults.update(overrides)
        return defaults

    @classmethod
    def _answer_setup_if_applicable(
        cls,
        questions: DecisionQuestion | list[DecisionQuestion],
        overrides: dict[str, str] | None = None,
    ) -> dict[str, DecisionAnswer] | None:
        setup_map = cls._setup_defaults(overrides)
        qlist = [questions] if isinstance(questions, DecisionQuestion) else list(questions)
        if qlist and all(q.key in setup_map for q in qlist):
            return {q.key: _choice(q.key, setup_map[q.key]) for q in qlist}
        return None

    @staticmethod
    def _answer_v1_rhythm_and_pedals(
        questions: list[DecisionQuestion],
        v1_masks: dict[int, str] | str = "x...",
        sustain: str = "up",
        soft: str = "up",
    ) -> dict[str, DecisionAnswer]:
        ans: dict[str, DecisionAnswer] = {}
        for q in questions:
            if q.key.startswith("v1_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = v1_masks.get(b, "....") if isinstance(v1_masks, dict) else v1_masks
                ans[q.key] = _choice(q.key, val)
            elif q.key == "sustain_pedal":
                ans[q.key] = _choice(q.key, sustain)
            elif q.key == "soft_pedal":
                ans[q.key] = _choice(q.key, soft)
        return ans

    @staticmethod
    def _answer_v2_rhythm(
        questions: list[DecisionQuestion],
        v2_masks: dict[int, str] | str = "....",
    ) -> dict[str, DecisionAnswer]:
        ans: dict[str, DecisionAnswer] = {}
        for q in questions:
            if q.key.startswith("v2_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = v2_masks.get(b, "....") if isinstance(v2_masks, dict) else v2_masks
                ans[q.key] = _choice(q.key, val)
        return ans

    @staticmethod
    def _answer_call_c(
        questions: list[DecisionQuestion],
        durations: dict[str, str] | str = "quarter",
        qualities: dict[str, str] | str = "major",
        inversions: dict[str, str] | str = "root_position",
        styles: dict[str, str] | str = "chord_block",
        actions: dict[str, str] | str = "chord_block",
        articulations: dict[str, str] | str = "legato",
        dynamics: dict[str, str] | str = "mf",
    ) -> dict[str, DecisionAnswer]:
        ans: dict[str, DecisionAnswer] = {}
        for q in questions:
            if q.key.endswith("_duration"):
                val = durations.get(q.key, "quarter") if isinstance(durations, dict) else durations
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_chord_quality"):
                val = qualities.get(q.key, "major") if isinstance(qualities, dict) else qualities
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_chord_inversion"):
                val = (
                    inversions.get(q.key, "root_position")
                    if isinstance(inversions, dict)
                    else inversions
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_chord_style"):
                val = styles.get(q.key, "chord_block") if isinstance(styles, dict) else styles
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_action"):
                val = actions.get(q.key, "chord_block") if isinstance(actions, dict) else actions
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_articulation"):
                val = (
                    articulations.get(q.key, "legato")
                    if isinstance(articulations, dict)
                    else articulations
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_dynamic"):
                val = dynamics.get(q.key, "mf") if isinstance(dynamics, dict) else dynamics
                ans[q.key] = _choice(q.key, val)
        return ans

    @staticmethod
    def _superposition_answers(
        winner: int = 1,
        scores: dict[int, float] | None = None,
        k: int = 3,
        verdicts: dict[int, str] | None = None,
        sound_good_confs: dict[int, float] | None = None,
        too_repetitive: dict[int, float] | None = None,
        is_song_done: float | None = None,
    ) -> dict[str, DecisionAnswer]:
        default_scores = scores or {
            i: (0.91 if i == winner else 0.45) for i in range(1, k + 1)
        }
        default_verdicts = verdicts or {
            i: ("yes" if default_scores.get(i, 0.4) >= 0.5 else "no")
            for i in range(1, k + 1)
        }
        ans: dict[str, DecisionAnswer] = {}
        for i in range(1, k + 1):
            verdict_i = default_verdicts.get(i, "yes")
            sg_conf = (
                sound_good_confs[i]
                if sound_good_confs and i in sound_good_confs
                else 1.0
            )
            ans[f"candidate_{i}_sound_good"] = _choice(
                f"candidate_{i}_sound_good",
                verdict_i,
                conf=sg_conf,
            )
            ans[f"candidate_{i}_makes_sense"] = _noul(
                f"candidate_{i}_makes_sense",
                default_scores.get(i, 0.4),
            )
            ans[f"candidate_{i}_too_repetitive"] = _noul(
                f"candidate_{i}_too_repetitive",
                (too_repetitive or {}).get(i, 0.10),
            )
        if k > 1:
            ans["superposition_choice"] = _choice(
                "superposition_choice",
                f"candidate_{winner}",
                conf=default_scores.get(winner, 0.91),
            )
        if is_song_done is not None:
            ans["is_song_done"] = _noul("is_song_done", is_song_done)
        return ans

    def test_complete_8_durations_16_masks_25_chromatic_pitches_and_19_chords_4_inversions(self) -> None:
        self.assertEqual(
            _DURATION_BEATS,
            {
                "sixteenth": 0.25,
                "eighth": 0.5,
                "dotted_eighth": 0.75,
                "quarter": 1.0,
                "dotted_quarter": 1.5,
                "half": 2.0,
                "dotted_half": 3.0,
                "whole": 4.0,
            },
        )
        self.assertEqual(set(_DURATION_CRITERIA.keys()), set(_DURATION_BEATS.keys()))

        expected_masks = (
            "....",
            "x...",
            ".x..",
            "..x.",
            "...x",
            "xx..",
            "x.x.",
            "x..x",
            ".xx.",
            ".x.x",
            "..xx",
            "xxx.",
            "xx.x",
            "x.xx",
            ".xxx",
            "xxxx",
        )
        self.assertEqual(_BEAT_16TH_MASKS, expected_masks)
        self.assertEqual(len(_BEAT_16TH_MASKS), 16)
        self.assertEqual(set(_BEAT_16TH_MASK_CRITERIA.keys()), set(expected_masks))

        # Full 25-note chromatic bass (C2..C4) & treble (C4..C6) menus covering all 12 pitch classes
        self.assertEqual(len(_BASS_PITCH_CRITERIA), 25)
        self.assertEqual(len(_TREBLE_PITCH_CRITERIA), 25)
        bass_midis = [note_name_to_midi(p) for p in _BASS_PITCH_CRITERIA]
        treble_midis = [note_name_to_midi(p) for p in _TREBLE_PITCH_CRITERIA]
        self.assertEqual(bass_midis, list(range(36, 61)))
        self.assertEqual(treble_midis, list(range(60, 85)))
        self.assertEqual({m % 12 for m in bass_midis}, set(range(12)))
        self.assertEqual({m % 12 for m in treble_midis}, set(range(12)))

        # Full 19 chord qualities x 4 inversions (all <= 4 notes)
        expected_qualities = {
            "fifth",
            "octave",
            "major_third",
            "minor_third",
            "major",
            "minor",
            "diminished",
            "augmented",
            "sus2",
            "sus4",
            "major7",
            "minor7",
            "dominant7",
            "diminished7",
            "half_diminished7",
            "minor_major7",
            "major6",
            "minor6",
            "add9",
        }
        self.assertEqual(len(expected_qualities), 19)
        self.assertEqual(set(_CHORD_INTERVALS.keys()), expected_qualities)
        self.assertEqual(
            set(_CHORD_INVERSION_CRITERIA.keys()),
            {"root_position", "first_inversion", "second_inversion", "third_inversion"},
        )
        for quality in expected_qualities:
            for inv in _CHORD_INVERSION_CRITERIA:
                pitches = build_chord_pitches(60, quality, inv)
                self.assertGreaterEqual(len(pitches), 1)
                self.assertLessEqual(len(pitches), MAX_NOTES_PER_VOICE)

    def test_setup_passes_each_prior_answer_to_next_question(self) -> None:
        setup_calls: list[tuple[list[str], dict, list[str]]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "D minor",
                    "musical_style": "romantic_expressive",
                    "time_signature": "3/4",
                    "tempo_bpm": "108",
                    "v1_clef": "Treble",
                    "v2_clef": "Treble",
                    "pickup_measure": "pickup_anacrusis",
                    "opening_dynamic": "mf",
                },
            )
            if setup_ans is not None:
                setup_calls.append(
                    (
                        [q.key for q in questions],
                        dict(state.get("setup_decisions_so_far", {})),
                        [
                            str(state["key_signature"]),
                            str(state["musical_style"]),
                            str(state["time_signature"]),
                            str(state["bpm"]),
                            str(state["v1_clef"]),
                            str(state["v2_clef"]),
                            str(state["pickup_measure"]),
                            str(state["opening_dynamic"]),
                        ],
                    )
                )
                return setup_ans

            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "D4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {[x.key for x in questions]}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            [k for k, _, _ in setup_calls],
            [
                ["key_signature"],
                ["musical_style"],
                ["time_signature", "tempo_bpm"],
                ["v1_clef", "v2_clef", "pickup_measure", "opening_dynamic"],
            ],
        )
        self.assertEqual(setup_calls[0][1], {})
        self.assertEqual(setup_calls[1][1], {"key_signature": "D minor"})
        self.assertEqual(
            setup_calls[2][1],
            {"key_signature": "D minor", "musical_style": "romantic_expressive"},
        )
        self.assertEqual(
            setup_calls[3][1],
            {
                "key_signature": "D minor",
                "musical_style": "romantic_expressive",
                "time_signature": "3/4",
                "tempo_bpm": 108,
            },
        )

    def test_melody_first_v1_then_v2_cross_voice_visibility_and_zero_physical_fields(self) -> None:
        v2_states_seen: list[tuple[str, dict]] = []
        all_states_seen: list[dict] = []
        all_questions_seen: list[DecisionQuestion] = []
        call_stages: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            all_states_seen.append(dict(state))
            all_questions_seen.extend(questions)
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                call_stages.append("setup")
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                call_stages.append("v1_rhythm_pedals")
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "..x."},
                    sustain="down",
                )
            if keys == {"v1_t0_mode", "v1_t6_mode"}:
                call_stages.append("v1_modes")
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if keys == {"v1_t0_pitch"}:
                call_stages.append("v1_pitch_t0")
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E5")}
            if keys == {"v1_t6_pitch"}:
                call_stages.append("v1_pitch_t6")
                return {"v1_t6_pitch": _choice("v1_t6_pitch", "G5")}
            if "v1_articulation" in keys:
                call_stages.append("v1_call_c")
                return self._answer_call_c(
                    questions,
                    durations={"v1_t0_duration": "dotted_quarter", "v1_t6_duration": "eighth"},
                )
            if keys == {"v2_b1_mask", "v2_b2_mask"}:
                call_stages.append("v2_rhythm")
                v2_states_seen.append(("v2_rhythm", dict(state)))
                return self._answer_v2_rhythm(questions, v2_masks={1: "x...", 2: "...."})
            if keys == {"v2_t0_mode"}:
                call_stages.append("v2_mode")
                v2_states_seen.append(("v2_mode", dict(state)))
                return {"v2_t0_mode": _choice("v2_t0_mode", "chord")}
            if keys == {"v2_t0_chord_root"}:
                call_stages.append("v2_chord_root")
                v2_states_seen.append(("v2_chord_root", dict(state)))
                return {"v2_t0_chord_root": _choice("v2_t0_chord_root", "C3")}
            if "v2_articulation" in keys:
                call_stages.append("v2_call_c")
                v2_states_seen.append(("v2_call_c", dict(state)))
                return self._answer_call_c(questions, durations="half", qualities="fifth")
            if "superposition_choice" in keys:
                call_stages.append("superposition")
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Strict melody-first V1 -> V2 ordering
        self.assertEqual(
            call_stages,
            [
                "setup",
                "setup",
                "setup",
                "setup",
                "v1_rhythm_pedals",
                "v1_modes",
                "v1_pitch_t0",
                "v1_pitch_t6",
                "v1_call_c",
                "v2_rhythm",
                "v2_mode",
                "v2_chord_root",
                "v2_call_c",
                "superposition",
            ],
        )

        # V2 Rhythm AND ALL V2 Note Calls MUST see V1's exact ABC and structured events!
        self.assertEqual(len(v2_states_seen), 4)
        for label, st in v2_states_seen:
            with self.subTest(v2_call=label):
                self.assertIn("e6 g2", st["current_measure_v1_abc"])
                events = st["current_measure_v1_events"]
                self.assertEqual(len(events), 2)
                self.assertEqual(events[0]["tick_offset"], 0)
                self.assertEqual(events[0]["notes"][0]["note_name"], "E5")
                self.assertEqual(events[0]["notes"][0]["duration_beats"], 1.5)
                self.assertEqual(events[1]["tick_offset"], 6)
                self.assertEqual(events[1]["notes"][0]["note_name"], "G5")
                self.assertEqual(events[1]["notes"][0]["duration_beats"], 0.5)

        # Zero physical pianist keys or phrasing anywhere in state payloads or questions
        forbidden_state_keys = {
            "lh_free_fingers",
            "rh_free_fingers",
            "lh_fingers_state",
            "rh_fingers_state",
            "navigation_direction",
            "lh_clef",
            "rh_clef",
            "last_lh_action",
            "last_rh_action",
        }
        for st in all_states_seen:
            self.assertFalse(forbidden_state_keys & set(st.keys()))
            for hnote in st.get("held_notes", []):
                self.assertNotIn("hand", hnote)
                self.assertNotIn("finger", hnote)
        for q in all_questions_seen:
            low_inst = q.instructions.lower()
            self.assertNotIn("left hand", low_inst)
            self.assertNotIn("right hand", low_inst)
            self.assertNotIn("left foot", low_inst)
            self.assertNotIn("right foot", low_inst)
            self.assertNotIn("finger", low_inst)

    def test_measure_grid_16_masks_skips_dot_slots_with_zero_http_calls(self) -> None:
        v1_grid_qs: list[DecisionQuestion] = []
        v2_grid_qs: list[DecisionQuestion] = []
        mode_keys_seen: list[str] = []
        pitch_keys_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                v1_grid_qs.extend(questions)
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x.x.", 2: ".x.x", 3: "....", 4: "...x"},
                )
            if all(k.startswith("v2_b") for k in keys):
                v2_grid_qs.extend(questions)
                return self._answer_v2_rhythm(
                    questions,
                    v2_masks={1: "x...", 2: "....", 3: "x...", 4: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                mode_keys_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch_keys_seen.append(questions[0].key)
                pitches = {
                    "v2_t0_pitch": "C3",
                    "v2_t8_pitch": "G2",
                    "v1_t0_pitch": "E4",
                    "v1_t2_pitch": "F4",
                    "v1_t5_pitch": "G4",
                    "v1_t7_pitch": "A4",
                    "v1_t15_pitch": "C5",
                }
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "v1_articulation" in keys or "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        captured_events: list[ScheduledEvent] = []
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(captured_events), 16)
        self.assertTrue(all(ev.step_beats == 0.25 for ev in captured_events))

        self.assertEqual(
            [q.key for q in v1_grid_qs],
            ["v1_b1_mask", "v1_b2_mask", "v1_b3_mask", "v1_b4_mask", "sustain_pedal", "soft_pedal"],
        )
        self.assertEqual(
            [q.key for q in v2_grid_qs],
            ["v2_b1_mask", "v2_b2_mask", "v2_b3_mask", "v2_b4_mask"],
        )
        for q in v1_grid_qs[:4] + v2_grid_qs:
            self.assertEqual(set(q.criteria.keys()), set(_BEAT_16TH_MASKS))

        self.assertEqual(
            set(mode_keys_seen),
            {
                "v1_t0_mode",
                "v1_t2_mode",
                "v1_t5_mode",
                "v1_t7_mode",
                "v1_t15_mode",
                "v2_t0_mode",
                "v2_t8_mode",
            },
        )
        self.assertEqual(
            set(pitch_keys_seen),
            {
                "v1_t0_pitch",
                "v1_t2_pitch",
                "v1_t5_pitch",
                "v1_t7_pitch",
                "v1_t15_pitch",
                "v2_t0_pitch",
                "v2_t8_pitch",
            },
        )

        v1_strike_ticks = [i for i, ev in enumerate(captured_events) if any(n.voice == "V1" for n in ev.newly_struck)]
        v2_strike_ticks = [i for i, ev in enumerate(captured_events) if any(n.voice == "V2" for n in ev.newly_struck)]
        self.assertEqual(v1_strike_ticks, [0, 2, 5, 7, 15])
        self.assertEqual(v2_strike_ticks, [0, 8])

    def test_dotted_quarter_dotted_half_and_whole_cross_barline_polyphony(self) -> None:
        m2_v1_call_a_state: dict = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                if measure == 1:
                    return self._answer_v1_rhythm_and_pedals(
                        questions,
                        v1_masks={1: "x...", 2: "..x.", 3: "....", 4: "...."},
                        sustain="up",
                    )
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "....", 2: "x...", 3: "....", 4: "...."},
                    sustain="up",
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions,
                    v2_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                if measure == 2 and "v1_t4_mode" in keys:
                    m2_v1_call_a_state.update(state)
                if measure == 1 and "v2_t0_mode" in keys:
                    return {"v2_t0_mode": _choice("v2_t0_mode", "chord")}
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if keys == {"v2_t0_chord_root"}:
                return {"v2_t0_chord_root": _choice("v2_t0_chord_root", "C2")}
            if keys == {"v2_t0_pitch"}:
                return {"v2_t0_pitch": _choice("v2_t0_pitch", "C3")}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E4")}
            if keys == {"v1_t6_pitch"}:
                return {"v1_t6_pitch": _choice("v1_t6_pitch", "G4")}
            if keys == {"v1_t4_pitch"}:
                return {"v1_t4_pitch": _choice("v1_t4_pitch", "A4")}
            if "v1_articulation" in keys or "v2_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "v2_t0_duration": "whole" if measure == 1 else "half",
                        "v1_t0_duration": "dotted_quarter",
                        "v1_t6_duration": "dotted_half",
                        "v1_t4_duration": "quarter",
                    },
                    qualities="fifth",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        captured_events: list[ScheduledEvent] = []
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(captured_events), 32)

        e4_ticks = [
            i
            for i, ev in enumerate(captured_events[:16])
            if any(n.note_name == "E4" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(e4_ticks, [0, 1, 2, 3, 4, 5])

        g4_ticks = [
            i
            for i, ev in enumerate(captured_events)
            if any(n.note_name == "G4" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(g4_ticks, list(range(6, 18)))

        # Entering M2, V1 holds G4 (1 active note) across barline
        self.assertEqual(m2_v1_call_a_state["v1_active_count"], 1)
        self.assertEqual(m2_v1_call_a_state["v2_active_count"], 0)

        abc = engine.get_abc_score()
        self.assertIn("E6 G10- | G2", abc)
        self.assertIn("[C,,G,,]16", abc)

    def test_silent_held_measure_fast_path_skips_v2_notes_and_superposition(self) -> None:
        m2_call_keys: list[list[str]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])
            if measure >= 2:
                m2_call_keys.append([q.key for q in questions])

            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="....")
            if all(k.startswith("v2_b") for k in keys):
                if measure == 1:
                    return self._answer_v2_rhythm(
                        questions, v2_masks={1: "x...", 2: "....", 3: "....", 4: "...."}
                    )
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v2_t0_mode"}:
                return {"v2_t0_mode": _choice("v2_t0_mode", "single_note")}
            if keys == {"v2_t0_pitch"}:
                return {"v2_t0_pitch": _choice("v2_t0_pitch", "C3")}
            if "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        # M2 made ONLY 3 HTTP calls: Step 1 V1 Rhythm & Pedals -> Step 3 V2 Rhythm -> Ending Check
        self.assertEqual(len(m2_call_keys), 3)
        self.assertIn("sustain_pedal", m2_call_keys[0])
        self.assertEqual(m2_call_keys[1], ["v2_b1_mask", "v2_b2_mask", "v2_b3_mask", "v2_b4_mask"])
        self.assertEqual(m2_call_keys[2], ["is_song_done"])

    def test_first_sound_guard_on_pickup_measure_v1_and_v2_winners(self) -> None:
        # Case A: V1 wins First-Sound Guard -> immediately plans V1 Notes!
        v1_modes_seen: list[str] = []

        def resolver_v1_wins(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"pickup_measure": "pickup_anacrusis"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return {
                    "v1_b4_mask": DecisionAnswer(
                        key="v1_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.55, "x.x.": 0.35, "x...": 0.10},
                        confidence=0.55,
                    ),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if keys == {"v2_b4_mask"}:
                return {
                    "v2_b4_mask": DecisionAnswer(
                        key="v2_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.75, "x...": 0.15},
                        confidence=0.75,
                    )
                }
            if any(k.endswith("_mode") for k in keys):
                v1_modes_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "G4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="eighth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine1 = PianoDecisionEngine(
            client=FakeDecisionClient(resolver_v1_wins),
            config=self._fast_config(),
        )
        captured_v1: list[ScheduledEvent] = []
        orig_enq1 = engine1._enqueue_event

        def spy1(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_v1.append(ev)
            orig_enq1(ev)

        engine1._enqueue_event = spy1  # type: ignore[method-assign]
        engine1._sleep_until = lambda _end: None  # type: ignore[method-assign]

        snap1 = engine1.run_sync()
        self.assertEqual(snap1.status, "done")
        self.assertEqual(len(captured_v1), 4)
        self.assertEqual([ev.subdivision_label for ev in captured_v1], ["4", "4e", "4&", "4a"])
        self.assertEqual(v1_modes_seen, ["v1_t0_mode", "v1_t2_mode"])
        self.assertTrue(captured_v1[0].newly_struck)
        self.assertTrue(captured_v1[2].newly_struck)

        # Case B: V2 wins First-Sound Guard -> proceeds to V2 Notes!
        v2_modes_seen: list[str] = []

        def resolver_v2_wins(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"pickup_measure": "pickup_anacrusis"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return {
                    "v1_b4_mask": DecisionAnswer(
                        key="v1_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.80, "x...": 0.10},
                        confidence=0.80,
                    ),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if keys == {"v2_b4_mask"}:
                return {
                    "v2_b4_mask": DecisionAnswer(
                        key="v2_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.50, "x...": 0.40},
                        confidence=0.50,
                    )
                }
            if any(k.endswith("_mode") for k in keys):
                v2_modes_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C3")}
            if "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine2 = PianoDecisionEngine(
            client=FakeDecisionClient(resolver_v2_wins),
            config=self._fast_config(),
        )
        engine2._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap2 = engine2.run_sync()
        self.assertEqual(snap2.status, "done")
        self.assertEqual(v2_modes_seen, ["v2_t0_mode"])

    def test_max_steps_trims_measure_beats_without_wasted_calls(self) -> None:
        grid_keys_seen: list[str] = []
        mode_keys_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                grid_keys_seen.extend(q.key for q in questions)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if all(k.startswith("v2_b") for k in keys):
                grid_keys_seen.extend(q.key for q in questions)
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if any(k.endswith("_mode") for k in keys):
                mode_keys_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=12)
        self.assertEqual(final_snap.status, "done")
        self.assertNotIn("v1_b4_mask", grid_keys_seen)
        self.assertNotIn("v2_b4_mask", grid_keys_seen)
        self.assertEqual(mode_keys_seen, ["v1_t0_mode", "v1_t4_mode", "v1_t8_mode"])

    def test_sequential_measure_onset_walk_and_call_c_batching(self) -> None:
        observed_decisions_by_key: dict[str, list[dict]] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            decs = [dict(d) for d in state.get("current_measure_decisions", [])]

            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."},
                    sustain="down",
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions,
                    v2_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                return {
                    q.key: _choice(q.key, "chord" if q.key == "v2_t0_mode" else "single_note")
                    for q in questions
                }
            if len(questions) == 1 and (
                questions[0].key.endswith("_pitch") or questions[0].key.endswith("_chord_root")
            ):
                k = questions[0].key
                observed_decisions_by_key[k] = decs
                val = {
                    "v2_t0_chord_root": "C3",
                    "v1_t0_pitch": "E4",
                    "v1_t4_pitch": "G4",
                    "v1_t8_pitch": "C5",
                }[k]
                return {k: _choice(k, val)}
            if "v1_articulation" in keys:
                observed_decisions_by_key["v1_call_c"] = decs
                return self._answer_call_c(questions, durations="quarter")
            if "v2_articulation" in keys:
                observed_decisions_by_key["v2_call_c"] = decs
                return self._answer_call_c(questions, durations="whole", qualities="major")
            if "superposition_choice" in keys:
                observed_decisions_by_key["superposition"] = decs
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        t4_answers = {d["decision"]: d.get("answer") for d in observed_decisions_by_key["v1_t4_pitch"]}
        self.assertEqual(t4_answers.get("v1_t0_pitch"), "E4")
        t8_answers = {d["decision"]: d.get("answer") for d in observed_decisions_by_key["v1_t8_pitch"]}
        self.assertEqual(t8_answers.get("v1_t0_pitch"), "E4")
        self.assertEqual(t8_answers.get("v1_t4_pitch"), "G4")

        v1_c_decs = {d["decision"] for d in observed_decisions_by_key["v1_call_c"]}
        self.assertTrue({"v1_t0_pitch", "v1_t4_pitch", "v1_t8_pitch"}.issubset(v1_c_decs))
        sp_decs = {d["decision"] for d in observed_decisions_by_key["superposition"]}
        self.assertIn("v2_t0_chord_quality", sp_decs)
        self.assertIn("v1_t8_duration", sp_decs)

    def test_chord_mode_third_inversion_19_qualities_and_no_forced_span_roll(self) -> None:
        # V1: C4 add9 (0, 4, 7, 14 -> span 14 > 12!) with chord_style="chord_block" -> MUST remain chord_block (no auto-roll)!
        # V2: C2 major7 third_inversion (0,4,7,11 -> E3, G3, B3, C4)!
        qual_criteria_seen: set[str] = set()
        inv_criteria_seen: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}

            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions, v2_masks={1: "x...", 2: "...."}
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "chord") for q in questions}
            if keys == {"v1_t0_chord_root"}:
                return {"v1_t0_chord_root": _choice("v1_t0_chord_root", "C4")}
            if keys == {"v2_t0_chord_root"}:
                return {"v2_t0_chord_root": _choice("v2_t0_chord_root", "C2")}
            if "v1_articulation" in keys:
                q_qual = next(q for q in questions if q.key == "v1_t0_chord_quality")
                q_inv = next(q for q in questions if q.key == "v1_t0_chord_inversion")
                qual_criteria_seen.update(q_qual.criteria.keys())
                inv_criteria_seen.update(q_inv.criteria.keys())
                return self._answer_call_c(
                    questions,
                    durations="half",
                    qualities="add9",
                    inversions="root_position",
                    styles="chord_block",
                )
            if "v2_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations="half",
                    qualities="major7",
                    inversions="third_inversion",
                    styles="chord_roll",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=snapshots.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(qual_criteria_seen), 19)
        self.assertEqual(
            inv_criteria_seen,
            {"root_position", "first_inversion", "second_inversion", "third_inversion"},
        )

        playing = [
            s
            for s in snapshots
            if s.status == "playing" and s.current_stage == "Playing" and s.measure == 1
        ]
        self.assertTrue(playing)
        # V1 add9 block chord (14-semitone span) was NOT forced to chord_roll
        self.assertEqual(playing[0].v1_style, "chord_block")
        self.assertEqual(playing[0].v2_style, "chord_roll")
        self.assertEqual(
            {n.note_name for n in playing[0].active_notes if n.voice == "V1"},
            {"C4", "E4", "G4", "D5"},
        )
        # V2 C2 major7 third_inversion (chord_roll) staggers B2 -> C3 -> E3 -> G3 across roll_frames!
        # By the final roll frame of tick 0 (playing[3]), all 4 notes are sounding simultaneously.
        self.assertEqual(len(playing[3].active_notes), 8)
        v2_names = {n.note_name for n in playing[3].active_notes if n.voice == "V2"}
        self.assertEqual(v2_names, {"B2", "C3", "E3", "G3"})

    def test_free_voicing_mode_up_to_4_notes_and_voice_polyphony_cap_eviction(self) -> None:
        # Beat 1 (t=0): V1 plays free_voicing with 4 custom notes (C4, F4, B4, E5) held for whole (4.0b).
        # Beat 2 (t=4): V1 plays a 3-note major chord (D4, F#4, A4) for quarter (1.0b).
        # At t=4..7, active non-pedal notes in V1 MUST NOT exceed MAX_NOTES_PER_VOICE (4)!
        # (3 new chord notes + 1 surviving held note from beat 1 = 4 max!).
        free_voicing_decisions: list[dict] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "x..."},
                    sustain="up",
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode", "v1_t4_mode"}:
                return {
                    "v1_t0_mode": _choice("v1_t0_mode", "free_voicing"),
                    "v1_t4_mode": _choice("v1_t4_mode", "chord"),
                }
            if keys == {"v1_t0_note_count"}:
                return {"v1_t0_note_count": _choice("v1_t0_note_count", "4")}
            if keys == {"v1_t0_n1_pitch"}:
                return {"v1_t0_n1_pitch": _choice("v1_t0_n1_pitch", "C4")}
            if keys == {"v1_t0_n2_pitch"}:
                return {"v1_t0_n2_pitch": _choice("v1_t0_n2_pitch", "F4")}
            if keys == {"v1_t0_n3_pitch"}:
                return {"v1_t0_n3_pitch": _choice("v1_t0_n3_pitch", "B4")}
            if keys == {"v1_t0_n4_pitch"}:
                return {"v1_t0_n4_pitch": _choice("v1_t0_n4_pitch", "E5")}
            if keys == {"v1_t4_chord_root"}:
                free_voicing_decisions.extend(state.get("current_measure_decisions", []))
                return {"v1_t4_chord_root": _choice("v1_t4_chord_root", "D4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "v1_t0_n1_duration": "whole",
                        "v1_t0_n2_duration": "half",
                        "v1_t0_n3_duration": "quarter",
                        "v1_t0_n4_duration": "dotted_quarter",
                        "v1_t4_duration": "quarter",
                    },
                    qualities="major",
                    actions="chord_block",
                    styles="chord_block",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        captured_events: list[ScheduledEvent] = []
        orig_enq = engine._enqueue_event

        def spy_enq(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enq(ev)

        engine._enqueue_event = spy_enq  # type: ignore[method-assign]
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(captured_events), 8)
        self.assertEqual(len(captured_events[0].newly_struck), 4)
        self.assertEqual(len(captured_events[4].newly_struck), 3)

        # At EVERY 16th-note tick, non-pedal active notes per voice NEVER exceed MAX_NOTES_PER_VOICE (4)!
        for ev in captured_events:
            v1_held = [n for n in ev.active_notes_on_strike if n.voice == "V1" and not n.sustained_by_pedal]
            v2_held = [n for n in ev.active_notes_on_strike if n.voice == "V2" and not n.sustained_by_pedal]
            self.assertLessEqual(len(v1_held), MAX_NOTES_PER_VOICE)
            self.assertLessEqual(len(v2_held), MAX_NOTES_PER_VOICE)
            self.assertLessEqual(ev.v1_active_on_strike, MAX_NOTES_PER_VOICE)
            self.assertLessEqual(ev.v2_active_on_strike, MAX_NOTES_PER_VOICE)

        # Check sequential free_voicing decisions recorded
        fv_keys = {d["decision"] for d in free_voicing_decisions}
        self.assertTrue(
            {"v1_t0_note_count", "v1_t0_n1_pitch", "v1_t0_n2_pitch", "v1_t0_n3_pitch", "v1_t0_n4_pitch"}.issubset(fv_keys)
        )

    def test_rolled_chord_eviction_obeys_voice_cap_in_every_roll_frame(self) -> None:
        # Beat 1 (t=0): V1 plays C4 major7 (4 notes) held for half (2.0b -> still held at t=4).
        # Beat 2 (t=4): V1 plays D4 major7 (4 notes) as chord_roll!
        # Every roll_frame at t=4 MUST evict the older held notes first so no frame ever exceeds 4 notes in V1.
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x..."}, sustain="up"
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode", "v1_t4_mode"}:
                return {q.key: _choice(q.key, "chord") for q in questions}
            if keys == {"v1_t0_chord_root"}:
                return {"v1_t0_chord_root": _choice("v1_t0_chord_root", "C4")}
            if keys == {"v1_t4_chord_root"}:
                return {"v1_t4_chord_root": _choice("v1_t4_chord_root", "D4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={"v1_t0_duration": "half", "v1_t4_duration": "quarter"},
                    qualities="major7",
                    styles={"v1_t0_chord_style": "chord_block", "v1_t4_chord_style": "chord_roll"},
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        captured_events: list[ScheduledEvent] = []
        orig_enq = engine._enqueue_event

        def spy_enq(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enq(ev)

        engine._enqueue_event = spy_enq  # type: ignore[method-assign]
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(captured_events), 8)
        ev_t4 = captured_events[4]
        self.assertEqual(len(ev_t4.roll_frames), 4)
        for frame_idx, (_delay, frame_notes) in enumerate(ev_t4.roll_frames):
            v1_frame = [n for n in frame_notes if n.voice == "V1" and not n.sustained_by_pedal]
            self.assertEqual(len(v1_frame), frame_idx + 1)
            self.assertLessEqual(len(v1_frame), MAX_NOTES_PER_VOICE)

        for ev in captured_events:
            for _delay, frame_notes in ev.roll_frames:
                for voice in ("V1", "V2"):
                    cnt = len([n for n in frame_notes if n.voice == voice and not n.sustained_by_pedal])
                    self.assertLessEqual(cnt, MAX_NOTES_PER_VOICE)

    def test_clef_pitch_selection_treble_v2_and_bass_v1(self) -> None:
        pitch_criteria_seen: dict[str, dict] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "F major",
                    "time_signature": "3/4",
                    "v1_clef": "Bass",
                    "v2_clef": "Treble",
                },
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "....", 3: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions, v2_masks={1: "x...", 2: "....", 3: "...."}
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if keys == {"v1_t0_pitch"}:
                pitch_criteria_seen["v1"] = dict(questions[0].criteria)
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "G2")}
            if keys == {"v2_t0_pitch"}:
                pitch_criteria_seen["v2"] = dict(questions[0].criteria)
                return {"v2_t0_pitch": _choice("v2_t0_pitch", "G5")}
            if "v1_articulation" in keys or "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=1)

        self.assertEqual(final_snap.status, "done")
        self.assertIn("C2", pitch_criteria_seen["v1"])
        self.assertNotIn("C6", pitch_criteria_seen["v1"])
        self.assertIn("G5", pitch_criteria_seen["v2"])
        self.assertNotIn("C2", pitch_criteria_seen["v2"])

    def test_measure_superposition_candidates_collapse_discard_retry_and_tension_cap(self) -> None:
        sp_calls = {"n": 0}
        m1_grid_states: list[dict] = []
        m2_grid_states: list[dict] = []
        sp_cands_seen: list[dict] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                if measure == 1:
                    m1_grid_states.append(dict(state))
                else:
                    m2_grid_states.append(dict(state))
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                if measure == 1:
                    return {
                        "v1_t0_pitch": DecisionAnswer(
                            key="v1_t0_pitch",
                            qtype="choice",
                            choice="C4",
                            probabilities={"C4": 0.55, "E4": 0.35, "G4": 0.10},
                            confidence=0.55,
                        )
                    }
                return {
                    "v1_t0_pitch": _choice(
                        "v1_t0_pitch",
                        "G4" if state.get("rejected_attempts") else "F#4",
                    )
                }
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="half")
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                sp_cands_seen.append(dict(state["superposition_candidates"]))
                n = sp_calls["n"]
                if n == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.8, 2: 0.7, 3: 0.6},
                        verdicts={1: "no", 2: "no", 3: "no"},
                        is_song_done=0.1,
                    )
                if n == 2:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.9, 2: 0.8, 3: 0.7},
                        verdicts={1: "yes", 2: "yes", 3: "yes"},
                        too_repetitive={1: 0.80, 2: 0.75, 3: 0.70},
                        is_song_done=0.1,
                    )
                if n == 3:
                    return self._superposition_answers(
                        winner=2,
                        scores={1: 0.40, 2: 0.93, 3: 0.50},
                        verdicts={1: "no", 2: "yes_with_resolution", 3: "no"},
                        is_song_done=0.1,
                    )
                if n == 4:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.90, 2: 0.85, 3: 0.80},
                        verdicts={
                            1: "yes_with_resolution",
                            2: "yes_with_resolution",
                            3: "yes_with_resolution",
                        },
                        is_song_done=0.1,
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.95, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                    is_song_done=0.95,
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.1)}
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = self._fast_config()
        cfg.max_tension_beats = 1
        cfg.superposition_max_retries = 2
        cfg.speculative_prefetch = False
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_decision=decisions.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(m1_grid_states), 3)
        self.assertIn("sound_good=no", m1_grid_states[1]["rejected_attempts"][0]["reason"])
        self.assertIn("too_repetitive=yes", m1_grid_states[2]["rejected_attempts"][1]["reason"])

        self.assertEqual(len(m2_grid_states), 2)
        self.assertEqual(m2_grid_states[0]["unresolved_tension_beats"], 1)
        self.assertIn("V:1: E8", m2_grid_states[0]["tension_origin"])
        self.assertIn("tension_cap_reached", m2_grid_states[1]["rejected_attempts"][0]["reason"])

        self.assertEqual(final_snap.unresolved_tension_beats, 0)
        self.assertEqual(final_snap.sound_good_verdict, "yes")
        self.assertIn("V:1: E8 | V:2: z8", sp_cands_seen[0]["candidate_2"]["abc"])
        self.assertTrue(
            any(d.stage == "Super-Positioning" and d.choice == "discarded_retry" for d in decisions)
        )

    def test_superposition_single_candidate_and_max_retries_fallback(self) -> None:
        sp_questions_seen: list[list[DecisionQuestion]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="half")
            if "candidate_1_sound_good" in keys:
                sp_questions_seen.append(list(questions))
                return self._superposition_answers(
                    winner=1,
                    k=1,
                    scores={1: 0.25},
                    verdicts={1: "no"},
                    is_song_done=0.1,
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.superposition_candidates = 1
        cfg.superposition_max_retries = 1
        cfg.speculative_prefetch = False
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_decision=decisions.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(sp_questions_seen), 2)
        self.assertEqual(
            {q.key: q.instructions for q in sp_questions_seen[0]},
            {
                "candidate_1_sound_good": "Given what has been played so far, would this sound good?",
                "candidate_1_makes_sense": "Given what has been played so far, does this make sense for this composition?",
                "candidate_1_too_repetitive": "Given what has been played so far, is this too repetitive?",
                "is_song_done": "Given what has been played so far in this composition, is this musical composition done?",
            },
        )
        self.assertTrue(
            any(
                d.stage == "Super-Positioning" and d.choice == "fallback_after_retries"
                for d in decisions
            )
        )

    def test_speculative_measure_prefetch_reuses_m_plus_1_v1_call1_when_candidate_1_wins(self) -> None:
        grid_calls: list[int] = []
        grid_threads: list[str] = []
        sp_entered = threading.Event()
        spec_started = threading.Event()
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                with lock:
                    grid_calls.append(measure)
                    grid_threads.append(threading.current_thread().name)
                if measure == 2:
                    spec_started.set()
                    self.assertTrue(
                        sp_entered.wait(timeout=1.0),
                        "Speculative M2 V1 Call 1 did not run concurrently with M1 Super-Positioning",
                    )
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "C4" if measure == 1 else "D4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="half")
            if "superposition_choice" in keys:
                if measure == 1:
                    sp_entered.set()
                    self.assertTrue(
                        spec_started.wait(timeout=1.0),
                        "Speculative prefetch was not submitted before M1 Super-Positioning",
                    )
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = True
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(grid_calls, [1, 2])
        self.assertIn("piano-decider", grid_threads[1])

    def test_speculative_measure_prefetch_discards_when_candidate_2_wins_or_attempt_rejects(self) -> None:
        spec_cancel_events: list[threading.Event] = []
        m2_abc_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, cancel_event):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                if measure == 2:
                    if threading.current_thread().name.startswith("piano-decider"):
                        if cancel_event is not None:
                            spec_cancel_events.append(cancel_event)
                    else:
                        m2_abc_seen.append(str(state["composition_played_so_far"]))
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                return {
                    "v1_t0_pitch": DecisionAnswer(
                        key="v1_t0_pitch",
                        qtype="choice",
                        choice="C4",
                        probabilities={"C4": 0.55, "E4": 0.35, "G4": 0.10},
                        confidence=0.55,
                    )
                }
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="half")
            if "superposition_choice" in keys:
                if measure == 1 and not state.get("rejected_attempts"):
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.3, 2: 0.2, 3: 0.1},
                        verdicts={1: "no", 2: "no", 3: "no"},
                        is_song_done=0.1,
                    )
                if measure == 1:
                    return self._superposition_answers(
                        winner=2,
                        scores={1: 0.4, 2: 0.94, 3: 0.3},
                        verdicts={1: "no", 2: "yes", 3: "no"},
                        is_song_done=0.1,
                    )
                return self._superposition_answers(winner=1, is_song_done=0.95)
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = True
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertGreaterEqual(len(spec_cancel_events), 1)
        self.assertTrue(all(ev.is_set() for ev in spec_cancel_events))
        self.assertEqual(len(m2_abc_seen), 1)
        self.assertIn("E8", m2_abc_seen[0])
        self.assertNotIn("C8", m2_abc_seen[0])

    def test_is_song_done_pure_noul_past_16_measures_without_measure_cap(self) -> None:
        measures_seen: list[int] = []
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "2/4", "musical_style": "minimalist_pulse"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                with lock:
                    if not threading.current_thread().name.startswith("piano-decider"):
                        measures_seen.append(measure)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="x...")
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch = "E4" if questions[0].key.startswith("v1_") else "C3"
                return {questions[0].key: _choice(questions[0].key, pitch)}
            if "v1_articulation" in keys or "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.55 if measure >= 18 else 0.10
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        self.assertEqual(engine._snapshot().bpm, 0)

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(final_snap.bpm, 124)
        self.assertIn(17, measures_seen)
        self.assertIn(18, measures_seen)
        self.assertEqual(max(measures_seen), 18)

    def test_producer_consumer_prebuffer_and_gapless_queued_playback(self) -> None:
        strike_times: list[float] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"tempo_bpm": "124", "time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                if measure == 1:
                    time.sleep(0.04)
                else:
                    time.sleep(0.28)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []

        def on_state(snap: PianoStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.current_stage == "Playing":
                strike_times.append(time.monotonic())

        cfg = AppConfig(
            audio_enabled=False,
            prebuffer_events=4,
            queue_maxsize=12,
            speculative_prefetch=False,
        )
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=on_state,
        )
        final_snap = engine.run_sync(max_steps=10)

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(strike_times), 10)
        buffering_snaps = [s for s in snapshots if s.status == "buffering"]
        self.assertTrue(buffering_snaps)
        self.assertTrue(any(s.prebuffer_target == 4 for s in buffering_snaps))
        self.assertLess(strike_times[2] - strike_times[0], 0.35)

    def test_live_scroll_notes_playhead_tick_abc_score_and_stop_reset(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"tempo_bpm": "124", "time_signature": "2/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x..."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions, v2_masks={1: "x...", 2: "...."}
                )
            if any(k.endswith("_mode") for k in keys):
                return {
                    q.key: _choice(q.key, "chord" if q.key == "v2_t0_mode" else "single_note")
                    for q in questions
                }
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E4")}
            if keys == {"v1_t4_pitch"}:
                return {"v1_t4_pitch": _choice("v1_t4_pitch", "G4")}
            if keys == {"v2_t0_chord_root"}:
                return {"v2_t0_chord_root": _choice("v2_t0_chord_root", "C3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "v2_articulation" in keys:
                return self._answer_call_c(
                    questions, durations="half", qualities="fifth", styles="chord_roll"
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []

        def on_state(snap: PianoStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.playhead_tick >= 4:
                playing_started.set()

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=on_state,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertTrue(playing_started.is_set())
        playing_snaps = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        # Tick 0 emits 2 Playing frames because V2 rolled its 2-note chord, then ticks 1..7 emit 1 each
        self.assertEqual([s.playhead_tick for s in playing_snaps], [0, 0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(len(s.scroll_notes) == 4 for s in playing_snaps))
        self.assertTrue(all('V:1 clef=treble name="V1"' in s.abc_score for s in playing_snaps))
        self.assertEqual(
            [(sn.start_tick, sn.duration_ticks, sn.voice, sn.note_name, sn.rolled) for sn in final_snap.scroll_notes],
            [
                (0, 4, "V1", "E4", False),
                (0, 8, "V2", "C3", True),
                (0, 8, "V2", "G3", True),
                (4, 4, "V1", "G4", False),
            ],
        )

        # Calling stop() clears live scroll_notes, playhead_tick, and abc_score
        engine.stop()
        idle_snap = engine._snapshot()
        self.assertEqual(idle_snap.status, "idle")
        self.assertEqual(idle_snap.playhead_tick, 0)
        self.assertEqual(idle_snap.scroll_notes, [])
        self.assertEqual(idle_snap.abc_score, "")

    def test_stop_mid_play_cancels_spec_future_threads_and_drains_queue(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions, {"tempo_bpm": "72"})
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "....", 3: "....", 4: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "C4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.0)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []

        def on_state(snap: PianoStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.active_notes:
                playing_started.set()

        synth = PianoAudioSynth(enabled=False)
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            audio=synth,
            config=AppConfig(audio_enabled=False, prebuffer_events=2, queue_maxsize=8),
            on_state=on_state,
        )

        engine.stop()
        self.assertFalse(engine.is_running())

        engine.start()
        self.assertTrue(playing_started.wait(timeout=2.0), "Engine never entered playing state")
        t0 = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - t0
        engine.stop()

        self.assertLess(elapsed, 0.5)
        self.assertFalse(engine.is_running())
        self.assertIsNone(engine._spec_measure_future)
        self.assertEqual(engine._event_queue.qsize(), 0)
        self.assertEqual(snapshots[-1].status, "idle")
        self.assertEqual(snapshots[-1].active_notes, [])
        self.assertEqual(snapshots[-1].scroll_notes, [])
        self.assertEqual(snapshots[-1].playhead_tick, 0)

    def test_client_error_transitions_to_error_state(self) -> None:
        class FailingClient:
            def decide(self, state, questions, cancel_event=None):
                raise DecisionModelError("network unreachable")

        engine = PianoDecisionEngine(client=FailingClient(), config=self._fast_config())
        snap = engine.run_sync()
        self.assertEqual(snap.status, "error")
        self.assertIn("network unreachable", snap.error_message or "")
        self.assertFalse(engine.is_running())

    def test_non_directive_questions_zero_coaching_and_no_max_measures(self) -> None:
        all_instructions: list[str] = []
        all_keys: set[str] = set()
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            with lock:
                for q in questions:
                    all_instructions.append(q.instructions)
                    all_keys.add(q.key)
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "....", 3: "....", 4: "...."}
                )
            if all(k.startswith("v2_b") for k in keys):
                return self._answer_v2_rhythm(
                    questions, v2_masks={1: "x...", 2: "....", 3: "....", 4: "...."}
                )
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "free_voicing")}
            if keys == {"v2_t0_mode"}:
                return {"v2_t0_mode": _choice("v2_t0_mode", "chord")}
            if keys == {"v1_t0_note_count"}:
                return {"v1_t0_note_count": _choice("v1_t0_note_count", "2")}
            if keys == {"v1_t0_n1_pitch"}:
                return {"v1_t0_n1_pitch": _choice("v1_t0_n1_pitch", "E4")}
            if keys == {"v1_t0_n2_pitch"}:
                return {"v1_t0_n2_pitch": _choice("v1_t0_n2_pitch", "G4")}
            if keys == {"v2_t0_chord_root"}:
                return {"v2_t0_chord_root": _choice("v2_t0_chord_root", "C3")}
            if "v1_articulation" in keys or "v2_articulation" in keys:
                return self._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertNotIn("max_measures", all_keys)
        self.assertNotIn("default_bpm", all_keys)

        forbidden_coaching = (
            "Prefer rich",
            "Contrast sustained",
            "Create genuine",
            "lowest bass root",
            "Create melodic/harmonic progression",
            "minimum 4 measures recommended",
            "ANCHOR finger",
            "MOVING finger",
        )
        for text in all_instructions:
            for forbidden in forbidden_coaching:
                self.assertNotIn(forbidden, text)

    def test_capped_composition_context_and_abc_score_truncation(self) -> None:
        cfg_beats = AppConfig(
            audio_enabled=False,
            composition_context_max_beats=6,
            composition_context_max_chars=12000,
        )
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg_beats,
        )
        for idx in range(10):
            m = (idx // 4) + 1
            b = (idx % 4) + 1
            engine._append_composition_history_tick(
                measure=m,
                beat_num=b,
                sub_label=str(b),
                newly_struck=[
                    ActiveNote(36, "C2", "V2", 1.0, 1.0, 80, "legato"),
                    ActiveNote(64, "E4", "V1", 0.5, 0.5, 80, "legato"),
                ],
                v1_style="single_note",
                v2_style="single_note",
            )
        ctx = engine._get_capped_composition_context()
        self.assertEqual(ctx["total_beats_recorded"], 10)
        self.assertEqual(ctx["included_beats_count"], 6)
        self.assertTrue(ctx["truncated"])

        cfg_abc = AppConfig(
            audio_enabled=False,
            composition_context_max_beats=4,
            composition_context_max_chars=512,
        )
        engine_abc = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg_abc,
        )
        engine_abc._planned_key_signature = "G major"
        engine_abc._planned_time_signature = "4/4"
        engine_abc._planned_bpm = 108
        for idx in range(24):
            engine_abc._planned_abc_ticks.append(
                {
                    "measure": (idx // 16) + 1,
                    "beat": float(((idx % 16) // 4) + 1 + (idx % 4) * 0.25),
                    "subdivision_index": idx % 4,
                    "v2_notes": (
                        [{"note_name": "G2", "midi": 43, "duration_beats": 1.0, "articulation": "legato"}]
                        if idx % 4 == 0
                        else []
                    ),
                    "v1_notes": [
                        {"note_name": "F#4", "midi": 66, "duration_beats": 0.25, "articulation": "legato"}
                    ],
                    "v2_held": idx % 4 != 0,
                    "v1_held": False,
                }
            )
        ctx_abc = engine_abc._get_capped_composition_context()
        self.assertEqual(ctx_abc["total_ticks"], 24)
        self.assertTrue(ctx_abc["truncated"])
        self.assertLessEqual(len(ctx_abc["abc"]), 512)
        full_abc = engine_abc.get_abc_score()
        self.assertIn("K:G", full_abc)
        self.assertNotIn("% ... omitted", full_abc)

    def test_weighted_probability_sampling_temperature_zero_vs_positive_and_top_p(self) -> None:
        def make_answers() -> dict[str, DecisionAnswer]:
            return {
                "pitch": DecisionAnswer(
                    key="pitch",
                    qtype="choice",
                    choice="C4",
                    probabilities={"C4": 0.55, "E4": 0.38, "G4": 0.07},
                    confidence=0.55,
                )
            }

        valid_pitches = {"C4": "Note C4", "E4": "Note E4", "G4": "Note G4"}
        cfg_det = self._fast_config()
        cfg_det.sampling_temperature = 0.0
        cfg_det.sampling_top_p = 0.90
        engine_det = PianoDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_det)
        self.assertEqual(
            {engine_det._select_choice(make_answers(), "pitch", valid_pitches) for _ in range(40)},
            {"C4"},
        )

        cfg_sample = self._fast_config()
        cfg_sample.sampling_temperature = 1.0
        cfg_sample.sampling_top_p = 0.90
        engine_sample = PianoDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_sample)
        engine_sample._rng.seed(42)
        sampled_picks = [
            engine_sample._select_choice(make_answers(), "pitch", valid_pitches)
            for _ in range(100)
        ]
        self.assertIn("C4", sampled_picks)
        self.assertIn("E4", sampled_picks)
        self.assertNotIn("G4", sampled_picks)

    def test_build_chord_pitches_all_19_qualities_4_inversions_and_clamping(self) -> None:
        self.assertEqual(build_chord_pitches(48, "fifth", "root_position"), [48, 55])
        self.assertEqual(build_chord_pitches(48, "octave", "root_position"), [48, 60])
        self.assertEqual(build_chord_pitches(60, "major_third", "first_inversion"), [64, 72])
        self.assertEqual(build_chord_pitches(60, "minor_third", "second_inversion"), [60, 63])
        self.assertEqual(build_chord_pitches(60, "major", "root_position"), [60, 64, 67])
        self.assertEqual(build_chord_pitches(60, "major", "first_inversion"), [64, 67, 72])
        self.assertEqual(build_chord_pitches(60, "major", "second_inversion"), [67, 72, 76])
        self.assertEqual(build_chord_pitches(60, "major7", "root_position"), [60, 64, 67, 71])
        self.assertEqual(build_chord_pitches(60, "minor7", "first_inversion"), [63, 67, 70, 72])
        self.assertEqual(build_chord_pitches(55, "dominant7", "second_inversion"), [62, 65, 67, 71])
        self.assertEqual(build_chord_pitches(60, "major7", "third_inversion"), [71, 72, 76, 79])
        self.assertEqual(build_chord_pitches(60, "diminished7", "third_inversion"), [69, 72, 75, 78])
        self.assertEqual(build_chord_pitches(60, "half_diminished7", "root_position"), [60, 63, 66, 70])
        self.assertEqual(build_chord_pitches(60, "minor_major7", "root_position"), [60, 63, 67, 71])
        self.assertEqual(build_chord_pitches(60, "major6", "root_position"), [60, 64, 67, 69])
        self.assertEqual(build_chord_pitches(60, "minor6", "root_position"), [60, 63, 67, 69])
        self.assertEqual(build_chord_pitches(60, "add9", "root_position"), [60, 64, 67, 74])
        self.assertEqual(build_chord_pitches(60, "major7", "root_position", max_notes=3), [60, 64, 67])
        self.assertEqual(build_chord_pitches(105, "major", "first_inversion"), [108])
        self.assertEqual(build_chord_pitches(10, "fifth", "root_position"), [21, 28])


if __name__ == "__main__":
    unittest.main()
