"""Unit tests for piano_demo.models, piano_demo.audio, and piano_demo.decision_tree."""

from __future__ import annotations

from array import array
import json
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
    _BEAT_16TH_MASK_CRITERIA,
    _BEAT_16TH_MASKS,
    _DURATION_BEATS,
    _DURATION_CRITERIA,
    PianoDecisionEngine,
    build_chord_pitches,
)
from piano_demo.models import (
    MIDI_MAX,
    MIDI_MIN,
    ActiveNote,
    DecisionTraceEntry,
    PedalState,
    PianoStateSnapshot,
    ScheduledEvent,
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

    def test_snapshot_defaults_and_scheduled_event(self) -> None:
        snap = PianoStateSnapshot()
        self.assertEqual(snap.bpm, 0)
        self.assertEqual(snap.lh_clef, "Bass")
        self.assertEqual(snap.rh_clef, "Treble")
        self.assertEqual(snap.opening_dynamic, "mp")
        self.assertFalse(snap.pickup_measure)
        self.assertEqual(snap.queued_events, 0)
        self.assertEqual(snap.prebuffer_target, 3)
        self.assertEqual(snap.lh_technique, "idle")
        self.assertEqual(snap.rh_technique, "idle")
        self.assertEqual(snap.subdivision_index, 0)
        self.assertEqual(snap.subdivision_label, "1")
        self.assertEqual(snap.superposition_score, 0.0)
        self.assertEqual(snap.composition_beats_count, 0)
        self.assertEqual(snap.unresolved_tension_beats, 0)
        self.assertEqual(snap.superposition_retries, 0)
        self.assertEqual(snap.sound_good_verdict, "")

        note = ActiveNote(60, "C4", "RH", 1, 1.0, 1.0, 80, "legato")
        self.assertEqual(note.onset_offset_sec, 0.0)

        ev = ScheduledEvent(event_index=1, is_ending=True)
        self.assertEqual(ev.event_index, 1)
        self.assertTrue(ev.is_ending)
        self.assertEqual(ev.lh_technique, "idle")
        self.assertEqual(ev.rh_technique, "idle")
        self.assertEqual(ev.roll_frames, [])
        self.assertEqual(ev.subdivision_index, 0)
        self.assertEqual(ev.subdivision_label, "1")
        self.assertEqual(ev.superposition_score, 0.0)
        self.assertEqual(ev.composition_beats_count, 0)
        self.assertEqual(ev.unresolved_tension_beats, 0)
        self.assertEqual(ev.superposition_retries, 0)
        self.assertEqual(ev.sound_good_verdict, "")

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
            ActiveNote(60, "C4", "RH", 1, 1.0, 1.0, 100, "legato"),
            ActiveNote(64, "E4", "RH", 3, 1.0, 1.0, 100, "legato"),
            ActiveNote(67, "G4", "RH", 5, 1.0, 1.0, 100, "legato"),
        ]
        loud_pcm = synthesize_chord_pcm(chord, 0.25, sample_rate=22050, soft=False)
        soft_pcm = synthesize_chord_pcm(chord, 0.25, sample_rate=22050, soft=True)

        self.assertEqual(len(loud_pcm), int(round(0.25 * 22050)) * 2)
        self.assertEqual(len(soft_pcm), len(loud_pcm))
        loud_rms = self._rms(loud_pcm)
        soft_rms = self._rms(soft_pcm)
        self.assertGreater(loud_rms, 500.0)
        self.assertGreater(loud_rms, soft_rms * 1.25)

    def test_clipping_prevention_on_ten_note_ff_chord(self) -> None:
        ten_notes = [
            ActiveNote(36 + i * 3, midi_to_note_name(36 + i * 3), "RH", 1, 1.0, 1.0, 127, "accent")
            for i in range(10)
        ]
        pcm = synthesize_chord_pcm(ten_notes, 0.15, sample_rate=22050)
        arr = array("h")
        arr.frombytes(pcm)
        self.assertTrue(all(-32767 <= s <= 32767 for s in arr))
        self.assertGreater(max(abs(s) for s in arr), 1000)

    def test_piano_audio_synth_headless_safe(self) -> None:
        synth = PianoAudioSynth(enabled=True, sample_rate=22050)
        note = ActiveNote(60, "C4", "RH", 1, 0.5, 0.5, 90, "legato")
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
            "rh_clef": "Treble",
            "lh_clef": "Bass",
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
    def _answer_measure_grid(
        questions: list[DecisionQuestion],
        lh_masks: dict[int, str] | str = "....",
        rh_masks: dict[int, str] | str = "x...",
        sustain: str = "up",
        soft: str = "up",
    ) -> dict[str, DecisionAnswer]:
        ans: dict[str, DecisionAnswer] = {}
        for q in questions:
            if q.key.startswith("lh_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = lh_masks.get(b, "....") if isinstance(lh_masks, dict) else lh_masks
                ans[q.key] = _choice(q.key, val)
            elif q.key.startswith("rh_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = rh_masks.get(b, "....") if isinstance(rh_masks, dict) else rh_masks
                ans[q.key] = _choice(q.key, val)
            elif q.key == "sustain_pedal":
                ans[q.key] = _choice(q.key, sustain)
            elif q.key == "soft_pedal":
                ans[q.key] = _choice(q.key, soft)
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

    def test_complete_8_durations_and_16_beat_masks_definitions(self) -> None:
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
        self.assertEqual(_BEAT_16TH_MASK_CRITERIA["...."], "Rest or hold")
        self.assertEqual(_BEAT_16TH_MASK_CRITERIA["x..."], "Strike on 1")
        self.assertEqual(_BEAT_16TH_MASK_CRITERIA["x.x."], "Strikes on 1 and &")
        self.assertEqual(_BEAT_16TH_MASK_CRITERIA["xxxx"], "Strikes on 1, e, &, a")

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
                    "rh_clef": "Treble",
                    "lh_clef": "Treble",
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
                            str(state["rh_clef"]),
                            str(state["lh_clef"]),
                            str(state["pickup_measure"]),
                            str(state["opening_dynamic"]),
                        ],
                    )
                )
                return setup_ans

            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(questions, lh_masks="....", rh_masks="x...")
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "D4")}
            if "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {[x.key for x in questions]}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            [k for k, _, _ in setup_calls],
            [
                ["key_signature"],
                ["musical_style"],
                ["time_signature", "tempo_bpm"],
                ["rh_clef", "lh_clef", "pickup_measure", "opening_dynamic"],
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

    def test_measure_grid_16_masks_skips_dot_slots_with_zero_http_calls(self) -> None:
        # 16-tick 4/4 measure:
        # LH masks: b1="x...", b2="....", b3="x...", b4="...." -> only onsets t=0, t=8 (2 onsets)
        # RH masks: b1="x.x.", b2=".x.x", b3="....", b4="...x" -> only onsets t=0, 2, 5, 7, 15 (5 onsets)
        # Total RTTs for entire 16-tick 4/4 measure with parallel_hands=True:
        # Call 1 (1) + max(LH: 1+2+1=4, RH: 1+5+1=7) + Call 3 SP (1) = 9 RTTs vs 64+ per-tick RTTs,
        # and ZERO HTTP calls for all `.` slots!
        grid_questions_seen: list[DecisionQuestion] = []
        mode_keys_seen: list[str] = []
        pitch_keys_seen: list[str] = []
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                grid_questions_seen.extend(questions)
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "x...", 4: "...."},
                    rh_masks={1: "x.x.", 2: ".x.x", 3: "....", 4: "...x"},
                )
            if any(k.endswith("_mode") for k in keys):
                with lock:
                    mode_keys_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                with lock:
                    pitch_keys_seen.append(questions[0].key)
                pitches = {
                    "lh_t0_pitch": "C3",
                    "lh_t8_pitch": "G2",
                    "rh_t0_pitch": "E4",
                    "rh_t2_pitch": "F4",
                    "rh_t5_pitch": "G4",
                    "rh_t7_pitch": "A4",
                    "rh_t15_pitch": "C5",
                }
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "lh_articulation" in keys or "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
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

        # Call 1 asked all 4 beats x 2 hands + 2 pedals = 10 questions, each with all 16 masks
        self.assertEqual(
            [q.key for q in grid_questions_seen],
            [
                "lh_b1_mask",
                "rh_b1_mask",
                "lh_b2_mask",
                "rh_b2_mask",
                "lh_b3_mask",
                "rh_b3_mask",
                "lh_b4_mask",
                "rh_b4_mask",
                "sustain_pedal",
                "soft_pedal",
            ],
        )
        for q in grid_questions_seen[:8]:
            self.assertEqual(set(q.criteria.keys()), set(_BEAT_16TH_MASKS))

        # Only active x onset slots were asked in Hand Call A & B (zero `.` slots, and no rest_or_hold!)
        self.assertEqual(
            set(mode_keys_seen),
            {
                "lh_t0_mode",
                "lh_t8_mode",
                "rh_t0_mode",
                "rh_t2_mode",
                "rh_t5_mode",
                "rh_t7_mode",
                "rh_t15_mode",
            },
        )
        self.assertEqual(
            set(pitch_keys_seen),
            {
                "lh_t0_pitch",
                "lh_t8_pitch",
                "rh_t0_pitch",
                "rh_t2_pitch",
                "rh_t5_pitch",
                "rh_t7_pitch",
                "rh_t15_pitch",
            },
        )

        # Verify exact onset tick placement across all 16 ticks
        lh_strike_ticks = [i for i, ev in enumerate(captured_events) if any(n.hand == "LH" for n in ev.newly_struck)]
        rh_strike_ticks = [i for i, ev in enumerate(captured_events) if any(n.hand == "RH" for n in ev.newly_struck)]
        self.assertEqual(lh_strike_ticks, [0, 8])
        self.assertEqual(rh_strike_ticks, [0, 2, 5, 7, 15])

    def test_dotted_quarter_dotted_half_and_whole_cross_barline_polyphony(self) -> None:
        # Measure 1 (4/4, 16 ticks):
        # - t=0 (1): LH chord C2 major whole (4.0b -> holds full M1), RH t=0 E4 dotted_quarter (1.5b -> holds ticks 0..5!)
        # - t=6 (2&): RH G4 dotted_half (3.0b = 12 ticks -> ticks 6..15 in M1 + ticks 0..1 in M2!)
        # Measure 2 (4/4, 16 ticks):
        # - t=0 (1): LH C3 half (2.0b), RH silent on beat 1 while G4 still holds across barline (0.5b left)!
        # - t=4 (2): RH A4 quarter (1.0b)
        m2_call_a_state: dict = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "sustain_pedal" in keys:
                if measure == 1:
                    return self._answer_measure_grid(
                        questions,
                        lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                        rh_masks={1: "x...", 2: "..x.", 3: "....", 4: "...."},
                        sustain="up",
                    )
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                    rh_masks={1: "....", 2: "x...", 3: "....", 4: "...."},
                    sustain="up",
                )
            if any(k.endswith("_mode") for k in keys):
                if measure == 2 and "rh_t4_mode" in keys:
                    m2_call_a_state.update(state)
                if measure == 1 and "lh_t0_mode" in keys:
                    return {"lh_t0_mode": _choice("lh_t0_mode", "chord")}
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if keys == {"lh_t0_chord_root"}:
                return {"lh_t0_chord_root": _choice("lh_t0_chord_root", "C2")}
            if keys == {"lh_t0_pitch"}:
                return {"lh_t0_pitch": _choice("lh_t0_pitch", "C3")}
            if keys == {"rh_t0_pitch"}:
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "E4")}
            if keys == {"rh_t6_pitch"}:
                return {"rh_t6_pitch": _choice("rh_t6_pitch", "G4")}
            if keys == {"rh_t4_pitch"}:
                return {"rh_t4_pitch": _choice("rh_t4_pitch", "A4")}
            if "lh_articulation" in keys or "rh_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "lh_t0_duration": "whole" if measure == 1 else "half",
                        "rh_t0_duration": "dotted_quarter",
                        "rh_t6_duration": "dotted_half",
                        "rh_t4_duration": "quarter",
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

        # E4 (dotted_quarter = 1.5b) holds across M1 ticks 0..5, releases before tick 6!
        e4_ticks = [
            i
            for i, ev in enumerate(captured_events[:16])
            if any(n.note_name == "E4" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(e4_ticks, [0, 1, 2, 3, 4, 5])

        # G4 (dotted_half = 3.0b = 12 sixteenths) struck at M1 tick 6 -> holds through M1 ticks 6..15 AND M2 ticks 0..1!
        g4_ticks = [
            i
            for i, ev in enumerate(captured_events)
            if any(n.note_name == "G4" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(g4_ticks, list(range(6, 18)))

        # Entering M2, RH held G4 occupies its finger for 0.5b!
        self.assertEqual(m2_call_a_state["rh_free_fingers"], 4)
        self.assertEqual(m2_call_a_state["lh_free_fingers"], 5)

        # Cross-barline tie appears in full ABC score!
        abc = engine.get_abc_score()
        self.assertIn("E6 G10- | G2", abc)
        self.assertIn("[C,,G,,]16", abc)

    def test_silent_held_measure_fast_path_skips_step2_and_superposition(self) -> None:
        # Measure 1: LH plays C3 whole (4.0b). Measure 2: both hands "...." -> Silent/Held Fast Path!
        # Must skip Step 2 and Super-Positioning in M2, simulate 16 ticks, and ask is_song_done once at end of M2.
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
                if measure == 1:
                    return self._answer_measure_grid(
                        questions,
                        lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                        rh_masks="....",
                    )
                return self._answer_measure_grid(questions, lh_masks="....", rh_masks="....")
            if keys == {"lh_t0_mode"}:
                return {"lh_t0_mode": _choice("lh_t0_mode", "one_finger")}
            if keys == {"lh_t0_pitch"}:
                return {"lh_t0_pitch": _choice("lh_t0_pitch", "C3")}
            if "lh_articulation" in keys:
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
        # Measure 2 made ONLY 2 HTTP calls total: Call 1 (Grid & Pedals) + 1 Ending Check (is_song_done)!
        self.assertEqual(len(m2_call_keys), 2)
        self.assertIn("sustain_pedal", m2_call_keys[0])
        self.assertEqual(m2_call_keys[1], ["is_song_done"])

    def test_first_sound_guard_on_measure_1_and_pickup_measure(self) -> None:
        # Measure 0 pickup: all masks return "...." with highest non-rest prob on RH "x.x." (0.35) vs LH "x..." (0.15)
        # First-Sound Guard must pick RH "x.x." so pickup measure starts with sound!
        rh_modes_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"pickup_measure": "pickup_anacrusis"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return {
                    "lh_b4_mask": DecisionAnswer(
                        key="lh_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.70, "x...": 0.15},
                        confidence=0.70,
                    ),
                    "rh_b4_mask": DecisionAnswer(
                        key="rh_b4_mask",
                        qtype="choice",
                        choice="....",
                        probabilities={"....": 0.55, "x.x.": 0.35, "x...": 0.10},
                        confidence=0.55,
                    ),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if any(k.endswith("_mode") for k in keys):
                rh_modes_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "G4")}
            if "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="eighth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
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
        self.assertEqual(len(captured_events), 4)
        self.assertEqual([ev.subdivision_label for ev in captured_events], ["4", "4e", "4&", "4a"])
        self.assertEqual(rh_modes_seen, ["rh_t0_mode", "rh_t2_mode"])
        self.assertTrue(captured_events[0].newly_struck)
        self.assertTrue(captured_events[2].newly_struck)

    def test_max_steps_trims_measure_beats_without_wasted_calls(self) -> None:
        # max_steps=12 in 4/4 -> Call 1 must ONLY ask beats 1, 2, 3 (no beat 4!) and skip beat 4 onsets!
        grid_keys_seen: list[str] = []
        mode_keys_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                grid_keys_seen.extend(q.key for q in questions)
                return self._answer_measure_grid(questions, lh_masks="....", rh_masks="x...")
            if any(k.endswith("_mode") for k in keys):
                mode_keys_seen.extend(sorted(keys))
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C4")}
            if "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=12)
        self.assertEqual(final_snap.status, "done")
        self.assertNotIn("lh_b4_mask", grid_keys_seen)
        self.assertNotIn("rh_b4_mask", grid_keys_seen)
        self.assertEqual(mode_keys_seen, ["rh_t0_mode", "rh_t4_mode", "rh_t8_mode"])

    def test_sequential_measure_onset_walk_and_call_c_batching(self) -> None:
        observed_decisions_by_key: dict[str, list[dict]] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            decs = [dict(d) for d in state.get("current_measure_decisions", [])]

            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                    rh_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."},
                    sustain="down",
                )
            if any(k.endswith("_mode") for k in keys):
                return {
                    q.key: _choice(q.key, "chord" if q.key == "lh_t0_mode" else "one_finger")
                    for q in questions
                }
            if len(questions) == 1 and (
                questions[0].key.endswith("_pitch") or questions[0].key.endswith("_chord_root")
            ):
                k = questions[0].key
                observed_decisions_by_key[k] = decs
                val = {"lh_t0_chord_root": "C3", "rh_t0_pitch": "E4", "rh_t4_pitch": "G4", "rh_t8_pitch": "C5"}[k]
                return {k: _choice(k, val)}
            if "lh_articulation" in keys:
                observed_decisions_by_key["lh_call_c"] = decs
                return self._answer_call_c(questions, durations="whole", qualities="major")
            if "rh_articulation" in keys:
                observed_decisions_by_key["rh_call_c"] = decs
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                observed_decisions_by_key["superposition"] = decs
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.parallel_hands = False
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Sequential walk: RH onset t=4 sees t=0's E4; RH onset t=8 sees BOTH t=0 (E4) and t=4 (G4)!
        t4_answers = {d["decision"]: d.get("answer") for d in observed_decisions_by_key["rh_t4_pitch"]}
        self.assertEqual(t4_answers.get("rh_t0_pitch"), "E4")
        t8_answers = {d["decision"]: d.get("answer") for d in observed_decisions_by_key["rh_t8_pitch"]}
        self.assertEqual(t8_answers.get("rh_t0_pitch"), "E4")
        self.assertEqual(t8_answers.get("rh_t4_pitch"), "G4")

        # Hand Call C sees all chosen pitches/roots for that hand!
        rh_c_decs = {d["decision"] for d in observed_decisions_by_key["rh_call_c"]}
        self.assertTrue({"rh_t0_pitch", "rh_t4_pitch", "rh_t8_pitch"}.issubset(rh_c_decs))
        sp_decs = {d["decision"] for d in observed_decisions_by_key["superposition"]}
        self.assertIn("lh_t0_chord_quality", sp_decs)
        self.assertIn("rh_t8_duration", sp_decs)

    def test_one_finger_ergonomic_finger_assignment_without_finger_roundtrip(self) -> None:
        # Verify NO *_finger question is ever asked for one_finger mode,
        # and ascending melodic pitches C4 -> E4 -> G4 -> C5 assign distinct ergonomic free fingers!
        all_keys_asked: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            all_keys_asked.extend(q.key for q in questions)
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions,
                    lh_masks="....",
                    rh_masks={1: "x...", 2: "x...", 3: "x...", 4: "x..."},
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                p = {"rh_t0_pitch": "C4", "rh_t4_pitch": "E4", "rh_t8_pitch": "G4", "rh_t12_pitch": "C5"}[
                    questions[0].key
                ]
                return {questions[0].key: _choice(questions[0].key, p)}
            if "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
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
        self.assertFalse(any(k.endswith("_finger") for k in all_keys_asked))
        # Because each note is whole (held across beats 1..4), all 4 fingers must be distinct!
        assigned_fingers = [
            captured_events[t].newly_struck[0].finger for t in (0, 4, 8, 12)
        ]
        self.assertEqual(len(set(assigned_fingers)), 4)

    def test_chord_mode_builds_inverted_and_7th_chords_and_filters_by_free_fingers(self) -> None:
        # Measure 1 (2/4, 8 ticks):
        # - RH t=0: G4 major7 first_inversion (4 fingers) half (2.0b) vs dotted_half triad (3.0b)
        #   Let's test M1: RH t=0 G4 major dotted_half (3.0b = 12 sixteenths -> holds across M1 AND first 4 ticks of M2!)
        #   M1 LH t=0: C2 dominant7 second_inversion quarter (1.0b)
        # Measure 2 (2/4, 8 ticks):
        # - RH t=0: 3 fingers still held across barline -> only 2 free fingers -> quality criteria MUST only allow 2-note dyads!
        # - LH t=0: C2 octave whole (2.0b), t=4: G2 octave (1.0b) -> C2+C3+G2+G3 span 19 semitones > 12 -> auto-rolled!
        m2_rh_qual_keys: set[str] = set()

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
                    return self._answer_measure_grid(
                        questions,
                        lh_masks={1: "x...", 2: "...."},
                        rh_masks={1: "x...", 2: "...."},
                    )
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "x..."},
                    rh_masks={1: "x...", 2: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "chord") for q in questions}
            if keys == {"lh_t0_chord_root"}:
                return {"lh_t0_chord_root": _choice("lh_t0_chord_root", "C2")}
            if keys == {"lh_t4_chord_root"}:
                return {"lh_t4_chord_root": _choice("lh_t4_chord_root", "G2")}
            if keys == {"rh_t0_chord_root"}:
                return {"rh_t0_chord_root": _choice("rh_t0_chord_root", "G4" if measure == 1 else "D4")}
            if "lh_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "lh_t0_duration": "whole" if measure == 2 else "quarter",
                        "lh_t4_duration": "quarter",
                    },
                    qualities="dominant7" if measure == 1 else "octave",
                    inversions="second_inversion" if measure == 1 else "root_position",
                    styles="chord_block",
                )
            if "rh_articulation" in keys:
                if measure == 2:
                    q_qual = next(q for q in questions if q.key == "rh_t0_chord_quality")
                    m2_rh_qual_keys.update(q_qual.criteria.keys())
                    return self._answer_call_c(
                        questions,
                        durations="quarter",
                        qualities="fifth",
                        inversions="root_position",
                        styles="chord_block",
                    )
                return self._answer_call_c(
                    questions,
                    durations="dotted_half",
                    qualities="major",
                    inversions="first_inversion",
                    styles="chord_roll",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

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
        self.assertEqual(
            m2_rh_qual_keys,
            {"fifth", "octave", "major_third", "minor_third"},
        )

        # M1 RH G4 major first_inversion = B4, D5, G5 (chord_roll)
        # M1 LH C2 dominant7 second_inversion = G2, Bb2, C3, E3 (chord_block)
        m1_playing = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.measure == 1
            and len([n for n in s.active_notes if n.hand == "RH"]) == 3
        ]
        self.assertTrue(m1_playing)
        self.assertEqual(
            {(n.finger, n.note_name) for n in m1_playing[0].active_notes if n.hand == "RH"},
            {(1, "B4"), (3, "D5"), (5, "G5")},
        )
        self.assertEqual(
            {(n.finger, n.note_name) for n in m1_playing[0].active_notes if n.hand == "LH"},
            {(5, "G2"), (3, "A#2"), (2, "C3"), (1, "E3")},
        )
        self.assertEqual(m1_playing[0].rh_technique, "chord_roll")

        # M2 beat 2 (t=4): LH holds C2+C3 + strikes G2+G3 -> span 19 semitones > 12 -> auto-rolled!
        m2_lh_roll = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.measure == 2
            and s.subdivision_label == "2"
            and s.lh_technique == "chord_roll"
        ]
        self.assertTrue(m2_lh_roll)

    def test_individual_fingers_mode_play_votes_linearity_fallback_and_anatomical_alignment(self) -> None:
        # LH: all f*_play < 0.5 summing to 1.60 -> linearity fallback picks top 2 fingers (f5, f3)
        # RH: explicit f2, f4 play >= 0.5 with inverted pitches (B4, Ab4) -> anatomically aligned to (G#4, B4)
        lh_pitch_keys: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"key_signature": "A minor"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                    rh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "individual_fingers") for q in questions}
            if any(k.startswith("lh_t0_f") and k.endswith("_play") for k in keys):
                probs = {
                    "lh_t0_f5_play": 0.39,
                    "lh_t0_f4_play": 0.24,
                    "lh_t0_f3_play": 0.37,
                    "lh_t0_f2_play": 0.28,
                    "lh_t0_f1_play": 0.32,
                }
                return {q.key: _noul(q.key, probs[q.key]) for q in questions}
            if any(k.startswith("rh_t0_f") and k.endswith("_play") for k in keys):
                return {
                    q.key: _noul(
                        q.key, 0.9 if q.key in ("rh_t0_f2_play", "rh_t0_f4_play") else 0.05
                    )
                    for q in questions
                }
            if len(questions) == 1 and questions[0].key.startswith("lh_t0_f"):
                k = questions[0].key
                lh_pitch_keys.append(k)
                return {k: _choice(k, "C3" if k == "lh_t0_f5_pitch" else "C2")}
            if len(questions) == 1 and questions[0].key.startswith("rh_t0_f"):
                k = questions[0].key
                return {k: _choice(k, "B4" if k == "rh_t0_f2_pitch" else "Ab4")}
            if "lh_articulation" in keys or "rh_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "lh_t0_f5_duration": "half",
                        "lh_t0_f3_duration": "quarter",
                        "rh_t0_f2_duration": "dotted_quarter",
                        "rh_t0_f4_duration": "eighth",
                    },
                    actions="chord_block",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        cfg = self._fast_config()
        cfg.parallel_hands = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=snapshots.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(lh_pitch_keys, ["lh_t0_f5_pitch", "lh_t0_f3_pitch"])

        playing = [
            s
            for s in snapshots
            if s.status == "playing" and s.current_stage == "Playing" and len(s.active_notes) == 4
        ]
        self.assertTrue(playing)
        by_hf = {(n.hand, n.finger): (n.note_name, n.duration_beats) for n in playing[0].active_notes}
        self.assertEqual(
            by_hf,
            {
                ("LH", 5): ("C2", 2.0),
                ("LH", 3): ("C3", 1.0),
                ("RH", 2): ("G#4", 1.5),
                ("RH", 4): ("B4", 0.5),
            },
        )

    def test_clef_pitch_selection_treble_lh_and_bass_rh(self) -> None:
        pitch_criteria_seen: dict[str, dict] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "F major",
                    "time_signature": "3/4",
                    "rh_clef": "Bass",
                    "lh_clef": "Treble",
                },
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "...."},
                    rh_masks={1: "x...", 2: "....", 3: "...."},
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if keys == {"lh_t0_pitch"}:
                pitch_criteria_seen["lh"] = dict(questions[0].criteria)
                return {"lh_t0_pitch": _choice("lh_t0_pitch", "G5")}
            if keys == {"rh_t0_pitch"}:
                pitch_criteria_seen["rh"] = dict(questions[0].criteria)
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "G2")}
            if "lh_articulation" in keys or "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=1)

        self.assertEqual(final_snap.status, "done")
        self.assertIn("G5", pitch_criteria_seen["lh"])
        self.assertNotIn("C2", pitch_criteria_seen["lh"])
        self.assertIn("C2", pitch_criteria_seen["rh"])
        self.assertNotIn("C6", pitch_criteria_seen["rh"])

    def test_parallel_hands_measure_planning_is_faster_than_sequential(self) -> None:
        def make_resolver(delay_sec: float):
            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
                setup_ans = self._answer_setup_if_applicable(questions)
                if setup_ans is not None:
                    return setup_ans
                keys = {q.key for q in questions}
                if "sustain_pedal" in keys:
                    return self._answer_measure_grid(
                        questions,
                        lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                        rh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                    )
                if keys == {"lh_t0_mode"} or keys == {"rh_t0_mode"}:
                    time.sleep(delay_sec)
                    return {questions[0].key: _choice(questions[0].key, "chord")}
                if keys == {"lh_t0_chord_root"} or keys == {"rh_t0_chord_root"}:
                    time.sleep(delay_sec)
                    note = "C3" if keys == {"lh_t0_chord_root"} else "C4"
                    return {questions[0].key: _choice(questions[0].key, note)}
                if "lh_articulation" in keys or "rh_articulation" in keys:
                    time.sleep(delay_sec)
                    return self._answer_call_c(questions, durations="whole")
                if "superposition_choice" in keys:
                    return self._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            return resolver

        delay = 0.08
        cfg_seq = self._fast_config()
        cfg_seq.parallel_hands = False
        cfg_seq.speculative_prefetch = False
        eng_seq = PianoDecisionEngine(
            client=FakeDecisionClient(make_resolver(delay)), config=cfg_seq
        )
        eng_seq._sleep_until = lambda _end: None  # type: ignore[method-assign]
        t0 = time.monotonic()
        snap_seq = eng_seq.run_sync(max_steps=4)
        seq_elapsed = time.monotonic() - t0
        self.assertEqual(snap_seq.status, "done")

        cfg_par = self._fast_config()
        cfg_par.parallel_hands = True
        cfg_par.speculative_prefetch = False
        eng_par = PianoDecisionEngine(
            client=FakeDecisionClient(make_resolver(delay)), config=cfg_par
        )
        eng_par._sleep_until = lambda _end: None  # type: ignore[method-assign]
        t1 = time.monotonic()
        snap_par = eng_par.run_sync(max_steps=4)
        par_elapsed = time.monotonic() - t1
        self.assertEqual(snap_par.status, "done")

        # Sequential runs 6 * 0.08s = 0.48s in Step 2; parallel runs 3 * 0.08s = 0.24s!
        self.assertGreaterEqual(seq_elapsed, 0.44)
        self.assertLess(par_elapsed, seq_elapsed * 0.72)

    def test_measure_superposition_candidates_collapse_discard_retry_and_tension_cap(self) -> None:
        # max_tension_beats=1, speculative_prefetch=False:
        # M1 attempt 1: sound_good=no -> discarded_retry!
        # M1 attempt 2: too_repetitive=0.80 -> discarded_retry!
        # M1 attempt 3: Candidate 2 (E4) beats Candidate 1 (C4), verdict=yes_with_resolution -> tension=1!
        # M2 attempt 1: verdict=yes_with_resolution -> tension_cap_reached -> discarded_retry!
        # M2 attempt 2: verdict=yes -> resolves tension back to 0, is_song_done=0.95!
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
                return self._answer_measure_grid(
                    questions,
                    lh_masks="....",
                    rh_masks={1: "x...", 2: "...."},
                )
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                if measure == 1:
                    return {
                        "rh_t0_pitch": DecisionAnswer(
                            key="rh_t0_pitch",
                            qtype="choice",
                            choice="C4",
                            probabilities={"C4": 0.55, "E4": 0.35, "G4": 0.10},
                            confidence=0.55,
                        )
                    }
                return {
                    "rh_t0_pitch": _choice(
                        "rh_t0_pitch",
                        "G4" if state.get("rejected_attempts") else "F#4",
                    )
                }
            if "rh_articulation" in keys:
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

        # Candidate 2 (E4) won in M1 and Candidate 1 (C4) did not leak into committed ABC!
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
                return self._answer_measure_grid(
                    questions, lh_masks="....", rh_masks={1: "x...", 2: "...."}
                )
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "E4")}
            if "rh_articulation" in keys:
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

    def test_speculative_measure_prefetch_reuses_m_plus_1_call1_when_candidate_1_wins(self) -> None:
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
                        "Speculative M2 Call 1 did not run concurrently with M1 Super-Positioning",
                    )
                return self._answer_measure_grid(
                    questions, lh_masks="....", rh_masks={1: "x...", 2: "...."}
                )
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "C4" if measure == 1 else "D4")}
            if "rh_articulation" in keys:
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
        # M1 Call 1 ran once, and M2 Call 1 ran ONCE (prefetched concurrently on piano-decider thread!)
        self.assertEqual(grid_calls, [1, 2])
        self.assertIn("piano-decider", grid_threads[1])

    def test_speculative_measure_prefetch_discards_when_candidate_2_wins_or_attempt_rejects(self) -> None:
        # M1 attempt 1 rejects (sound_good=no) -> spec prefetch #1 MUST be cancelled!
        # M1 attempt 2 Candidate 2 wins (E4 over C4) -> spec prefetch #2 MUST be cancelled!
        # M2 MUST issue a fresh Call 1 seeing E8 (NOT Candidate 1's C8)!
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
                return self._answer_measure_grid(
                    questions, lh_masks="....", rh_masks={1: "x...", 2: "...."}
                )
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                return {
                    "rh_t0_pitch": DecisionAnswer(
                        key="rh_t0_pitch",
                        qtype="choice",
                        choice="C4",
                        probabilities={"C4": 0.55, "E4": 0.35, "G4": 0.10},
                        confidence=0.55,
                    )
                }
            if "rh_articulation" in keys:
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
                return self._answer_measure_grid(
                    questions, lh_masks="x...", rh_masks="x..."
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch = "C3" if questions[0].key.startswith("lh_") else "E4"
                return {questions[0].key: _choice(questions[0].key, pitch)}
            if "lh_articulation" in keys or "rh_articulation" in keys:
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
                return self._answer_measure_grid(
                    questions, lh_masks="....", rh_masks="x..."
                )
            if any(k.endswith("_mode") for k in keys):
                return {q.key: _choice(q.key, "one_finger") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C4")}
            if "rh_articulation" in keys:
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
        # First 4 ticks of Measure 1 play gaplessly from prebuffer without waiting on Measure 2!
        self.assertLess(strike_times[2] - strike_times[0], 0.35)

    def test_stop_mid_play_cancels_spec_future_threads_and_drains_queue(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions, {"tempo_bpm": "72"})
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions, lh_masks="....", rh_masks={1: "x...", 2: "....", 3: "....", 4: "...."}
                )
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "one_finger")}
            if keys == {"rh_t0_pitch"}:
                return {"rh_t0_pitch": _choice("rh_t0_pitch", "C4")}
            if "rh_articulation" in keys:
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

    def test_client_error_transitions_to_error_state(self) -> None:
        class FailingClient:
            def decide(self, state, questions, cancel_event=None):
                raise DecisionModelError("network unreachable")

        engine = PianoDecisionEngine(client=FailingClient(), config=self._fast_config())
        snap = engine.run_sync()
        self.assertEqual(snap.status, "error")
        self.assertIn("network unreachable", snap.error_message or "")
        self.assertFalse(engine.is_running())

    def test_non_directive_questions_zero_coaching(self) -> None:
        all_instructions: list[str] = []
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            with lock:
                for q in questions:
                    all_instructions.append(q.instructions)
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "sustain_pedal" in keys:
                return self._answer_measure_grid(
                    questions,
                    lh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                    rh_masks={1: "x...", 2: "....", 3: "....", 4: "...."},
                )
            if keys == {"lh_t0_mode"}:
                return {"lh_t0_mode": _choice("lh_t0_mode", "chord")}
            if keys == {"rh_t0_mode"}:
                return {"rh_t0_mode": _choice("rh_t0_mode", "individual_fingers")}
            if keys == {"lh_t0_chord_root"}:
                return {"lh_t0_chord_root": _choice("lh_t0_chord_root", "C3")}
            if any(k.startswith("rh_t0_f") and k.endswith("_play") for k in keys):
                return {
                    q.key: _noul(q.key, 0.9 if q.key == "rh_t0_f1_play" else 0.05)
                    for q in questions
                }
            if keys == {"rh_t0_f1_pitch"}:
                return {"rh_t0_f1_pitch": _choice("rh_t0_f1_pitch", "E4")}
            if "lh_articulation" in keys or "rh_articulation" in keys:
                return self._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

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
            engine._append_composition_history_beat(
                measure=m,
                beat_num=b,
                slot_indices=[0, 1, 2, 3],
                planned_by_slot={
                    0: [
                        {"note_name": "C2", "finger": 5, "hand": "LH", "duration_beats": 1.0},
                        {"note_name": "E4", "finger": 2, "hand": "RH", "duration_beats": 0.5},
                    ]
                },
                lh_rhythm="quarter_on_1",
                rh_rhythm="two_eighths",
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
                    "lh_notes": (
                        [{"note_name": "G2", "midi": 43, "finger": 5, "duration_beats": 1.0, "articulation": "legato"}]
                        if idx % 4 == 0
                        else []
                    ),
                    "rh_notes": [
                        {"note_name": "F#4", "midi": 66, "finger": 2, "duration_beats": 0.25, "articulation": "legato"}
                    ],
                    "lh_held": idx % 4 != 0,
                    "rh_held": False,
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

        finger_ans = _noul("rh_t0_f3_play", 0.40)
        self.assertEqual(engine_det._select_finger_play(finger_ans), (False, 0.40))
        bernoulli_draws = [engine_sample._select_finger_play(finger_ans)[0] for _ in range(100)]
        self.assertIn(True, bernoulli_draws)
        self.assertIn(False, bernoulli_draws)

    def test_build_chord_pitches_dyads_triads_sevenths_inversions_and_clamping(self) -> None:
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
        self.assertEqual(build_chord_pitches(60, "major7", "root_position", max_notes=3), [60, 64, 67])
        self.assertEqual(build_chord_pitches(105, "major", "first_inversion"), [108])
        self.assertEqual(build_chord_pitches(10, "fifth", "root_position"), [21, 28])


if __name__ == "__main__":
    unittest.main()
