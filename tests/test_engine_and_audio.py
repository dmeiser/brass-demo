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
from piano_demo.decision_tree import PianoDecisionEngine, build_chord_pitches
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
        queue_maxsize: int = 12,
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
    def _answer_step3_batch(
        questions: list[DecisionQuestion],
        durations: dict[str, str] | str = "quarter",
        actions: dict[str, str] | str = "chord_block",
        articulations: dict[str, str] | str = "legato",
        dynamics: dict[str, str] | str = "mf",
        sustain: str = "up",
        soft: str = "up",
    ) -> dict[str, DecisionAnswer]:
        ans: dict[str, DecisionAnswer] = {}
        for q in questions:
            if q.key.endswith("_duration"):
                val = (
                    durations.get(q.key, "quarter")
                    if isinstance(durations, dict)
                    else durations
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key in ("lh_action", "rh_action"):
                val = (
                    actions.get(q.key, "chord_block")
                    if isinstance(actions, dict)
                    else actions
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_articulation"):
                val = (
                    articulations.get(q.key, "legato")
                    if isinstance(articulations, dict)
                    else articulations
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key.endswith("_dynamic"):
                val = (
                    dynamics.get(q.key, "mf")
                    if isinstance(dynamics, dict)
                    else dynamics
                )
                ans[q.key] = _choice(q.key, val)
            elif q.key == "sustain_pedal":
                ans[q.key] = _choice(q.key, sustain)
            elif q.key == "soft_pedal":
                ans[q.key] = _choice(q.key, soft)
        return ans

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
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f1")}
            if keys == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "D4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {[x.key for x in questions]}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        # 4 logical top-down layers:
        self.assertEqual(
            [k for k, _, _ in setup_calls],
            [
                ["key_signature"],
                ["musical_style"],
                ["time_signature", "tempo_bpm"],
                ["rh_clef", "lh_clef", "pickup_measure", "opening_dynamic"],
            ],
        )
        # Layer 1 (key_signature): empty prior setup_decisions_so_far
        self.assertEqual(setup_calls[0][1], {})
        # Layer 2 (musical_style): sees key_signature
        self.assertEqual(setup_calls[1][1], {"key_signature": "D minor"})
        # Layer 3 (time_signature, tempo_bpm): sees key_signature and musical_style
        self.assertEqual(
            setup_calls[2][1],
            {"key_signature": "D minor", "musical_style": "romantic_expressive"},
        )
        self.assertEqual(setup_calls[2][2][:2], ["D minor", "romantic_expressive"])
        # Layer 4 (clefs, pickup, dynamic): sees key_signature, musical_style, time_signature, tempo_bpm
        self.assertEqual(
            setup_calls[3][1],
            {
                "key_signature": "D minor",
                "musical_style": "romantic_expressive",
                "time_signature": "3/4",
                "tempo_bpm": 108,
            },
        )
        self.assertEqual(
            setup_calls[3][2][:4],
            ["D minor", "romantic_expressive", "3/4", "108"],
        )

    def test_sequential_finger_descent_passes_prior_finger_notes_and_durations_to_next_finger(
        self,
    ) -> None:
        observed_states: list[tuple[str, dict]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans

            keys = [q.key for q in questions]
            key_set = set(keys)
            tag = (
                "mode_selection"
                if key_set == {"lh_mode", "rh_mode"}
                else (
                    "step3_expression"
                    if "sustain_pedal" in key_set
                    else (
                        "superposition"
                        if "superposition_choice" in key_set
                        else (
                            "lh_fingers_play"
                            if "lh_f5_play" in key_set
                            else (
                                "rh_fingers_play"
                                if "rh_f1_play" in key_set
                                else keys[0]
                            )
                        )
                    )
                )
            )
            observed_states.append(
                (
                    tag,
                    {
                        "composition_played_so_far": state["composition_played_so_far"],
                        "current_tick_decisions": list(
                            state.get("current_tick_decisions", [])
                        ),
                        "proposed_tick_summary": state.get("proposed_tick_summary", ""),
                        "projected_composition_after_candidate_1": state.get(
                            "projected_composition_after_candidate_1", ""
                        ),
                    },
                )
            )

            if key_set == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            if "lh_f5_play" in key_set:
                return {
                    q.key: _noul(
                        q.key, 0.90 if q.key in ("lh_f5_play", "lh_f3_play") else 0.05
                    )
                    for q in questions
                }
            if "rh_f1_play" in key_set:
                return {
                    q.key: _noul(
                        q.key, 0.90 if q.key in ("rh_f1_play", "rh_f2_play") else 0.05
                    )
                    for q in questions
                }
            if key_set == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if key_set == {"lh_f3_pitch"}:
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "G2")}
            if key_set == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "E4")}
            if key_set == {"rh_f2_pitch"}:
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "G4")}
            if "sustain_pedal" in key_set:
                return self._answer_step3_batch(
                    questions,
                    durations={
                        "lh_f5_duration": "half",
                        "lh_f3_duration": "quarter",
                        "rh_f1_duration": "eighth",
                        "rh_f2_duration": "quarter",
                    },
                    actions={"lh_action": "chord_block", "rh_action": "chord_roll"},
                    articulations={"lh_articulation": "tenuto", "rh_articulation": "legato"},
                    dynamics={"lh_dynamic": "mf", "rh_dynamic": "f"},
                    sustain="down",
                    soft="up",
                )
            if "superposition_choice" in key_set:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {keys}")

        cfg = self._fast_config()
        cfg.parallel_hands = False
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        by_key = dict(observed_states)

        # 1. lh_f3_pitch sees lh_f5's exact pitch (C2 / ABC C,,) sequentially!
        lh_f3_pitch_decs = by_key["lh_f3_pitch"]["current_tick_decisions"]
        self.assertIn(
            {
                "decision": "lh_f5_pitch",
                "hand": "LH",
                "finger": 5,
                "answer": "C2",
                "abc": "C,,",
                "midi": 36,
            },
            lh_f3_pitch_decs,
        )

        # 2. rh_f2_pitch sees rh_f1's exact pitch (E4 / ABC E) sequentially!
        rh_f2_pitch_decs = by_key["rh_f2_pitch"]["current_tick_decisions"]
        self.assertIn(
            {
                "decision": "rh_f1_pitch",
                "hand": "RH",
                "finger": 1,
                "answer": "E4",
                "abc": "E",
                "midi": 64,
            },
            rh_f2_pitch_decs,
        )

        # 3. Batched Step 3 sees ALL chosen LH & RH pitches!
        step3_decs = [d["decision"] for d in by_key["step3_expression"]["current_tick_decisions"]]
        self.assertIn("lh_mode", step3_decs)
        self.assertIn("rh_mode", step3_decs)
        self.assertIn("lh_f5_pitch", step3_decs)
        self.assertIn("lh_f3_pitch", step3_decs)
        self.assertIn("rh_f1_pitch", step3_decs)
        self.assertIn("rh_f2_pitch", step3_decs)

        # 4. Super-Positioning + is_song_done sees complete current_tick_decisions + ABC snippets + projected score!
        sp_decs = [d["decision"] for d in by_key["superposition"]["current_tick_decisions"]]
        self.assertEqual(sp_decs[-1], "soft_pedal")
        self.assertIn("lh_f5_duration", sp_decs)
        self.assertIn("rh_f2_duration", sp_decs)
        sp_summary = by_key["superposition"]["proposed_tick_summary"]
        self.assertIn("V:1(RH):", sp_summary)
        self.assertIn("V:2(LH):", sp_summary)
        self.assertIn("Ped.", sp_summary)

        proj_abc = by_key["superposition"]["projected_composition_after_candidate_1"]
        self.assertIn("X:1", proj_abc)
        self.assertIn("L:1/16", proj_abc)
        self.assertIn("K:C", proj_abc)
        self.assertIn('V:1 clef=treble name="RH"', proj_abc)
        self.assertIn('V:2 clef=bass name="LH"', proj_abc)
        self.assertIn("[V:1]", proj_abc)
        self.assertIn("[V:2]", proj_abc)
        self.assertEqual(engine.get_abc_score(), proj_abc)

    def test_full_lifecycle_setup_pickup_16th_ticks_rest_and_done(self) -> None:
        # Setup: G major, 4/4, 124 BPM, RH Treble, LH Bass, pickup_anacrusis, opening_dynamic=mf
        # Tick 1 (M0 4, total_ticks=0): RH f1 plays C4 quarter (1.0b -> holds across 4, 4e, 4&, 4a)
        # Ticks 2..4 (M0 4e, 4&, 4a): rest_or_hold fast path
        # Tick 5 (M1 1, total_ticks=4): LH f5 C3 dotted_eighth (0.75b), RH f2 E4 eighth (0.5b), sustain+soft down
        # Tick 6 (M1 1e): rest_or_hold fast path
        # Tick 7 (M1 1&, total_ticks=6): RH f4 G4 eighth (0.5b) while LH C3 still held & RH E4 pedal-sustained!
        # Tick 8 (M1 1a): rest_or_hold fast path
        # Tick 9 (M1 2, total_ticks=8): RH f1 C4 sixteenth with sustain=up (damps pedal-sustained E4),
        # Ticks 10..12 (M1 2e, 2&, 2a): rest_or_hold fast path; M1 2a (sub_idx=3) asks is_song_done -> 0.95!
        setup_keys_seen: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            self.assertIn("composition_so_far", state)
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "G major",
                    "time_signature": "4/4",
                    "tempo_bpm": "124",
                    "musical_style": "classical_lyrical",
                    "rh_clef": "Treble",
                    "lh_clef": "Bass",
                    "pickup_measure": "pickup_anacrusis",
                    "opening_dynamic": "mf",
                },
            )
            if setup_ans is not None:
                setup_keys_seen.update(setup_ans.keys())
                return setup_ans

            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])

            if keys == {"lh_mode", "rh_mode"}:
                self.assertIn("lh_fingers_state", state)
                self.assertIn("rh_fingers_state", state)
                self.assertIn("subdivision_index", state)
                self.assertIn("subdivision_label", state)
                if total_ticks == 0:
                    return {
                        "lh_mode": _choice("lh_mode", "rest_or_hold"),
                        "rh_mode": _choice("rh_mode", "one_finger"),
                    }
                if total_ticks == 4:
                    return {
                        "lh_mode": _choice("lh_mode", "one_finger"),
                        "rh_mode": _choice("rh_mode", "one_finger"),
                    }
                if total_ticks in (6, 8):
                    return {
                        "lh_mode": _choice("lh_mode", "rest_or_hold"),
                        "rh_mode": _choice("rh_mode", "one_finger"),
                    }
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "rest_or_hold"),
                }

            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_finger"}:
                finger = {0: "f1", 4: "f2", 6: "f4", 8: "f1"}[total_ticks]
                return {"rh_finger": _choice("rh_finger", finger)}
            if keys == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "C4")}
            if keys == {"rh_f2_pitch"}:
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "E4")}
            if keys == {"rh_f4_pitch"}:
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "G4")}

            if "sustain_pedal" in keys:
                pedal_on = total_ticks in (4, 6)
                return self._answer_step3_batch(
                    questions,
                    durations={
                        "lh_f5_duration": "dotted_eighth",
                        "rh_f1_duration": "quarter" if total_ticks == 0 else "sixteenth",
                        "rh_f2_duration": "eighth",
                        "rh_f4_duration": "eighth",
                    },
                    articulations={"lh_articulation": "tenuto", "rh_articulation": "legato"},
                    dynamics={"lh_dynamic": "f", "rh_dynamic": "mf"},
                    sustain="down" if pedal_on else "up",
                    soft="down" if pedal_on else "up",
                )
            if "superposition_choice" in keys:
                self.assertIn("superposition_candidates", state)
                return self._superposition_answers(winner=1, is_song_done=0.1)
            if keys == {"is_song_done"}:
                self.assertEqual(questions[0].qtype, "noul")
                return {
                    "is_song_done": _noul(
                        "is_song_done", 0.95 if total_ticks >= 12 else 0.1
                    )
                }
            raise AssertionError(f"Unexpected question batch: {keys}")

        client = FakeDecisionClient(resolver)
        snapshots: list[PianoStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=client,
            config=self._fast_config(),
            on_state=snapshots.append,
            on_decision=decisions.append,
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

        self.assertEqual(
            setup_keys_seen,
            {
                "key_signature",
                "musical_style",
                "time_signature",
                "tempo_bpm",
                "rh_clef",
                "lh_clef",
                "pickup_measure",
                "opening_dynamic",
            },
        )
        self.assertEqual(len(captured_events), 12)
        self.assertTrue(all(ev.step_beats == 0.25 for ev in captured_events))
        self.assertEqual(
            [ev.subdivision_label for ev in captured_events[:8]],
            ["4", "4e", "4&", "4a", "1", "1e", "1&", "1a"],
        )

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(final_snap.key_signature, "G major")
        self.assertEqual(final_snap.bpm, 124)
        self.assertEqual(final_snap.lh_clef, "Bass")
        self.assertEqual(final_snap.rh_clef, "Treble")
        self.assertEqual(final_snap.opening_dynamic, "mf")
        self.assertTrue(final_snap.pickup_measure)
        self.assertEqual(final_snap.active_notes, [])
        self.assertFalse(final_snap.pedals.sustain)
        self.assertFalse(final_snap.pedals.soft)
        self.assertEqual(final_snap.queued_events, 0)
        self.assertAlmostEqual(final_snap.superposition_score, 0.91, places=2)
        self.assertEqual(final_snap.composition_beats_count, 3)

        playing_snaps = [s for s in snapshots if s.status == "playing" and s.active_notes]
        self.assertEqual(playing_snaps[0].measure, 0)
        self.assertAlmostEqual(playing_snaps[0].beat, 4.0, places=2)
        self.assertEqual(playing_snaps[0].subdivision_index, 0)
        self.assertEqual(playing_snaps[0].subdivision_label, "4")
        self.assertEqual(playing_snaps[0].lh_technique, "rest")
        self.assertEqual(playing_snaps[0].rh_technique, "single_note")
        self.assertAlmostEqual(playing_snaps[0].superposition_score, 0.91, places=2)
        self.assertEqual(playing_snaps[0].composition_beats_count, 1)

        # Beat 2 s2 (1&): LH C3 still finger-held (dotted_eighth = 0.75b), RH E4 pedal-sustained, RH G4 struck!
        self.assertTrue(
            any(
                s.measure == 1
                and s.subdivision_label == "1&"
                and {
                    (n.hand, n.finger, n.note_name)
                    for n in s.active_notes
                    if not n.sustained_by_pedal
                }
                == {("LH", 5, "C3"), ("RH", 4, "G4")}
                and {
                    (n.hand, n.finger, n.note_name)
                    for n in s.active_notes
                    if n.sustained_by_pedal
                }
                == {("RH", 2, "E4")}
                and s.pedals.sustain
                and s.pedals.soft
                for s in playing_snaps
            )
        )
        rest_snaps = [
            s
            for s in snapshots
            if s.status == "playing" and not s.active_notes and not s.pedals.sustain
        ]
        self.assertTrue(rest_snaps)

    def test_first_sound_guard_and_subsequent_rest_ticks(self) -> None:
        # Tick 1: both lh_mode (rest_or_hold, chord prob=0.10) and rh_mode (rest_or_hold, one_finger prob=0.40)
        # -> First-Sound Guard picks RH one_finger and plays!
        # Tick 2..4 (1e, 1&, 1a): both say rest_or_hold -> fast path! Only 1a asks is_song_done -> 0.95!
        tick_strikes: list[bool] = []
        done_labels: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": DecisionAnswer(
                        key="lh_mode",
                        qtype="choice",
                        choice="rest_or_hold",
                        probabilities={"rest_or_hold": 0.80, "one_finger": 0.15, "chord": 0.05},
                        confidence=0.80,
                    ),
                    "rh_mode": DecisionAnswer(
                        key="rh_mode",
                        qtype="choice",
                        choice="rest_or_hold",
                        probabilities={"rest_or_hold": 0.55, "one_finger": 0.40, "chord": 0.05},
                        confidence=0.55,
                    ),
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            if keys == {"is_song_done"}:
                done_labels.append(str(state["subdivision_label"]))
                return {"is_song_done": _noul("is_song_done", 0.95 if total_ticks >= 4 else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                tick_strikes.append(bool(ev.newly_struck))
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        # Tick 1 forced to strike via First-Sound Guard, ticks 2..4 allowed to rest!
        self.assertEqual(tick_strikes, [True, False, False, False])
        # On rest ticks 2..4, is_song_done is asked ONLY after beat boundary sub_idx == 3 (advancing to "2")!
        self.assertEqual(done_labels, ["2"])

    def test_clef_pitch_selection_treble_lh_and_bass_rh(self) -> None:
        pitch_criteria_seen: dict[str, dict] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "F major",
                    "time_signature": "3/4",
                    "musical_style": "romantic_expressive",
                    "rh_clef": "Bass",
                    "lh_clef": "Treble",
                    "opening_dynamic": "f",
                },
            )
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f3")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f2")}
            if keys == {"lh_f3_pitch"}:
                pitch_criteria_seen["lh_f3_pitch"] = dict(questions[0].criteria)
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "G5")}
            if keys == {"rh_f2_pitch"}:
                pitch_criteria_seen["rh_f2_pitch"] = dict(questions[0].criteria)
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "G2")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="eighth",
                    dynamics={"lh_dynamic": "f", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(final_snap.lh_clef, "Treble")
        self.assertEqual(final_snap.rh_clef, "Bass")
        self.assertEqual(final_snap.opening_dynamic, "f")
        self.assertFalse(final_snap.pickup_measure)

        self.assertIn("G5", pitch_criteria_seen["lh_f3_pitch"])
        self.assertIn("C6", pitch_criteria_seen["lh_f3_pitch"])
        self.assertNotIn("C2", pitch_criteria_seen["lh_f3_pitch"])

        self.assertIn("C2", pitch_criteria_seen["rh_f2_pitch"])
        self.assertIn("G2", pitch_criteria_seen["rh_f2_pitch"])
        self.assertNotIn("C6", pitch_criteria_seen["rh_f2_pitch"])

        playing = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 2]
        self.assertTrue(playing)
        by_hand = {(n.hand, n.finger): n.note_name for n in playing[0].active_notes}
        self.assertEqual(by_hand, {("LH", 3): "G5", ("RH", 2): "G2"})

    def test_hand_span_adaptation_borrow_other_hand(self) -> None:
        span_triggered = {"called": False, "instruction": ""}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"musical_style": "romantic_expressive"}
            )
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if "lh_f5_play" in keys:
                return {
                    q.key: _noul(
                        q.key, 0.9 if q.key in ("lh_f5_play", "lh_f1_play") else 0.05
                    )
                    for q in questions
                }
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if keys == {"lh_f1_pitch"}:
                return {"lh_f1_pitch": _choice("lh_f1_pitch", "C4")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions, durations="eighth", actions="chord_block", dynamics="f"
                )
            if keys == {"hand_span_adaptation"}:
                span_triggered["called"] = True
                span_triggered["instruction"] = questions[0].instructions
                return {
                    "hand_span_adaptation": _choice(
                        "hand_span_adaptation", "borrow_other_hand"
                    )
                }
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertTrue(span_triggered["called"])
        self.assertEqual(
            span_triggered["instruction"],
            "How should the left hand play this wide chord?",
        )

        chord_snaps = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 3]
        self.assertTrue(chord_snaps)
        by_name = {n.note_name: n for n in chord_snaps[0].active_notes}
        self.assertEqual(by_name["C2"].hand, "LH")
        self.assertEqual(by_name["C4"].hand, "RH")
        self.assertEqual(by_name["C4"].finger, 1)
        self.assertEqual(by_name["E4"].hand, "RH")
        self.assertEqual(by_name["E4"].finger, 3)

    def test_polyphonic_overlapping_durations_and_dotted_eighth(self) -> None:
        # Tick 1 (M1 1, total_ticks=0): LH f5 plays C3 (half=2.0b); RH f1 plays E4 (dotted_eighth=0.75b), sustain up.
        # Tick 4 (M1 1a, total_ticks=3): E4 lifts, C3 held (1.25b), RH f3 strikes G4 (sixteenth).
        # Tick 5 (M1 2, total_ticks=4): LH f5 still holding C3 (1.0b), RH f4 plays A4 (sixteenth) with sustain=down.
        m1_b2_lh_state: dict[str, str] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])

            if keys == {"lh_mode", "rh_mode"}:
                if total_ticks == 4:
                    m1_b2_lh_state.update(state["lh_fingers_state"])
                    self.assertEqual(state["lh_free_fingers"], 4)
                    self.assertEqual(state["rh_free_fingers"], 5)
                if total_ticks == 0:
                    return {
                        "lh_mode": _choice("lh_mode", "one_finger"),
                        "rh_mode": _choice("rh_mode", "one_finger"),
                    }
                if total_ticks in (3, 4):
                    return {
                        "lh_mode": _choice("lh_mode", "rest_or_hold"),
                        "rh_mode": _choice("rh_mode", "one_finger"),
                    }
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "rest_or_hold"),
                }

            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_finger"}:
                finger = {0: "f1", 3: "f3", 4: "f4"}[total_ticks]
                return {"rh_finger": _choice("rh_finger", finger)}
            if keys == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "E4")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "G4")}
            if keys == {"rh_f4_pitch"}:
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "A4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations={
                        "lh_f5_duration": "half",
                        "rh_f1_duration": "dotted_eighth",
                        "rh_f3_duration": "sixteenth",
                        "rh_f4_duration": "sixteenth",
                    },
                    articulations={"lh_articulation": "tenuto", "rh_articulation": "legato"},
                    dynamics="mf",
                    sustain="down" if total_ticks >= 4 else "up",
                    soft="up",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 4 else 0.1
                )
            raise AssertionError(f"Unexpected question batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            m1_b2_lh_state,
            {
                "f5": "holding C3 (1.0b)",
                "f4": "free",
                "f3": "free",
                "f2": "free",
                "f1": "free",
            },
        )

        # Verify E4 (dotted_eighth = 0.75b) is sounding at 1, 1e, 1&, and releases right before 1a!
        e4_playing_labels = [
            s.subdivision_label
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and any(n.note_name == "E4" and not n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertEqual(e4_playing_labels, ["1", "1e", "1&"])

        strike_1a = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.subdivision_label == "1a"
        ]
        self.assertTrue(strike_1a)
        self.assertEqual(
            {(n.hand, n.note_name) for n in strike_1a[0].active_notes},
            {("LH", "C3"), ("RH", "G4")},
        )

        # Tick 5 (A4 sixteenth with sustain down) becomes sustained_by_pedal after 0.25b!
        pedal_sustained_snaps = [
            s
            for s in snapshots
            if s.current_stage == "Polyphonic Release"
            and any(n.note_name == "A4" and n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertTrue(pedal_sustained_snaps)
        self.assertEqual(pedal_sustained_snaps[0].rh_free_fingers, 5)

    def test_independent_finger_polyphony_across_16th_ticks(self) -> None:
        # Beat 1 (ticks 0..3): LH holds C2/C3 (half=2.0b), RH walks f1=C4 (half=2.0b), f2=D4, f3=E4, f5=G4 (sixteenths)
        # Beat 2 (ticks 4..7): syncopated strikes on 2e (tick 5, F4) and 2a (tick 7, A4) while C2, C3, C4 stay held!
        # Also verify held RH f1 is NOT asked in rh_f*_play on tick 5 (2e)!
        tick6_qs: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"musical_style": "minimalist_pulse"}
            )
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])

            if keys == {"lh_mode", "rh_mode"}:
                lh_m = "individual_fingers" if total_ticks == 0 else "rest_or_hold"
                rh_m = (
                    "individual_fingers"
                    if total_ticks in (0, 1, 2, 3, 5, 7)
                    else "rest_or_hold"
                )
                return {"lh_mode": _choice("lh_mode", lh_m), "rh_mode": _choice("rh_mode", rh_m)}

            if any(q.key.startswith("lh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key, 0.9 if q.key in ("lh_f5_play", "lh_f1_play") else 0.05
                    )
                    for q in questions
                }
            if any(q.key.startswith("rh_f") and q.key.endswith("_play") for q in questions):
                if total_ticks == 5:
                    tick6_qs.extend(q.key for q in questions)
                target = {
                    0: "rh_f1_play",
                    1: "rh_f2_play",
                    2: "rh_f3_play",
                    3: "rh_f5_play",
                    5: "rh_f2_play",
                    7: "rh_f4_play",
                }[total_ticks]
                return {
                    q.key: _noul(q.key, 0.9 if q.key == target else 0.05)
                    for q in questions
                }

            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if keys == {"lh_f1_pitch"}:
                return {"lh_f1_pitch": _choice("lh_f1_pitch", "C3")}
            if keys == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "C4")}
            if keys == {"rh_f2_pitch"}:
                return {
                    "rh_f2_pitch": _choice(
                        "rh_f2_pitch", "D4" if total_ticks == 1 else "F4"
                    )
                }
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if keys == {"rh_f5_pitch"}:
                return {"rh_f5_pitch": _choice("rh_f5_pitch", "G4")}
            if keys == {"rh_f4_pitch"}:
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "A4")}

            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations={
                        "lh_f5_duration": "half",
                        "lh_f1_duration": "half",
                        "rh_f1_duration": "half",
                        "rh_f2_duration": "sixteenth" if total_ticks == 1 else "eighth",
                        "rh_f3_duration": "sixteenth",
                        "rh_f5_duration": "sixteenth",
                        "rh_f4_duration": "sixteenth",
                    },
                    actions="chord_block",
                    articulations={
                        "lh_articulation": "tenuto",
                        "rh_articulation": "accent" if total_ticks >= 5 else "legato",
                    },
                    dynamics={
                        "lh_dynamic": "mf",
                        "rh_dynamic": "f" if total_ticks >= 5 else "mf",
                    },
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 7 else 0.1
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95 if total_ticks >= 8 else 0.1)}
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
        self.assertEqual(len(captured_events), 8)
        self.assertTrue(all(ev.step_beats == 0.25 for ev in captured_events))
        self.assertEqual([ev.subdivision_index for ev in captured_events], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(
            [ev.subdivision_label for ev in captured_events],
            ["1", "1e", "1&", "1a", "2", "2e", "2&", "2a"],
        )

        # Held RH f1 was omitted from rh_f*_play on tick 6 (2e)!
        self.assertNotIn("rh_f1_play", tick6_qs)
        self.assertEqual(tick6_qs, ["rh_f2_play", "rh_f3_play", "rh_f4_play", "rh_f5_play"])

        self.assertEqual([n.note_name for n in captured_events[1].newly_struck], ["D4"])
        self.assertEqual([n.note_name for n in captured_events[2].newly_struck], ["E4"])
        self.assertEqual([n.note_name for n in captured_events[3].newly_struck], ["G4"])
        self.assertEqual(captured_events[4].newly_struck, [])
        self.assertEqual([n.note_name for n in captured_events[5].newly_struck], ["F4"])
        self.assertEqual(captured_events[6].newly_struck, [])
        self.assertEqual([n.note_name for n in captured_events[7].newly_struck], ["A4"])
        on_2a = {(n.hand, n.note_name) for n in captured_events[7].active_notes_on_strike}
        self.assertEqual(on_2a, {("LH", "C2"), ("LH", "C3"), ("RH", "C4"), ("RH", "A4")})

    def test_producer_consumer_prebuffer_and_gapless_queued_playback(self) -> None:
        strike_times: list[float] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"tempo_bpm": "124", "musical_style": "minimalist_pulse"}
            )
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            if keys == {"lh_mode", "rh_mode"}:
                if total_ticks <= 3:
                    time.sleep(0.002)
                else:
                    time.sleep(0.28)
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"rh_finger"}:
                finger = {0: "f1", 1: "f2", 2: "f3", 3: "f5"}.get(total_ticks, "f2")
                return {"rh_finger": _choice("rh_finger", finger)}
            if any(q.key.endswith("_pitch") for q in questions):
                pitch = {0: "C4", 1: "D4", 2: "E4", 3: "F4"}.get(total_ticks, "G4")
                return {questions[0].key: _choice(questions[0].key, pitch)}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="sixteenth",
                    articulations="staccato",
                    dynamics="mp",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 4 else 0.1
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
        final_snap = engine.run_sync(max_steps=5)

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(strike_times), 5)

        buffering_snaps = [s for s in snapshots if s.status == "buffering"]
        self.assertTrue(buffering_snaps)
        self.assertTrue(any(s.prebuffer_target == 4 for s in buffering_snaps))

        playing_strikes = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertGreaterEqual(playing_strikes[0].queued_events, 3)

        gap_1_to_3 = strike_times[2] - strike_times[0]
        self.assertLess(gap_1_to_3, 0.35)

    def test_stop_mid_play_cancels_both_threads_drains_queue_and_is_idempotent(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions, {"tempo_bpm": "72"})
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f2")}
            if keys == {"rh_f2_pitch"}:
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "C4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions, durations="whole", sustain="down", soft="up"
                )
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
            config=AppConfig(
                audio_enabled=False,
                prebuffer_events=2,
                queue_maxsize=8,
            ),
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
        engine.stop()

        self.assertLess(elapsed, 0.5)
        self.assertFalse(engine.is_running())
        self.assertEqual(engine._event_queue.qsize(), 0)
        self.assertEqual(snapshots[-1].status, "idle")
        self.assertEqual(snapshots[-1].active_notes, [])
        self.assertFalse(snapshots[-1].pedals.sustain)
        self.assertEqual(snapshots[-1].queued_events, 0)
        self.assertEqual(snapshots[-1].lh_technique, "idle")
        self.assertEqual(snapshots[-1].rh_technique, "idle")

    def test_client_error_transitions_to_error_state(self) -> None:
        class FailingClient:
            def decide(self, state, questions, cancel_event=None):
                raise DecisionModelError("network unreachable")

        engine = PianoDecisionEngine(client=FailingClient(), config=self._fast_config())
        snap = engine.run_sync()
        self.assertEqual(snap.status, "error")
        self.assertIn("network unreachable", snap.error_message or "")
        self.assertFalse(engine.is_running())

    def test_human_finger_names_non_directive_questions_and_harmonious_collision_fallback(self) -> None:
        pitch_instructions: dict[str, str] = {}
        duration_instructions: dict[str, str] = {}
        all_instructions: list[str] = []
        inst_lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            with inst_lock:
                for q in questions:
                    all_instructions.append(q.instructions)
            setup_ans = self._answer_setup_if_applicable(
                questions, {"opening_dynamic": "mf"}
            )
            if setup_ans is not None:
                if questions[0].key == "key_signature":
                    self.assertGreaterEqual(len(questions[0].criteria), 24)
                return setup_ans

            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if any(q.key.startswith("lh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key, 0.9 if q.key in ("lh_f5_play", "lh_f1_play") else 0.05
                    )
                    for q in questions
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys <= {"lh_f5_pitch", "lh_f1_pitch"}:
                with inst_lock:
                    pitch_instructions[questions[0].key] = questions[0].instructions
                # Force duplicate C2 for both LH fingers -> harmonious +7 (G2) fallback!
                return {questions[0].key: _choice(questions[0].key, "C2")}
            if keys == {"rh_f3_pitch"}:
                with inst_lock:
                    pitch_instructions["rh_f3_pitch"] = questions[0].instructions
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if "sustain_pedal" in keys:
                with inst_lock:
                    for q in questions:
                        if q.key.endswith("_duration"):
                            duration_instructions[q.key] = q.instructions
                return self._answer_step3_batch(
                    questions,
                    durations="eighth",
                    actions="chord_block",
                    dynamics={"lh_dynamic": "mf", "rh_dynamic": "f"},
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        client = FakeDecisionClient(resolver)
        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=client,
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            pitch_instructions["lh_f5_pitch"],
            "Given what has been played so far in this composition, what note should the left pinky finger play next?",
        )
        self.assertEqual(
            pitch_instructions["lh_f1_pitch"],
            "Given what has been played so far in this composition, what note should the left thumb play next?",
        )
        self.assertEqual(
            pitch_instructions["rh_f3_pitch"],
            "Given what has been played so far in this composition, what note should the right middle finger play next?",
        )
        self.assertEqual(
            duration_instructions["lh_f5_duration"],
            "Given what has been played so far in this composition, what duration should the left pinky finger hold?",
        )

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

        playing_snaps = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 3]
        self.assertTrue(playing_snaps)
        lh_notes = sorted(
            ((n.finger, n.note_name) for n in playing_snaps[0].active_notes if n.hand == "LH"),
            reverse=True,
        )
        self.assertEqual(lh_notes, [(5, "C2"), (1, "G2")])

    def test_both_hands_simultaneous_chord_block(self) -> None:
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"opening_dynamic": "mf"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            if any(q.key.startswith("lh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("lh_f5_play", "lh_f3_play", "lh_f1_play") else 0.05,
                    )
                    for q in questions
                }
            if any(q.key.startswith("rh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("rh_f1_play", "rh_f3_play", "rh_f5_play") else 0.05,
                    )
                    for q in questions
                }
            pitches = {
                "lh_f5_pitch": "C2",
                "lh_f3_pitch": "G2",
                "lh_f1_pitch": "C3",
                "rh_f1_pitch": "E4",
                "rh_f3_pitch": "G4",
                "rh_f5_pitch": "C5",
            }
            if len(questions) == 1 and questions[0].key in pitches:
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    actions="chord_block",
                    articulations={"lh_articulation": "tenuto", "rh_articulation": "legato"},
                    dynamics={"lh_dynamic": "mf", "rh_dynamic": "f"},
                    sustain="down",
                    soft="up",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        strike_snaps = [
            s
            for s in snapshots
            if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertEqual(len(strike_snaps), 1)
        snap = strike_snaps[0]
        self.assertEqual(snap.lh_technique, "chord_block")
        self.assertEqual(snap.rh_technique, "chord_block")
        self.assertEqual(snap.lh_free_fingers, 2)
        self.assertEqual(snap.rh_free_fingers, 2)
        self.assertEqual(
            {(n.hand, n.finger, n.note_name) for n in snap.active_notes},
            {
                ("LH", 5, "C2"),
                ("LH", 3, "G2"),
                ("LH", 1, "C3"),
                ("RH", 1, "E4"),
                ("RH", 3, "G4"),
                ("RH", 5, "C5"),
            },
        )
        self.assertTrue(all(n.onset_offset_sec == 0.0 for n in snap.active_notes))

    def test_chord_roll_staggering_and_progressive_roll_frames(self) -> None:
        hand_span_called = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {
                    "key_signature": "Eb major",
                    "tempo_bpm": "96",
                    "musical_style": "romantic_expressive",
                },
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "hand_span_adaptation" in keys:
                hand_span_called["n"] += 1
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            if any(q.key.startswith("lh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("lh_f5_play", "lh_f3_play", "lh_f1_play") else 0.05,
                    )
                    for q in questions
                }
            if any(q.key.startswith("rh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("rh_f1_play", "rh_f3_play", "rh_f5_play") else 0.05,
                    )
                    for q in questions
                }
            pitches = {
                "lh_f5_pitch": "C2",
                "lh_f3_pitch": "G2",
                "lh_f1_pitch": "C3",
                "rh_f1_pitch": "Eb4",
                "rh_f3_pitch": "G4",
                "rh_f5_pitch": "C5",
            }
            if len(questions) == 1 and questions[0].key in pitches:
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    actions="chord_roll",
                    dynamics={"lh_dynamic": "mf", "rh_dynamic": "f"},
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=AppConfig(
                audio_enabled=False,
                prebuffer_events=1,
                queue_maxsize=4,
            ),
            on_state=snapshots.append,
        )

        captured_events: list[ScheduledEvent] = []
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]

        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        # Already rolled in Step 3 -> Hand-Span Gate is NOT called!
        self.assertEqual(hand_span_called["n"], 0)

        self.assertEqual(len(captured_events), 1)
        ev = captured_events[0]
        self.assertEqual(ev.step_beats, 0.25)
        self.assertEqual(ev.lh_technique, "chord_roll")
        self.assertEqual(ev.rh_technique, "chord_roll")
        lh_offsets = [
            n.onset_offset_sec
            for n in sorted((n for n in ev.newly_struck if n.hand == "LH"), key=lambda x: x.midi)
        ]
        rh_offsets = [
            n.onset_offset_sec
            for n in sorted((n for n in ev.newly_struck if n.hand == "RH"), key=lambda x: x.midi)
        ]
        self.assertEqual(lh_offsets, [0.0, 0.035, 0.07])
        self.assertEqual(rh_offsets, [0.0, 0.035, 0.07])
        self.assertEqual(len(ev.roll_frames), 3)
        self.assertEqual([len(notes) for _t, notes in ev.roll_frames], [2, 4, 6])

        playing_frames = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertEqual([len(s.active_notes) for s in playing_frames], [2, 4, 6])
        self.assertEqual(playing_frames[-1].lh_technique, "chord_roll")
        self.assertEqual(playing_frames[-1].rh_technique, "chord_roll")

    def test_single_note_fingering_respects_model_choice_without_directive_override(self) -> None:
        # Verify rh_action ONLY exposes chord_block & chord_roll when >=2 fingers play,
        # is NOT asked when 1 finger plays, and single-finger choices are respected directly.
        rh_fingers_played: dict[int, list[int]] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            if any(q.key.startswith("rh_f") and q.key.endswith("_play") for q in questions):
                for q in questions:
                    self.assertEqual(q.qtype, "noul")
                    self.assertEqual(q.criteria, {"true": "Yes", "false": "No"})
                active = {
                    0: {"rh_f1_play", "rh_f3_play", "rh_f5_play"},
                    1: {"rh_f1_play"},
                    2: {"rh_f3_play"},
                    3: {"rh_f4_play"},
                }[total_ticks]
                return {
                    q.key: _noul(q.key, 0.9 if q.key in active else 0.05)
                    for q in questions
                }
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                finger = int(questions[0].key.split("_")[1][1:])
                rh_fingers_played.setdefault(total_ticks, []).append(finger)
                pitches = {
                    (0, 1): "C4",
                    (0, 3): "E4",
                    (0, 5): "G4",
                    (1, 1): "D4",
                    (2, 3): "E4",
                    (3, 4): "F4",
                }
                return {questions[0].key: _choice(questions[0].key, pitches[(total_ticks, finger)])}
            if "sustain_pedal" in keys:
                if total_ticks == 0:
                    self.assertIn("rh_action", keys)
                    rh_action_q = next(q for q in questions if q.key == "rh_action")
                    self.assertEqual(set(rh_action_q.criteria.keys()), {"chord_block", "chord_roll"})
                else:
                    self.assertNotIn("rh_action", keys)
                return self._answer_step3_batch(
                    questions, durations="sixteenth", actions="chord_block", dynamics="mp"
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 3 else 0.1
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(
            [rh_fingers_played[t] for t in sorted(rh_fingers_played)],
            [[1, 3, 5], [1], [3], [4]],
        )

    def test_anatomical_finger_pitch_alignment_preserves_durations(self) -> None:
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"key_signature": "A minor"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            if any(q.key.startswith("lh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("lh_f5_play", "lh_f3_play", "lh_f1_play") else 0.05,
                    )
                    for q in questions
                }
            if any(q.key.startswith("rh_f") and q.key.endswith("_play") for q in questions):
                return {
                    q.key: _noul(
                        q.key,
                        0.9 if q.key in ("rh_f2_play", "rh_f4_play") else 0.05,
                    )
                    for q in questions
                }
            pitches = {
                "lh_f5_pitch": "C3",
                "lh_f3_pitch": "C2",
                "lh_f1_pitch": "G2",
                "rh_f2_pitch": "B4",
                "rh_f4_pitch": "Ab4",
            }
            if len(questions) == 1 and questions[0].key in pitches:
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations={
                        "lh_f5_duration": "half",
                        "lh_f3_duration": "eighth",
                        "lh_f1_duration": "eighth",
                        "rh_f2_duration": "quarter",
                        "rh_f4_duration": "eighth",
                    },
                    actions="chord_block",
                    dynamics="mf",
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
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        playing = [
            s
            for s in snapshots
            if s.status == "playing" and s.current_stage == "Playing" and len(s.active_notes) == 5
        ]
        self.assertEqual(len(playing), 1)
        by_hf = {(n.hand, n.finger): (n.note_name, n.duration_beats) for n in playing[0].active_notes}
        self.assertEqual(
            by_hf,
            {
                ("LH", 5): ("C2", 2.0),
                ("LH", 3): ("G2", 0.5),
                ("LH", 1): ("C3", 0.5),
                ("RH", 2): ("G#4", 1.0),
                ("RH", 4): ("B4", 0.5),
            },
        )

    def test_superposition_evaluates_candidates_and_collapses_to_highest_scoring_candidate(
        self,
    ) -> None:
        # Tick 1 (total_ticks=0): LH f2 ("C3":0.50, "E3":0.35, "G3":0.15) and RH f1 ("C4":0.45, "E4":0.35, "G4":0.20)
        # Candidate 2 wins (0.94) -> collapses to ("E3", "E4")!
        # Tick 2 (total_ticks=1): Candidate 2 and 3 tie at 0.88 -> tie-broken by superposition_choice="candidate_3" -> ("A2", "C5")!
        sp_states_seen: list[dict] = []
        sp_questions_seen: list[list[DecisionQuestion]] = []
        sp_lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])

            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f2" if total_ticks == 0 else "f4")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f1" if total_ticks == 0 else "f5")}
            if keys == {"lh_f2_pitch"}:
                return {
                    "lh_f2_pitch": DecisionAnswer(
                        key="lh_f2_pitch",
                        qtype="choice",
                        choice="C3",
                        probabilities={"C3": 0.50, "E3": 0.35, "G3": 0.15},
                        confidence=0.50,
                    )
                }
            if keys == {"rh_f1_pitch"}:
                return {
                    "rh_f1_pitch": DecisionAnswer(
                        key="rh_f1_pitch",
                        qtype="choice",
                        choice="C4",
                        probabilities={"C4": 0.45, "E4": 0.35, "G4": 0.20},
                        confidence=0.45,
                    )
                }
            if keys == {"lh_f4_pitch"}:
                return {
                    "lh_f4_pitch": DecisionAnswer(
                        key="lh_f4_pitch",
                        qtype="choice",
                        choice="D2",
                        probabilities={"D2": 0.45, "F2": 0.30, "A2": 0.25},
                        confidence=0.45,
                    )
                }
            if keys == {"rh_f5_pitch"}:
                return {
                    "rh_f5_pitch": DecisionAnswer(
                        key="rh_f5_pitch",
                        qtype="choice",
                        choice="G4",
                        probabilities={"G4": 0.40, "A4": 0.35, "C5": 0.25},
                        confidence=0.40,
                    )
                }
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="sixteenth",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                with sp_lock:
                    sp_states_seen.append(dict(state))
                    sp_questions_seen.append(list(questions))
                if total_ticks == 0:
                    return self._superposition_answers(
                        winner=2,
                        scores={1: 0.35, 2: 0.94, 3: 0.60},
                        is_song_done=0.1,
                    )
                return self._superposition_answers(
                    winner=3,
                    scores={1: 0.40, 2: 0.88, 3: 0.88},
                    is_song_done=0.95,
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95 if total_ticks >= 2 else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
            on_decision=decisions.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(len(sp_questions_seen), 2)
        sp_q_map = {q.key: q.instructions for q in sp_questions_seen[0]}
        self.assertEqual(
            sp_q_map,
            {
                "candidate_1_sound_good": "Candidate 1: Given what has been played so far, would this sound good?",
                "candidate_1_makes_sense": "Candidate 1: Given what has been played so far, does this make sense for this composition?",
                "candidate_1_too_repetitive": "Candidate 1: Given what has been played so far, is this too repetitive?",
                "candidate_2_sound_good": "Candidate 2: Given what has been played so far, would this sound good?",
                "candidate_2_makes_sense": "Candidate 2: Given what has been played so far, does this make sense for this composition?",
                "candidate_2_too_repetitive": "Candidate 2: Given what has been played so far, is this too repetitive?",
                "candidate_3_sound_good": "Candidate 3: Given what has been played so far, would this sound good?",
                "candidate_3_makes_sense": "Candidate 3: Given what has been played so far, does this make sense for this composition?",
                "candidate_3_too_repetitive": "Candidate 3: Given what has been played so far, is this too repetitive?",
                "superposition_choice": "Given what has been played so far, which candidate continuation sounds best and makes the most sense for this composition?",
                "is_song_done": "Given what has been played so far in this composition, is this musical composition done?",
            },
        )
        cands_t1 = sp_states_seen[0]["superposition_candidates"]
        self.assertEqual(set(cands_t1.keys()), {"candidate_1", "candidate_2", "candidate_3"})
        self.assertIn("V:1(RH): E", cands_t1["candidate_2"]["abc"])
        self.assertIn("V:2(LH): E,", cands_t1["candidate_2"]["abc"])

        playing_t1 = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.subdivision_label == "1"
        ]
        self.assertTrue(playing_t1)
        self.assertEqual(
            {(n.hand, n.finger, n.note_name) for n in playing_t1[0].active_notes},
            {("LH", 2, "E3"), ("RH", 1, "E4")},
        )

        playing_t2 = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.subdivision_label == "1e"
        ]
        self.assertTrue(playing_t2)
        self.assertEqual(
            {(n.hand, n.finger, n.note_name) for n in playing_t2[0].active_notes},
            {("LH", 4, "A2"), ("RH", 5, "C5")},
        )
        self.assertAlmostEqual(playing_t2[0].superposition_score, 0.88, places=2)
        self.assertTrue(any(d.stage == "Super-Positioning" for d in decisions))

    def test_superposition_single_candidate_uses_exact_bare_questions(self) -> None:
        sp_questions_seen: list[list[DecisionQuestion]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "rest_or_hold"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="quarter", dynamics="mp")
            if "candidate_1_sound_good" in keys:
                sp_questions_seen.append(list(questions))
                return self._superposition_answers(winner=1, k=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.superposition_candidates = 1
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(sp_questions_seen), 1)
        self.assertEqual(
            {q.key: q.instructions for q in sp_questions_seen[0]},
            {
                "candidate_1_sound_good": "Given what has been played so far, would this sound good?",
                "candidate_1_makes_sense": "Given what has been played so far, does this make sense for this composition?",
                "candidate_1_too_repetitive": "Given what has been played so far, is this too repetitive?",
                "is_song_done": "Given what has been played so far in this composition, is this musical composition done?",
            },
        )

    def test_superposition_discard_and_retry_when_sound_good_no(self) -> None:
        mode_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                mode_states.append(dict(state))
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            is_retry = bool(state.get("rejected_attempts"))
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f4" if is_retry else "f2")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f5" if is_retry else "f3")}
            if keys == {"lh_f2_pitch"}:
                return {"lh_f2_pitch": _choice("lh_f2_pitch", "C3")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if keys == {"lh_f4_pitch"}:
                return {"lh_f4_pitch": _choice("lh_f4_pitch", "G2")}
            if keys == {"rh_f5_pitch"}:
                return {"rh_f5_pitch": _choice("rh_f5_pitch", "G4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.85, 2: 0.80, 3: 0.75},
                        verdicts={1: "no", 2: "no", 3: "no"},
                        is_song_done=0.1,
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.92, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                    is_song_done=0.95,
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
            on_decision=decisions.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(len(mode_states), 2)
        self.assertEqual(mode_states[0]["rejected_attempts"], [])
        self.assertEqual(len(mode_states[1]["rejected_attempts"]), 1)
        self.assertIn("sound_good=no", mode_states[1]["rejected_attempts"][0]["reason"])
        self.assertIn("V:1(RH): E4 | V:2(LH): C,4", mode_states[1]["rejected_attempts"][0]["summary"])

        # Attempt 1 was NOT committed to _planned_composition_history; only Attempt 2 was committed!
        self.assertEqual(len(engine._planned_composition_history), 1)
        committed = engine._planned_composition_history[0]
        self.assertNotIn("C3/f2", committed["summary"])
        self.assertIn("G2/f4", committed["summary"])
        self.assertIn("G4/f5", committed["summary"])
        self.assertEqual(committed["superposition_retries"], 1)
        self.assertEqual(committed["sound_good_verdict"], "yes")

        playing = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertTrue(playing)
        self.assertEqual(playing[0].superposition_retries, 1)
        self.assertEqual(playing[0].sound_good_verdict, "yes")
        self.assertTrue(
            any(
                d.stage == "Super-Positioning" and d.choice == "discarded_retry"
                for d in decisions
            )
        )

    def test_superposition_discard_and_retry_when_makes_sense_below_threshold(self) -> None:
        mode_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                mode_states.append(dict(state))
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f3")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f2")}
            if keys == {"lh_f3_pitch"}:
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "C3")}
            if keys == {"rh_f2_pitch"}:
                pitch_rh = "E4" if state.get("rejected_attempts") else "D4"
                return {"rh_f2_pitch": _choice("rh_f2_pitch", pitch_rh)}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.35, 2: 0.25, 3: 0.10},
                        verdicts={1: "yes", 2: "yes", 3: "yes"},
                        is_song_done=0.1,
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.89, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                    is_song_done=0.95,
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(mode_states), 2)
        self.assertIn("makes_sense=no", mode_states[1]["rejected_attempts"][0]["reason"])
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertIn("E4/f2", engine._planned_composition_history[0]["summary"])
        self.assertEqual(engine._planned_composition_history[0]["superposition_retries"], 1)

    def test_superposition_discard_and_retry_when_too_repetitive(self) -> None:
        mode_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                mode_states.append(dict(state))
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_f3_pitch"}:
                return {
                    "rh_f3_pitch": DecisionAnswer(
                        key="rh_f3_pitch",
                        qtype="choice",
                        choice="E4",
                        probabilities={"E4": 0.55, "G4": 0.30, "A4": 0.15},
                        confidence=0.55,
                    )
                }
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.92, 2: 0.88, 3: 0.85},
                        verdicts={1: "yes", 2: "yes", 3: "yes"},
                        too_repetitive={1: 0.85, 2: 0.62, 3: 0.50},
                        is_song_done=0.1,
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.95, 2: 0.89, 3: 0.40},
                    verdicts={1: "yes", 2: "yes", 3: "no"},
                    too_repetitive={1: 0.78, 2: 0.12, 3: 0.10},
                    is_song_done=0.1,
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(mode_states), 2)
        rej = mode_states[1]["rejected_attempts"][0]
        self.assertIn("too_repetitive=yes", rej["reason"])
        self.assertTrue(all(c["reason"] == "too_repetitive=yes" for c in rej["candidates"]))
        # On Attempt 2, Candidate 1 was rejected as too_repetitive=0.78, so Candidate 2 (G4) won!
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertIn("G4/f3", engine._planned_composition_history[0]["summary"])
        self.assertEqual(engine._planned_composition_history[0]["superposition_retries"], 1)

    def test_superposition_yes_with_resolution_tension_and_resolution_lifecycle(self) -> None:
        # max_tension_beats=1:
        # Tick 1 (1): sound_good="yes_with_resolution", makes_sense=0.90 -> accepted, unresolved_tension_beats=1!
        # Tick 2 (1e) attempt 1: sound_good="yes_with_resolution" -> rejected ("tension_cap_reached")!
        # Tick 2 (1e) attempt 2: sound_good="yes" -> accepted, resolves unresolved_tension_beats back to 0!
        tick2_mode_states: list[dict] = []
        sp_calls = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            is_t2 = total_ticks >= 1

            if keys == {"lh_mode", "rh_mode"}:
                if is_t2:
                    tick2_mode_states.append(dict(state))
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_f3_pitch"}:
                rh_note = (
                    "F#4"
                    if not is_t2
                    else ("G4" if state.get("rejected_attempts") else "B4")
                )
                return {"rh_f3_pitch": _choice("rh_f3_pitch", rh_note)}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="sixteenth",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                if sp_calls["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.90, 2: 0.30, 3: 0.30},
                        verdicts={1: "yes_with_resolution", 2: "no", 3: "no"},
                        is_song_done=0.1,
                    )
                if sp_calls["n"] == 2:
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
                    scores={1: 0.93, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                    is_song_done=0.95,
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        setattr(cfg, "max_tension_beats", 1)
        setattr(cfg, "superposition_max_retries", 2)
        setattr(cfg, "speculative_prefetch", False)
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(len(tick2_mode_states), 2)
        self.assertEqual(tick2_mode_states[0]["unresolved_tension_beats"], 1)
        self.assertIn("^F", tick2_mode_states[0]["tension_origin"])
        self.assertIn(
            "tension_cap_reached",
            tick2_mode_states[1]["rejected_attempts"][0]["reason"],
        )

        self.assertEqual(len(engine._planned_composition_history), 1)
        hist = engine._planned_composition_history[0]
        self.assertEqual(hist["unresolved_tension_beats"], 0)
        self.assertEqual(hist["superposition_retries"], 1)
        self.assertEqual(hist["sound_good_verdict"], "yes")
        self.assertIn("G4/f3", hist["summary"])

    def test_superposition_max_retries_fallback_stops_cleanly(self) -> None:
        sp_calls = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "one_finger"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.30, 2: 0.20, 3: 0.10},
                    verdicts={1: "no", 2: "no", 3: "no"},
                    is_song_done=0.1,
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        setattr(cfg, "superposition_max_retries", 2)
        decisions: list[DecisionTraceEntry] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_decision=decisions.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(sp_calls["n"], 3)
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertEqual(engine._planned_composition_history[0]["superposition_retries"], 2)
        self.assertTrue(
            any(
                d.stage == "Super-Positioning"
                and d.choice == "fallback_after_retries"
                for d in decisions
            )
        )

    def test_capped_composition_context_enforces_max_beats_and_max_chars(self) -> None:
        import json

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
                        {
                            "note_name": "C2",
                            "finger": 5,
                            "hand": "LH",
                            "duration_beats": 1.0,
                        },
                        {
                            "note_name": "E4",
                            "finger": 2,
                            "hand": "RH",
                            "duration_beats": 0.5,
                        },
                    ]
                },
                lh_rhythm="quarter_on_1",
                rh_rhythm="two_eighths",
            )

        ctx = engine._get_capped_composition_context()
        self.assertEqual(ctx["total_beats_recorded"], 10)
        self.assertEqual(ctx["included_beats_count"], 6)
        self.assertTrue(ctx["truncated"])
        included_positions = [(b["measure"], b["beat"]) for b in ctx["beats"]]
        self.assertEqual(
            included_positions,
            [(1, 1), (1, 2), (1, 3), (1, 4), (3, 1), (3, 2)],
        )

        cfg_chars = AppConfig(
            audio_enabled=False,
            composition_context_max_beats=64,
            composition_context_max_chars=512,
        )
        engine_chars = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg_chars,
        )
        engine_chars._planned_composition_history = list(
            engine._planned_composition_history
        )
        ctx_chars = engine_chars._get_capped_composition_context()
        serialized = json.dumps(ctx_chars)
        self.assertLessEqual(len(serialized), 512)
        self.assertTrue(ctx_chars["truncated"])
        self.assertLess(ctx_chars["included_beats_count"], 10)

    def test_composition_continues_past_16_measures_and_ends_when_model_decides_done(self) -> None:
        measures_seen: list[int] = []
        measures_lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions,
                {"time_signature": "2/4", "musical_style": "minimalist_pulse"},
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                with measures_lock:
                    measures_seen.append(int(state["measure"]))
                play_beat = state["subdivision_index"] == 0
                mode = "one_finger" if play_beat else "rest_or_hold"
                return {
                    "lh_mode": _choice("lh_mode", mode),
                    "rh_mode": _choice("rh_mode", mode),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f3")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if keys == {"rh_f3_pitch"}:
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                done_score = (
                    0.55
                    if (
                        int(state["measure"]) >= 18
                        and (float(state["beat"]) > 1.0 or int(state["subdivision_index"]) >= 1)
                    )
                    else 0.10
                )
                return self._superposition_answers(winner=1, is_song_done=done_score)
            if keys == {"is_song_done"}:
                done_score = (
                    0.55
                    if (
                        int(state["measure"]) >= 18
                        and (float(state["beat"]) > 1.0 or int(state["subdivision_index"]) >= 1)
                    )
                    else 0.10
                )
                return {"is_song_done": _noul("is_song_done", done_score)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        self.assertEqual(engine._snapshot().bpm, 0)

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(final_snap.bpm, 124)
        self.assertIn(17, measures_seen)
        self.assertIn(18, measures_seen)
        self.assertEqual(max(measures_seen), 18)

    def test_abc_score_context_truncation_and_get_abc_score(self) -> None:
        cfg = AppConfig(
            audio_enabled=False,
            composition_context_max_beats=4,
            composition_context_max_chars=512,
        )
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg,
        )
        engine._planned_key_signature = "G major"
        engine._planned_time_signature = "4/4"
        engine._planned_bpm = 108
        for idx in range(24):
            engine._planned_abc_ticks.append(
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

        ctx = engine._get_capped_composition_context()
        self.assertEqual(ctx["total_ticks"], 24)
        self.assertEqual(ctx["total_beats"], 6)
        self.assertTrue(ctx["truncated"])
        self.assertLessEqual(len(ctx["abc"]), 512)
        self.assertEqual(ctx["max_beats"], 4)
        self.assertEqual(ctx["max_chars"], 512)

        full_abc = engine.get_abc_score()
        self.assertIn("X:1", full_abc)
        self.assertIn("K:G", full_abc)
        self.assertIn("Q:1/4=108", full_abc)
        self.assertIn("L:1/16", full_abc)
        self.assertNotIn("% ... omitted", full_abc)

    def test_linearity_of_expectation_finger_fallback_when_hand_yes_and_all_fingers_below_half(
        self,
    ) -> None:
        # Both hands choose individual_fingers, and all 5 fingers return < 0.5:
        # LH sums to 1.60 -> round=2 -> top 2 fingers (f5=0.39, f3=0.37)
        # RH sums to 1.31 -> round=1 -> top 1 finger (f2=0.46)
        lh_pitch_keys: list[str] = []
        rh_pitch_keys: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "individual_fingers"),
                    "rh_mode": _choice("rh_mode", "individual_fingers"),
                }
            lh_nouls = {
                "lh_f5_play": 0.39,
                "lh_f4_play": 0.24,
                "lh_f3_play": 0.37,
                "lh_f2_play": 0.28,
                "lh_f1_play": 0.32,
            }
            rh_nouls = {
                "rh_f1_play": 0.20,
                "rh_f2_play": 0.46,
                "rh_f3_play": 0.35,
                "rh_f4_play": 0.18,
                "rh_f5_play": 0.12,
            }
            if any(q.key in lh_nouls for q in questions):
                return {q.key: _noul(q.key, lh_nouls[q.key]) for q in questions}
            if any(q.key in rh_nouls for q in questions):
                return {q.key: _noul(q.key, rh_nouls[q.key]) for q in questions}
            if len(questions) == 1 and questions[0].key.startswith("lh_f") and questions[0].key.endswith("_pitch"):
                q = questions[0]
                lh_pitch_keys.append(q.key)
                return {q.key: _choice(q.key, "C2" if q.key == "lh_f5_pitch" else "G2")}
            if len(questions) == 1 and questions[0].key.startswith("rh_f") and questions[0].key.endswith("_pitch"):
                q = questions[0]
                rh_pitch_keys.append(q.key)
                return {q.key: _choice(q.key, "E4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(
                    questions,
                    durations="quarter",
                    actions="chord_block",
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "mf"},
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(lh_pitch_keys, ["lh_f5_pitch", "lh_f3_pitch"])
        self.assertEqual(rh_pitch_keys, ["rh_f2_pitch"])

    def test_weighted_probability_sampling_temperature_zero_vs_positive_and_top_p(
        self,
    ) -> None:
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
        setattr(cfg_det, "sampling_temperature", 0.0)
        setattr(cfg_det, "sampling_top_p", 0.90)
        engine_det = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg_det,
        )
        det_picks = {
            engine_det._select_choice(make_answers(), "pitch", valid_pitches)
            for _ in range(40)
        }
        self.assertEqual(det_picks, {"C4"})

        cfg_sample = self._fast_config()
        setattr(cfg_sample, "sampling_temperature", 1.0)
        setattr(cfg_sample, "sampling_top_p", 0.90)
        engine_sample = PianoDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=cfg_sample,
        )
        engine_sample._rng.seed(42)
        sampled_picks = [
            engine_sample._select_choice(make_answers(), "pitch", valid_pitches)
            for _ in range(100)
        ]
        self.assertIn("C4", sampled_picks)
        self.assertIn("E4", sampled_picks)
        self.assertNotIn("G4", sampled_picks)

        finger_ans = _noul("rh_f3_play", 0.40)
        self.assertEqual(engine_det._select_finger_play(finger_ans), (False, 0.40))
        bernoulli_draws = [
            engine_sample._select_finger_play(finger_ans)[0] for _ in range(100)
        ]
        self.assertIn(True, bernoulli_draws)
        self.assertIn(False, bernoulli_draws)

    def test_build_chord_pitches_dyads_triads_sevenths_inversions_and_clamping(self) -> None:
        # Dyads
        self.assertEqual(build_chord_pitches(48, "fifth", "root_position"), [48, 55])
        self.assertEqual(build_chord_pitches(48, "octave", "root_position"), [48, 60])
        self.assertEqual(build_chord_pitches(60, "major_third", "first_inversion"), [64, 72])
        self.assertEqual(build_chord_pitches(60, "minor_third", "second_inversion"), [60, 63])
        # Triads + inversions
        self.assertEqual(build_chord_pitches(60, "major", "root_position"), [60, 64, 67])
        self.assertEqual(build_chord_pitches(60, "major", "first_inversion"), [64, 67, 72])
        self.assertEqual(build_chord_pitches(60, "major", "second_inversion"), [67, 72, 76])
        self.assertEqual(build_chord_pitches(57, "minor", "root_position"), [57, 60, 64])
        self.assertEqual(build_chord_pitches(62, "diminished", "root_position"), [62, 65, 68])
        self.assertEqual(build_chord_pitches(60, "augmented", "root_position"), [60, 64, 68])
        self.assertEqual(build_chord_pitches(60, "sus2", "root_position"), [60, 62, 67])
        self.assertEqual(build_chord_pitches(60, "sus4", "root_position"), [60, 65, 67])
        # Sevenths + max_notes + clamping 21..108 + dedup
        self.assertEqual(build_chord_pitches(60, "major7", "root_position"), [60, 64, 67, 71])
        self.assertEqual(build_chord_pitches(60, "minor7", "first_inversion"), [63, 67, 70, 72])
        self.assertEqual(build_chord_pitches(55, "dominant7", "second_inversion"), [62, 65, 67, 71])
        self.assertEqual(build_chord_pitches(60, "major7", "root_position", max_notes=3), [60, 64, 67])
        self.assertEqual(build_chord_pitches(105, "major", "first_inversion"), [108])
        self.assertEqual(build_chord_pitches(10, "fifth", "root_position"), [21, 28])

    def test_chord_mode_builds_inverted_and_7th_chords_in_two_hand_calls_with_root_propagation(
        self,
    ) -> None:
        lh_detail_decisions: list[dict] = []
        rh_detail_decisions: list[dict] = []
        step3_keys_seen: set[str] = set()
        hand_call_counts = {"LH": 0, "RH": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans

            keys = {q.key for q in questions}
            if keys == {"lh_mode", "rh_mode"}:
                return {
                    "lh_mode": _choice("lh_mode", "chord"),
                    "rh_mode": _choice("rh_mode", "chord"),
                }
            if keys == {"lh_chord_root"}:
                hand_call_counts["LH"] += 1
                return {"lh_chord_root": _choice("lh_chord_root", "C3")}
            if keys == {
                "lh_chord_quality",
                "lh_chord_inversion",
                "lh_chord_style",
                "lh_chord_duration",
            }:
                hand_call_counts["LH"] += 1
                lh_detail_decisions.extend(state.get("current_tick_decisions", []))
                return {
                    "lh_chord_quality": _choice("lh_chord_quality", "major"),
                    "lh_chord_inversion": _choice("lh_chord_inversion", "first_inversion"),
                    "lh_chord_style": _choice("lh_chord_style", "chord_block"),
                    "lh_chord_duration": _choice("lh_chord_duration", "half"),
                }
            if keys == {"rh_chord_root"}:
                hand_call_counts["RH"] += 1
                return {"rh_chord_root": _choice("rh_chord_root", "G4")}
            if keys == {
                "rh_chord_quality",
                "rh_chord_inversion",
                "rh_chord_style",
                "rh_chord_duration",
            }:
                hand_call_counts["RH"] += 1
                rh_detail_decisions.extend(state.get("current_tick_decisions", []))
                return {
                    "rh_chord_quality": _choice("rh_chord_quality", "dominant7"),
                    "rh_chord_inversion": _choice("rh_chord_inversion", "root_position"),
                    "rh_chord_style": _choice("rh_chord_style", "chord_roll"),
                    "rh_chord_duration": _choice("rh_chord_duration", "quarter"),
                }
            if "sustain_pedal" in keys:
                step3_keys_seen.update(keys)
                return self._answer_step3_batch(
                    questions,
                    articulations={"lh_articulation": "tenuto", "rh_articulation": "legato"},
                    dynamics={"lh_dynamic": "mp", "rh_dynamic": "f"},
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        # Each hand took <= 2 calls total in chord mode!
        self.assertEqual(hand_call_counts, {"LH": 2, "RH": 2})

        # Root note was passed down to quality/inversion/style/duration!
        self.assertIn(
            {"decision": "lh_chord_root", "hand": "LH", "answer": "C3", "abc": "C,", "midi": 48},
            lh_detail_decisions,
        )
        self.assertIn(
            {"decision": "rh_chord_root", "hand": "RH", "answer": "G4", "abc": "G", "midi": 67},
            rh_detail_decisions,
        )

        # Step 3 skipped duration and action questions for chord mode!
        self.assertEqual(
            step3_keys_seen,
            {
                "lh_articulation",
                "lh_dynamic",
                "rh_articulation",
                "rh_dynamic",
                "sustain_pedal",
                "soft_pedal",
            },
        )

        # LH C3 major first_inversion = E3, G3, C4 mapped anatomically onto LH fingers 5, 3, 1!
        # RH G4 dominant7 root_position = G4, B4, D5, F5 mapped anatomically onto RH fingers 1, 2, 3, 5!
        playing = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertTrue(playing)
        final_play = playing[-1]
        self.assertEqual(final_play.lh_technique, "chord_block")
        self.assertEqual(final_play.rh_technique, "chord_roll")
        lh_map = {n.finger: (n.note_name, n.duration_beats) for n in final_play.active_notes if n.hand == "LH"}
        rh_map = {n.finger: (n.note_name, n.duration_beats) for n in final_play.active_notes if n.hand == "RH"}
        self.assertEqual(lh_map, {5: ("E3", 2.0), 3: ("G3", 2.0), 1: ("C4", 2.0)})
        self.assertEqual(
            rh_map,
            {1: ("G4", 1.0), 2: ("B4", 1.0), 3: ("D5", 1.0), 5: ("F5", 1.0)},
        )

    def test_chord_mode_filters_qualities_by_free_fingers_and_rolls_wide_chords(self) -> None:
        # Tick 1: RH holds 3 fingers (f1, f3, f5) for half note (2.0b), leaving 2 free fingers (f2, f4).
        # Tick 2: RH chooses chord mode with 2 free fingers -> quality criteria must ONLY have 2-note dyads!
        # Also LH chooses chord mode with octave (12 semitones) vs wide span (>12 semitones when combined with held note) -> auto-rolled!
        rh_t2_quality_keys: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])

            if keys == {"lh_mode", "rh_mode"}:
                if total_ticks == 0:
                    return {
                        "lh_mode": _choice("lh_mode", "one_finger"),
                        "rh_mode": _choice("rh_mode", "chord"),
                    }
                return {
                    "lh_mode": _choice("lh_mode", "chord"),
                    "rh_mode": _choice("rh_mode", "chord"),
                }
            if keys == {"lh_finger"}:
                return {"lh_finger": _choice("lh_finger", "f5")}
            if keys == {"lh_f5_pitch"}:
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if keys == {"lh_chord_root"}:
                return {"lh_chord_root": _choice("lh_chord_root", "G2")}
            if "lh_chord_quality" in keys:
                # LH holds C2 + strikes G2..G3 -> span 19 semitones > 12 -> marked rolled!
                return {
                    "lh_chord_quality": _choice("lh_chord_quality", "octave"),
                    "lh_chord_inversion": _choice("lh_chord_inversion", "root_position"),
                    "lh_chord_style": _choice("lh_chord_style", "chord_block"),
                    "lh_chord_duration": _choice("lh_chord_duration", "quarter"),
                }
            if keys == {"rh_chord_root"}:
                return {"rh_chord_root": _choice("rh_chord_root", "C4" if total_ticks == 0 else "D4")}
            if "rh_chord_quality" in keys:
                if total_ticks == 1:
                    q_qual = next(q for q in questions if q.key == "rh_chord_quality")
                    rh_t2_quality_keys.update(q_qual.criteria.keys())
                    return {
                        "rh_chord_quality": _choice("rh_chord_quality", "fifth"),
                        "rh_chord_inversion": _choice("rh_chord_inversion", "root_position"),
                        "rh_chord_style": _choice("rh_chord_style", "chord_block"),
                        "rh_chord_duration": _choice("rh_chord_duration", "quarter"),
                    }
                return {
                    "rh_chord_quality": _choice("rh_chord_quality", "major"),
                    "rh_chord_inversion": _choice("rh_chord_inversion", "root_position"),
                    "rh_chord_style": _choice("rh_chord_style", "chord_block"),
                    "rh_chord_duration": _choice("rh_chord_duration", "half"),
                }
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="half")
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 1 else 0.1
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(
            rh_t2_quality_keys,
            {"fifth", "octave", "major_third", "minor_third"},
        )
        t2_lh_roll = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.subdivision_label == "1e"
            and s.lh_technique == "chord_roll"
        ]
        self.assertTrue(t2_lh_roll)

    def test_parallel_hands_concurrent_execution_is_faster_than_sequential(self) -> None:
        def make_resolver(delay_sec: float):
            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
                setup_ans = self._answer_setup_if_applicable(questions)
                if setup_ans is not None:
                    return setup_ans
                keys = {q.key for q in questions}
                if keys == {"lh_mode", "rh_mode"}:
                    return {
                        "lh_mode": _choice("lh_mode", "chord"),
                        "rh_mode": _choice("rh_mode", "chord"),
                    }
                if keys == {"lh_chord_root"}:
                    time.sleep(delay_sec)
                    return {"lh_chord_root": _choice("lh_chord_root", "C3")}
                if keys == {"rh_chord_root"}:
                    time.sleep(delay_sec)
                    return {"rh_chord_root": _choice("rh_chord_root", "C4")}
                if "lh_chord_quality" in keys:
                    time.sleep(delay_sec)
                    return {
                        "lh_chord_quality": _choice("lh_chord_quality", "major"),
                        "lh_chord_inversion": _choice("lh_chord_inversion", "root_position"),
                        "lh_chord_style": _choice("lh_chord_style", "chord_block"),
                        "lh_chord_duration": _choice("lh_chord_duration", "quarter"),
                    }
                if "rh_chord_quality" in keys:
                    time.sleep(delay_sec)
                    return {
                        "rh_chord_quality": _choice("rh_chord_quality", "major"),
                        "rh_chord_inversion": _choice("rh_chord_inversion", "root_position"),
                        "rh_chord_style": _choice("rh_chord_style", "chord_block"),
                        "rh_chord_duration": _choice("rh_chord_duration", "quarter"),
                    }
                if "sustain_pedal" in keys:
                    return self._answer_step3_batch(questions)
                if "superposition_choice" in keys:
                    return self._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            return resolver

        delay = 0.08
        cfg_seq = self._fast_config()
        cfg_seq.parallel_hands = False
        cfg_seq.speculative_prefetch = False
        t0 = time.monotonic()
        snap_seq = PianoDecisionEngine(
            client=FakeDecisionClient(make_resolver(delay)), config=cfg_seq
        ).run_sync(max_steps=1)
        seq_elapsed = time.monotonic() - t0
        self.assertEqual(snap_seq.status, "done")

        cfg_par = self._fast_config()
        cfg_par.parallel_hands = True
        cfg_par.speculative_prefetch = False
        t1 = time.monotonic()
        snap_par = PianoDecisionEngine(
            client=FakeDecisionClient(make_resolver(delay)), config=cfg_par
        ).run_sync(max_steps=1)
        par_elapsed = time.monotonic() - t1
        self.assertEqual(snap_par.status, "done")

        # Sequential does 4 * 0.08s = 0.32s; parallel does 2 * 0.08s = 0.16s!
        self.assertGreaterEqual(seq_elapsed, 0.30)
        self.assertLess(par_elapsed, seq_elapsed * 0.75)

    def test_speculative_prefetch_reuses_tick_t_plus_1_call1_when_candidate_1_wins(self) -> None:
        mode_calls: list[int] = []
        mode_threads: list[str] = []
        sp_entered = threading.Event()
        spec_started = threading.Event()
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            if keys == {"lh_mode", "rh_mode"}:
                with lock:
                    mode_calls.append(total_ticks)
                    mode_threads.append(threading.current_thread().name)
                if total_ticks == 1:
                    spec_started.set()
                    self.assertTrue(
                        sp_entered.wait(timeout=1.0),
                        "Speculative Tick 2 Call 1 did not run concurrently with Tick 1 Super-Positioning",
                    )
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f1")}
            if keys == {"rh_f1_pitch"}:
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "C4" if total_ticks == 0 else "D4")}
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                if total_ticks == 0:
                    sp_entered.set()
                    self.assertTrue(
                        spec_started.wait(timeout=1.0),
                        "Speculative prefetch was not submitted before Tick 1 Super-Positioning",
                    )
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if total_ticks >= 1 else 0.1
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = True
        engine = PianoDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=2)
        self.assertEqual(final_snap.status, "done")

        # Tick 1's Call 1 ran once (total_ticks=0) and Tick 2's Call 1 ran ONCE (prefetched concurrently on piano-decider thread)!
        self.assertEqual(mode_calls, [0, 1])
        self.assertIn("piano-decider", mode_threads[1])

    def test_speculative_prefetch_discards_when_candidate_2_wins_or_attempt_rejects(self) -> None:
        # Tick 1 (total_ticks=0): Attempt 1 rejects (sound_good=no) -> speculative prefetch #1 MUST be cancelled/discarded!
        # Tick 1 Attempt 2: Candidate 2 wins (E4 over C4) -> speculative prefetch #2 (projected for C4) MUST be cancelled/discarded!
        # Tick 2 (total_ticks=1): MUST issue a fresh Call 1 seeing E4 in ABC (NOT stale C4)!
        spec_cancel_events: list[threading.Event] = []
        tick2_abc_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, cancel_event):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            total_ticks = int(state["composition_so_far"]["total_ticks"])
            if keys == {"lh_mode", "rh_mode"}:
                if total_ticks == 1:
                    if threading.current_thread().name.startswith("piano-decider"):
                        if cancel_event is not None:
                            spec_cancel_events.append(cancel_event)
                    else:
                        tick2_abc_seen.append(str(state["composition_played_so_far"]))
                return {
                    "lh_mode": _choice("lh_mode", "rest_or_hold"),
                    "rh_mode": _choice("rh_mode", "one_finger"),
                }
            if keys == {"rh_finger"}:
                return {"rh_finger": _choice("rh_finger", "f1")}
            if keys == {"rh_f1_pitch"}:
                return {
                    "rh_f1_pitch": DecisionAnswer(
                        key="rh_f1_pitch",
                        qtype="choice",
                        choice="C4",
                        probabilities={"C4": 0.55, "E4": 0.35, "G4": 0.10},
                        confidence=0.55,
                    )
                }
            if "sustain_pedal" in keys:
                return self._answer_step3_batch(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                if total_ticks == 0 and not state.get("rejected_attempts"):
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.4, 2: 0.3, 3: 0.2},
                        verdicts={1: "no", 2: "no", 3: "no"},
                        is_song_done=0.1,
                    )
                if total_ticks == 0:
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
        final_snap = engine.run_sync(max_steps=2)
        self.assertEqual(final_snap.status, "done")

        # Both speculative futures (from rejected Attempt 1 AND from Candidate-1-losing Attempt 2) were cancelled!
        self.assertGreaterEqual(len(spec_cancel_events), 1)
        self.assertTrue(all(ev.is_set() for ev in spec_cancel_events))
        # Tick 2's fresh Call 1 saw the real committed E4, not Candidate 1's C4!
        self.assertEqual(len(tick2_abc_seen), 1)
        self.assertIn("E", tick2_abc_seen[0])


if __name__ == "__main__":
    unittest.main()
