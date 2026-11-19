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
from piano_demo.decision_tree import PianoDecisionEngine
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
        return ans

    @classmethod
    def _answer_setup_if_applicable(
        cls,
        q: DecisionQuestion,
        overrides: dict[str, str] | None = None,
    ) -> dict[str, DecisionAnswer] | None:
        setup_map = cls._setup_defaults(overrides)
        if q.key in setup_map:
            return {q.key: _choice(q.key, setup_map[q.key])}
        return None

    def test_setup_passes_each_prior_answer_to_next_question(self) -> None:
        setup_calls: list[tuple[str, dict, list[str]]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            if len(questions) == 1 and questions[0].key in self._setup_defaults():
                q = questions[0]
                setup_calls.append(
                    (
                        q.key,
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
                return self._answer_setup_if_applicable(
                    q,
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
            q = questions[0]
            if q.key == "lh_play":
                return {"lh_play": _noul("lh_play", 0.1)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.9)}
            if q.key == "rh_f1_play":
                return {"rh_f1_play": _noul("rh_f1_play", 0.9)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.1)}
            if q.key == "rh_f1_pitch":
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "D4")}
            if q.key == "rh_f1_duration":
                return {"rh_f1_duration": _choice("rh_f1_duration", "quarter")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if any(x.key == "superposition_choice" for x in questions):
                return self._superposition_answers(winner=1)
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected question: {[x.key for x in questions]}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            [k for k, _, _ in setup_calls],
            [
                "key_signature",
                "musical_style",
                "time_signature",
                "tempo_bpm",
                "rh_clef",
                "lh_clef",
                "pickup_measure",
                "opening_dynamic",
            ],
        )
        # Step 1 (key_signature): empty prior setup_decisions_so_far
        self.assertEqual(setup_calls[0][1], {})
        # Step 4 (tempo_bpm): sees key_signature, musical_style, and time_signature
        self.assertEqual(
            setup_calls[3][1],
            {
                "key_signature": "D minor",
                "musical_style": "romantic_expressive",
                "time_signature": "3/4",
            },
        )
        self.assertEqual(setup_calls[3][2][:3], ["D minor", "romantic_expressive", "3/4"])
        # Step 6 (lh_clef): sees rh_clef (plus all earlier setup choices)
        self.assertEqual(setup_calls[5][1]["rh_clef"], "Treble")
        self.assertEqual(setup_calls[5][1]["tempo_bpm"], 108)
        # Step 8 (opening_dynamic): sees all 7 prior setup choices including lh_clef and pickup_measure
        self.assertEqual(
            setup_calls[7][1],
            {
                "key_signature": "D minor",
                "musical_style": "romantic_expressive",
                "time_signature": "3/4",
                "tempo_bpm": 108,
                "rh_clef": "Treble",
                "lh_clef": "Treble",
                "pickup_measure": "pickup_anacrusis",
            },
        )

    def test_sequential_finger_descent_passes_prior_finger_notes_and_durations_to_next_finger(
        self,
    ) -> None:
        observed_states: list[tuple[str, dict]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans

            keys = [q.key for q in questions]
            # Every non-Super-Positioning step must be a single sequential question!
            if "superposition_choice" not in keys:
                self.assertEqual(len(questions), 1, f"Expected single question, got {keys}")
            q = questions[0]
            observed_states.append(
                (
                    q.key if "superposition_choice" not in keys else "superposition",
                    {
                        "composition_played_so_far": state["composition_played_so_far"],
                        "current_tick_decisions": list(
                            state.get("current_tick_decisions", [])
                        ),
                        "proposed_tick_summary": state.get("proposed_tick_summary", ""),
                    },
                )
            )

            if q.key == "lh_play":
                return {"lh_play": _noul("lh_play", 0.92)}
            if q.key == "lh_f5_play":
                return {"lh_f5_play": _noul("lh_f5_play", 0.90)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if q.key == "lh_f5_duration":
                return {"lh_f5_duration": _choice("lh_f5_duration", "half")}
            if q.key == "lh_f4_play":
                return {"lh_f4_play": _noul("lh_f4_play", 0.10)}
            if q.key == "lh_f3_play":
                return {"lh_f3_play": _noul("lh_f3_play", 0.85)}
            if q.key == "lh_f3_pitch":
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "G2")}
            if q.key == "lh_f3_duration":
                return {"lh_f3_duration": _choice("lh_f3_duration", "quarter")}
            if q.key in ("lh_f2_play", "lh_f1_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_action":
                self.assertEqual(q.instructions, "How should the left hand play these notes?")
                self.assertEqual(set(q.criteria.keys()), {"chord_block", "chord_roll"})
                return {"lh_action": _choice("lh_action", "chord_block")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "tenuto")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}

            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.95)}
            if q.key == "rh_f1_play":
                return {"rh_f1_play": _noul("rh_f1_play", 0.90)}
            if q.key == "rh_f1_pitch":
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "E4")}
            if q.key == "rh_f1_duration":
                return {"rh_f1_duration": _choice("rh_f1_duration", "eighth")}
            if q.key == "rh_f2_play":
                return {"rh_f2_play": _noul("rh_f2_play", 0.88)}
            if q.key == "rh_f2_pitch":
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "G4")}
            if q.key == "rh_f2_duration":
                return {"rh_f2_duration": _choice("rh_f2_duration", "quarter")}
            if q.key in ("rh_f3_play", "rh_f4_play", "rh_f5_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "rh_action":
                self.assertEqual(q.instructions, "How should the right hand play these notes?")
                self.assertEqual(set(q.criteria.keys()), {"chord_block", "chord_roll"})
                return {"rh_action": _choice("rh_action", "chord_roll")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "f")}

            if q.key == "sustain_pedal":
                return {"sustain_pedal": _choice("sustain_pedal", "down")}
            if q.key == "soft_pedal":
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected question batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        by_key = dict(observed_states)

        # 1. lh_f3_pitch sees lh_f5's exact pitch (C2 / ABC C,,) and duration (half / ABC C,,8) in current_tick_decisions!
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
        self.assertIn(
            {
                "decision": "lh_f5_duration",
                "hand": "LH",
                "finger": 5,
                "answer": "half",
                "duration_beats": 2.0,
                "abc_units": 8,
                "abc": "C,,8",
            },
            lh_f3_pitch_decs,
        )

        # 2. rh_play sees EVERY Left Hand decision!
        rh_play_keys = [d["decision"] for d in by_key["rh_play"]["current_tick_decisions"]]
        self.assertEqual(
            rh_play_keys,
            [
                "lh_play",
                "lh_f5_play",
                "lh_f5_pitch",
                "lh_f5_duration",
                "lh_f4_play",
                "lh_f3_play",
                "lh_f3_pitch",
                "lh_f3_duration",
                "lh_f2_play",
                "lh_f1_play",
                "lh_action",
                "lh_articulation",
                "lh_dynamic",
            ],
        )

        # 3. rh_f2_pitch sees rh_f1's exact pitch (E4 / ABC E) and duration (eighth / ABC E2) AND all LH notes!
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
        self.assertIn(
            {
                "decision": "rh_f1_duration",
                "hand": "RH",
                "finger": 1,
                "answer": "eighth",
                "duration_beats": 0.5,
                "abc_units": 2,
                "abc": "E2",
            },
            rh_f2_pitch_decs,
        )

        # 4. sustain_pedal sees all LH & RH decisions; soft_pedal sees sustain_pedal!
        sustain_decs = [d["decision"] for d in by_key["sustain_pedal"]["current_tick_decisions"]]
        self.assertIn("lh_dynamic", sustain_decs)
        self.assertIn("rh_dynamic", sustain_decs)
        soft_decs = by_key["soft_pedal"]["current_tick_decisions"]
        self.assertEqual(soft_decs[-1], {"decision": "sustain_pedal", "answer": "down"})

        # 5. Super-Positioning sees complete current_tick_decisions + ABC candidate snippet!
        sp_decs = [d["decision"] for d in by_key["superposition"]["current_tick_decisions"]]
        self.assertEqual(sp_decs[-1], "soft_pedal")
        sp_summary = by_key["superposition"]["proposed_tick_summary"]
        self.assertIn("V:1(RH):", sp_summary)
        self.assertIn("V:2(LH):", sp_summary)
        self.assertIn("Ped.", sp_summary)

        # 6. is_song_done runs AFTER tick commit and sees the committed tick in standard ABC 2.1!
        done_comp = by_key["is_song_done"]["composition_played_so_far"]
        self.assertIn("X:1", done_comp)
        self.assertIn("L:1/16", done_comp)
        self.assertIn("K:C", done_comp)
        self.assertIn('V:1 clef=treble name="RH"', done_comp)
        self.assertIn('V:2 clef=bass name="LH"', done_comp)
        self.assertIn("[V:1]", done_comp)
        self.assertIn("[V:2]", done_comp)
        self.assertEqual(engine.get_abc_score(), done_comp)

    def test_full_lifecycle_setup_pickup_16th_ticks_rest_and_done(self) -> None:
        # Setup: G major, 4/4, 124 BPM, RH Treble, LH Bass, pickup_anacrusis, opening_dynamic=mf
        # Tick 1 (M0 4): RH f1 plays C4 quarter (1.0b -> holds across 4, 4e, 4&, 4a)
        # Ticks 2..4 (M0 4e, 4&, 4a): both hands say No (hold)
        # Tick 5 (M1 1): LH f5 C3 dotted_eighth (0.75b), RH f2 E4 eighth (0.5b), sustain+soft down
        # Tick 6 (M1 1e): both hands say No (hold)
        # Tick 7 (M1 1&): RH f4 G4 eighth (0.5b) while LH C3 still held & RH E4 pedal-sustained!
        # Tick 8 (M1 1a): both hands say No (hold)
        # Tick 9 (M1 2): both hands say No, sustain_pedal=up (damps pedal-sustained notes), then M1 2a is_song_done=0.95
        tick_idx = {"n": 0}
        setup_keys_seen: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            self.assertIn("composition_so_far", state)
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0],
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
                if ans is not None:
                    setup_keys_seen.add(questions[0].key)
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                self.assertIn("superposition_candidates", state)
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                self.assertIn("lh_fingers_state", state)
                self.assertIn("rh_fingers_state", state)
                self.assertIn("subdivision_index", state)
                self.assertIn("subdivision_label", state)
                return {"lh_play": _noul("lh_play", 0.9 if tick_idx["n"] == 5 else 0.05)}
            if q.key == "lh_f5_play":
                return {"lh_f5_play": _noul("lh_f5_play", 0.9)}
            if q.key.startswith("lh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "lh_f5_duration":
                return {"lh_f5_duration": _choice("lh_f5_duration", "dotted_eighth")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "tenuto")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "f")}

            if q.key == "rh_play":
                if tick_idx["n"] in (1, 5, 7):
                    return {"rh_play": _noul("rh_play", 0.9)}
                return {"rh_play": _noul("rh_play", 0.05)}
            if q.key == "rh_f1_play":
                return {"rh_f1_play": _noul("rh_f1_play", 0.9 if tick_idx["n"] == 1 else 0.05)}
            if q.key == "rh_f2_play":
                return {"rh_f2_play": _noul("rh_f2_play", 0.9 if tick_idx["n"] == 5 else 0.05)}
            if q.key == "rh_f4_play":
                return {"rh_f4_play": _noul("rh_f4_play", 0.9 if tick_idx["n"] == 7 else 0.05)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "rh_f1_pitch":
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "C4")}
            if q.key == "rh_f1_duration":
                return {"rh_f1_duration": _choice("rh_f1_duration", "quarter")}
            if q.key == "rh_f2_pitch":
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "E4")}
            if q.key == "rh_f2_duration":
                return {"rh_f2_duration": _choice("rh_f2_duration", "eighth")}
            if q.key == "rh_f4_pitch":
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "G4")}
            if q.key == "rh_f4_duration":
                return {"rh_f4_duration": _choice("rh_f4_duration", "eighth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}

            if q.key == "sustain_pedal":
                if tick_idx["n"] in (5, 6, 7, 8):
                    return {"sustain_pedal": _choice("sustain_pedal", "down")}
                return {"sustain_pedal": _choice("sustain_pedal", "up")}
            if q.key == "soft_pedal":
                if tick_idx["n"] in (5, 6, 7, 8):
                    return {"soft_pedal": _choice("soft_pedal", "down")}
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if q.key == "is_song_done":
                self.assertEqual(q.qtype, "noul")
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 12 else 0.1)}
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
        # Tick 1: both lh_play (0.20) and rh_play (0.40) say No -> First-Sound Guard picks RH and plays!
        # Tick 2..4 (1e, 1&, 1a): both say No -> allowed to hold/rest!
        tick_idx = {"n": 0}
        tick_strikes: list[bool] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                return {"lh_play": _noul("lh_play", 0.20)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.40)}
            if q.key == "rh_f3_play":
                return {"rh_f3_play": _noul("rh_f3_play", 0.85)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key == "rh_f3_duration":
                return {"rh_f3_duration": _choice("rh_f3_duration", "sixteenth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mp")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 4 else 0.1)}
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

    def test_clef_pitch_selection_treble_lh_and_bass_rh(self) -> None:
        pitch_criteria_seen: dict[str, dict] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0],
                    {
                        "key_signature": "F major",
                        "time_signature": "3/4",
                        "musical_style": "romantic_expressive",
                        "rh_clef": "Bass",
                        "lh_clef": "Treble",
                        "opening_dynamic": "f",
                    },
                )
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key in ("lh_play", "rh_play", "lh_f3_play", "rh_f2_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f3_pitch":
                pitch_criteria_seen[q.key] = dict(q.criteria)
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "G5")}
            if q.key == "rh_f2_pitch":
                pitch_criteria_seen[q.key] = dict(q.criteria)
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "G2")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "eighth")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "f")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
        rh_play_questions_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0], {"musical_style": "romantic_expressive"}
                )
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key in ("lh_play", "lh_f5_play", "lh_f1_play", "rh_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                rh_play_questions_seen.append(q.key)
                return {q.key: _noul(q.key, 0.05)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if q.key == "lh_f1_pitch":
                return {"lh_f1_pitch": _choice("lh_f1_pitch", "C4")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "eighth")}
            if q.key == "lh_action":
                return {"lh_action": _choice("lh_action", "chord_block")}
            if q.key == "hand_span_adaptation":
                span_triggered["called"] = True
                span_triggered["instruction"] = q.instructions
                return {"hand_span_adaptation": _choice("hand_span_adaptation", "borrow_other_hand")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key.endswith("_dynamic"):
                return {q.key: _choice(q.key, "f")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
        # Borrowed C4 took RH f1, so Step 2 RH excluded rh_f1_play and only asked f2, f4, f5 (plus f3)!
        self.assertNotIn("rh_f1_play", rh_play_questions_seen)
        self.assertEqual(
            rh_play_questions_seen,
            ["rh_f2_play", "rh_f4_play", "rh_f5_play"],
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
        # Tick 1 (M1 1): LH f5 plays C3 (half = 2.0b); RH f1 plays E4 (dotted_eighth = 0.75b = 3 ticks), sustain up.
        # On 1, 1e, 1&: both C3 and E4 are held!
        # After 1& (0.75b elapsed), E4 lifts on 1a while C3 stays held (remaining=1.25b) and RH f3 strikes G4 (sixteenth)!
        # Tick 5 (M1 2): LH f5 still holding C3 (1.0b) so lh_f5_play is omitted; RH f4 plays A4 (sixteenth) with sustain=down.
        tick_idx = {"n": 0}
        m1_b2_lh_state: dict[str, str] = {}
        m1_b2_lh_finger_qs: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                if tick_idx["n"] == 5:
                    m1_b2_lh_state.update(state["lh_fingers_state"])
                    self.assertEqual(state["lh_free_fingers"], 4)
                    self.assertEqual(state["rh_free_fingers"], 5)
                return {"lh_play": _noul("lh_play", 0.9 if tick_idx["n"] == 1 else 0.05)}
            if q.key.startswith("lh_f") and q.key.endswith("_play"):
                if tick_idx["n"] == 5:
                    m1_b2_lh_finger_qs.append(q.key)
                if q.key == "lh_f5_play" and tick_idx["n"] == 1:
                    return {q.key: _noul(q.key, 0.9)}
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "lh_f5_duration":
                return {"lh_f5_duration": _choice("lh_f5_duration", "half")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "tenuto")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}

            if q.key == "rh_play":
                if tick_idx["n"] in (1, 4, 5):
                    return {"rh_play": _noul("rh_play", 0.9)}
                return {"rh_play": _noul("rh_play", 0.05)}
            if q.key == "rh_f1_play" and tick_idx["n"] == 1:
                return {"rh_f1_play": _noul("rh_f1_play", 0.9)}
            if q.key == "rh_f3_play" and tick_idx["n"] == 4:
                return {"rh_f3_play": _noul("rh_f3_play", 0.9)}
            if q.key == "rh_f4_play" and tick_idx["n"] == 5:
                return {"rh_f4_play": _noul("rh_f4_play", 0.9)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "rh_f1_pitch":
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "E4")}
            if q.key == "rh_f1_duration":
                return {"rh_f1_duration": _choice("rh_f1_duration", "dotted_eighth")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "G4")}
            if q.key == "rh_f3_duration":
                return {"rh_f3_duration": _choice("rh_f3_duration", "sixteenth")}
            if q.key == "rh_f4_pitch":
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "A4")}
            if q.key == "rh_f4_duration":
                return {"rh_f4_duration": _choice("rh_f4_duration", "sixteenth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}

            if q.key == "sustain_pedal":
                return {"sustain_pedal": _choice("sustain_pedal", "down" if tick_idx["n"] >= 5 else "up")}
            if q.key == "soft_pedal":
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 5 else 0.1)}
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
        # Beat 1 (ticks 1..4): LH holds C2/C3 (half=2.0b), RH walks f1=C4 (half=2.0b), f2=D4, f3=E4, f5=G4 (sixteenths)
        # Beat 2 (ticks 5..8): syncopated strikes on 2e (F4) and 2a (A4) while C2, C3, C4 stay held!
        # Also verify held fingers (LH f5, f1; RH f1) are NOT asked *_play on Beat 2!
        tick_idx = {"n": 0}
        tick6_qs: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0], {"musical_style": "minimalist_pulse"}
                )
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                return {"lh_play": _noul("lh_play", 0.9 if tick_idx["n"] == 1 else 0.05)}
            if q.key in ("lh_f5_play", "lh_f1_play") and tick_idx["n"] == 1:
                return {q.key: _noul(q.key, 0.9)}
            if q.key.startswith("lh_f") and q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C2")}
            if q.key == "lh_f1_pitch":
                return {"lh_f1_pitch": _choice("lh_f1_pitch", "C3")}
            if q.key in ("lh_f5_duration", "lh_f1_duration"):
                return {q.key: _choice(q.key, "half")}
            if q.key == "lh_action":
                return {"lh_action": _choice("lh_action", "chord_block")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "tenuto")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}

            if q.key == "rh_play":
                if tick_idx["n"] in (1, 2, 3, 4, 6, 8):
                    return {"rh_play": _noul("rh_play", 0.9)}
                return {"rh_play": _noul("rh_play", 0.05)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                if tick_idx["n"] == 6:
                    tick6_qs.append(q.key)
                target = {1: "rh_f1_play", 2: "rh_f2_play", 3: "rh_f3_play", 4: "rh_f5_play", 6: "rh_f2_play", 8: "rh_f4_play"}.get(tick_idx["n"])
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key == "rh_f1_pitch":
                return {"rh_f1_pitch": _choice("rh_f1_pitch", "C4")}
            if q.key == "rh_f1_duration":
                return {"rh_f1_duration": _choice("rh_f1_duration", "half")}
            if q.key == "rh_f2_pitch":
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "D4" if tick_idx["n"] == 2 else "F4")}
            if q.key == "rh_f2_duration":
                return {"rh_f2_duration": _choice("rh_f2_duration", "sixteenth" if tick_idx["n"] == 2 else "eighth")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key == "rh_f5_pitch":
                return {"rh_f5_pitch": _choice("rh_f5_pitch", "G4")}
            if q.key == "rh_f4_pitch":
                return {"rh_f4_pitch": _choice("rh_f4_pitch", "A4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "sixteenth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "accent" if tick_idx["n"] >= 6 else "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "f" if tick_idx["n"] >= 6 else "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 8 else 0.1)}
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

        # Held RH f1 was omitted from rh_f*_play on tick 6!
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
        tick_idx = {"n": 0}
        strike_times: list[float] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0],
                    {"tempo_bpm": "124", "musical_style": "minimalist_pulse"},
                )
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                if tick_idx["n"] <= 4:
                    time.sleep(0.002)
                else:
                    time.sleep(0.28)
                return {"lh_play": _noul("lh_play", 0.05)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.9)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                target = {1: "rh_f1_play", 2: "rh_f2_play", 3: "rh_f3_play", 4: "rh_f5_play"}.get(
                    tick_idx["n"], "rh_f2_play"
                )
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key.endswith("_pitch"):
                pitch_by_tick = {1: "C4", 2: "D4", 3: "E4", 4: "F4"}
                return {q.key: _choice(q.key, pitch_by_tick.get(tick_idx["n"], "G4"))}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "sixteenth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "staccato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mp")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 5 else 0.1)}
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
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0], {"tempo_bpm": "72"})
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key == "lh_play":
                return {"lh_play": _noul("lh_play", 0.05)}
            if q.key in ("rh_play", "rh_f2_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "rh_f2_pitch":
                return {"rh_f2_pitch": _choice("rh_f2_pitch", "C4")}
            if q.key == "rh_f2_duration":
                return {"rh_f2_duration": _choice("rh_f2_duration", "whole")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key == "sustain_pedal":
                return {"sustain_pedal": _choice("sustain_pedal", "down")}
            if q.key == "soft_pedal":
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.0)}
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

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            for q in questions:
                all_instructions.append(q.instructions)
            if len(questions) == 1:
                if questions[0].key == "key_signature":
                    self.assertGreaterEqual(len(questions[0].criteria), 24)
                ans = self._answer_setup_if_applicable(
                    questions[0], {"opening_dynamic": "mf"}
                )
                if ans is not None:
                    return ans

            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)

            q = questions[0]
            if q.key in ("lh_play", "lh_f5_play", "lh_f1_play", "rh_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key in ("lh_f5_pitch", "lh_f1_pitch"):
                pitch_instructions[q.key] = q.instructions
                # Force duplicate C2 for both LH fingers -> harmonious +7 (G2) fallback!
                return {q.key: _choice(q.key, "C2")}
            if q.key == "rh_f3_pitch":
                pitch_instructions[q.key] = q.instructions
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key.endswith("_duration"):
                duration_instructions[q.key] = q.instructions
                return {q.key: _choice(q.key, "eighth")}
            if q.key == "lh_action":
                return {"lh_action": _choice("lh_action", "chord_block")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "f")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0], {"opening_dynamic": "mf"}
                )
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key in (
                "lh_play",
                "lh_f5_play",
                "lh_f3_play",
                "lh_f1_play",
                "rh_play",
                "rh_f1_play",
                "rh_f3_play",
                "rh_f5_play",
            ):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            pitches = {
                "lh_f5_pitch": "C2",
                "lh_f3_pitch": "G2",
                "lh_f1_pitch": "C3",
                "rh_f1_pitch": "E4",
                "rh_f3_pitch": "G4",
                "rh_f5_pitch": "C5",
            }
            if q.key in pitches:
                return {q.key: _choice(q.key, pitches[q.key])}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key in ("lh_action", "rh_action"):
                return {q.key: _choice(q.key, "chord_block")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "tenuto")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "f")}
            if q.key == "sustain_pedal":
                return {"sustain_pedal": _choice("sustain_pedal", "down")}
            if q.key == "soft_pedal":
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0],
                    {
                        "key_signature": "Eb major",
                        "tempo_bpm": "96",
                        "musical_style": "romantic_expressive",
                    },
                )
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key == "hand_span_adaptation":
                hand_span_called["n"] += 1
            if q.key in (
                "lh_play",
                "lh_f5_play",
                "lh_f3_play",
                "lh_f1_play",
                "rh_play",
                "rh_f1_play",
                "rh_f3_play",
                "rh_f5_play",
            ):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            pitches = {
                "lh_f5_pitch": "C2",
                "lh_f3_pitch": "G2",
                "lh_f1_pitch": "C3",
                "rh_f1_pitch": "Eb4",
                "rh_f3_pitch": "G4",
                "rh_f5_pitch": "C5",
            }
            if q.key in pitches:
                return {q.key: _choice(q.key, pitches[q.key])}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key in ("lh_action", "rh_action"):
                return {q.key: _choice(q.key, "chord_roll")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mf")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "f")}
            if q.key == "sustain_pedal":
                return {"sustain_pedal": _choice("sustain_pedal", "down")}
            if q.key == "soft_pedal":
                return {"soft_pedal": _choice("soft_pedal", "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
        # Already rolled in Step 1/2 -> Hand-Span Gate is NOT called!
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
        tick_idx = {"n": 0}
        rh_fingers_played: list[list[int]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                return {"lh_play": _noul("lh_play", 0.05)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.9)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                self.assertEqual(q.qtype, "noul")
                self.assertEqual(q.criteria, {"true": "Yes", "false": "No"})
                active = {
                    1: {"rh_f1_play", "rh_f3_play", "rh_f5_play"},
                    2: {"rh_f1_play"},
                    3: {"rh_f3_play"},
                    4: {"rh_f4_play"},
                }[tick_idx["n"]]
                return {q.key: _noul(q.key, 0.9 if q.key in active else 0.05)}
            if q.key == "rh_action":
                self.assertEqual(set(q.criteria.keys()), {"chord_block", "chord_roll"})
                self.assertEqual(tick_idx["n"], 1)
                return {"rh_action": _choice("rh_action", "chord_block")}
            if q.key.endswith("_pitch"):
                finger = int(q.key.split("_")[1][1:])
                if tick_idx["n"] == 1:
                    if not rh_fingers_played or len(rh_fingers_played[-1]) == 3:
                        rh_fingers_played.append([])
                    rh_fingers_played[-1].append(finger)
                else:
                    rh_fingers_played.append([finger])
                pitches = {
                    (1, 1): "C4",
                    (1, 3): "E4",
                    (1, 5): "G4",
                    (2, 1): "D4",
                    (3, 3): "E4",
                    (4, 4): "F4",
                }
                return {q.key: _choice(q.key, pitches[(tick_idx["n"], finger)])}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "sixteenth")}
            if q.key == "rh_articulation":
                return {"rh_articulation": _choice("rh_articulation", "legato")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mp")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 4 else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(rh_fingers_played, [[1, 3, 5], [1], [3], [4]])

    def test_anatomical_finger_pitch_alignment_preserves_durations(self) -> None:
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0], {"key_signature": "A minor"}
                )
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key in (
                "lh_play",
                "lh_f5_play",
                "lh_f3_play",
                "lh_f1_play",
                "rh_play",
                "rh_f2_play",
                "rh_f4_play",
            ):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            pitches = {
                "lh_f5_pitch": "C3",
                "lh_f3_pitch": "C2",
                "lh_f1_pitch": "G2",
                "rh_f2_pitch": "B4",
                "rh_f4_pitch": "Ab4",
            }
            durs = {
                "lh_f5_duration": "half",
                "lh_f3_duration": "eighth",
                "lh_f1_duration": "eighth",
                "rh_f2_duration": "quarter",
                "rh_f4_duration": "eighth",
            }
            if q.key in pitches:
                return {q.key: _choice(q.key, pitches[q.key])}
            if q.key in durs:
                return {q.key: _choice(q.key, durs[q.key])}
            if q.key in ("lh_action", "rh_action"):
                return {q.key: _choice(q.key, "chord_block")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key.endswith("_dynamic"):
                return {q.key: _choice(q.key, "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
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
        # Tick 1: LH f2 ("C3":0.50, "E3":0.35, "G3":0.15) and RH f1 ("C4":0.45, "E4":0.35, "G4":0.20)
        # Candidate 2 wins (0.94) -> collapses to ("E3", "E4")!
        # Tick 2: Candidate 2 and 3 tie at 0.88 -> tie-broken by superposition_choice="candidate_3" -> ("A2", "C5")!
        tick_idx = {"n": 0}
        sp_states_seen: list[dict] = []
        sp_questions_seen: list[list[DecisionQuestion]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_states_seen.append(dict(state))
                sp_questions_seen.append(list(questions))
                if tick_idx["n"] == 1:
                    return self._superposition_answers(
                        winner=2,
                        scores={1: 0.35, 2: 0.94, 3: 0.60},
                    )
                return self._superposition_answers(
                    winner=3,
                    scores={1: 0.40, 2: 0.88, 3: 0.88},
                )

            q = questions[0]
            if q.key == "lh_play":
                tick_idx["n"] += 1
                return {"lh_play": _noul("lh_play", 0.9)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.9)}
            if q.key.startswith("lh_f") and q.key.endswith("_play"):
                target = "lh_f2_play" if tick_idx["n"] == 1 else "lh_f4_play"
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                target = "rh_f1_play" if tick_idx["n"] == 1 else "rh_f5_play"
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key == "lh_f2_pitch":
                return {
                    "lh_f2_pitch": DecisionAnswer(
                        key="lh_f2_pitch",
                        qtype="choice",
                        choice="C3",
                        probabilities={"C3": 0.50, "E3": 0.35, "G3": 0.15},
                        confidence=0.50,
                    )
                }
            if q.key == "rh_f1_pitch":
                return {
                    "rh_f1_pitch": DecisionAnswer(
                        key="rh_f1_pitch",
                        qtype="choice",
                        choice="C4",
                        probabilities={"C4": 0.45, "E4": 0.35, "G4": 0.20},
                        confidence=0.45,
                    )
                }
            if q.key == "lh_f4_pitch":
                return {
                    "lh_f4_pitch": DecisionAnswer(
                        key="lh_f4_pitch",
                        qtype="choice",
                        choice="D2",
                        probabilities={"D2": 0.45, "F2": 0.30, "A2": 0.25},
                        confidence=0.45,
                    )
                }
            if q.key == "rh_f5_pitch":
                return {
                    "rh_f5_pitch": DecisionAnswer(
                        key="rh_f5_pitch",
                        qtype="choice",
                        choice="G4",
                        probabilities={"G4": 0.40, "A4": 0.35, "C5": 0.25},
                        confidence=0.40,
                    )
                }
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "sixteenth")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95 if tick_idx["n"] >= 2 else 0.1)}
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
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "candidate_1_sound_good" in keys:
                sp_questions_seen.append(list(questions))
                return self._superposition_answers(winner=1, k=1)
            q = questions[0]
            if q.key in ("lh_play", "lh_f5_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "lh_f5_duration":
                return {"lh_f5_duration": _choice("lh_f5_duration", "quarter")}
            if q.key == "lh_articulation":
                return {"lh_articulation": _choice("lh_articulation", "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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
            },
        )

    def test_superposition_discard_and_retry_when_sound_good_no(self) -> None:
        lh_play_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.85, 2: 0.80, 3: 0.75},
                        verdicts={1: "no", 2: "no", 3: "no"},
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.92, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                )
            q = questions[0]
            if q.key == "lh_play":
                lh_play_states.append(dict(state))
                return {"lh_play": _noul("lh_play", 0.9)}
            if q.key == "rh_play":
                return {"rh_play": _noul("rh_play", 0.9)}
            if q.key.startswith("lh_f") and q.key.endswith("_play"):
                target = "lh_f2_play" if len(lh_play_states) == 1 else "lh_f4_play"
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key.startswith("rh_f") and q.key.endswith("_play"):
                target = "rh_f3_play" if len(lh_play_states) == 1 else "rh_f5_play"
                return {q.key: _noul(q.key, 0.9 if q.key == target else 0.05)}
            if q.key == "lh_f2_pitch":
                return {"lh_f2_pitch": _choice("lh_f2_pitch", "C3")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key == "lh_f4_pitch":
                return {"lh_f4_pitch": _choice("lh_f4_pitch", "G2")}
            if q.key == "rh_f5_pitch":
                return {"rh_f5_pitch": _choice("rh_f5_pitch", "G4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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

        self.assertEqual(len(lh_play_states), 2)
        self.assertEqual(lh_play_states[0]["rejected_attempts"], [])
        self.assertEqual(len(lh_play_states[1]["rejected_attempts"]), 1)
        self.assertIn("sound_good=no", lh_play_states[1]["rejected_attempts"][0]["reason"])
        self.assertIn("V:1(RH): E4 | V:2(LH): C,4", lh_play_states[1]["rejected_attempts"][0]["summary"])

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
        lh_play_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.35, 2: 0.25, 3: 0.10},
                        verdicts={1: "yes", 2: "yes", 3: "yes"},
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.89, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                )
            q = questions[0]
            if q.key == "lh_play":
                lh_play_states.append(dict(state))
                return {"lh_play": _noul("lh_play", 0.9)}
            if q.key in ("lh_f3_play", "rh_play", "rh_f2_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f3_pitch":
                return {"lh_f3_pitch": _choice("lh_f3_pitch", "C3")}
            if q.key == "rh_f2_pitch":
                pitch_rh = "D4" if len(lh_play_states) == 1 else "E4"
                return {"rh_f2_pitch": _choice("rh_f2_pitch", pitch_rh)}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(lh_play_states), 2)
        self.assertIn("makes_sense=no", lh_play_states[1]["rejected_attempts"][0]["reason"])
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertIn("E4/f2", engine._planned_composition_history[0]["summary"])
        self.assertEqual(engine._planned_composition_history[0]["superposition_retries"], 1)

    def test_superposition_discard_and_retry_when_too_repetitive(self) -> None:
        lh_play_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_attempts["n"] += 1
                if sp_attempts["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.92, 2: 0.88, 3: 0.85},
                        verdicts={1: "yes", 2: "yes", 3: "yes"},
                        too_repetitive={1: 0.85, 2: 0.62, 3: 0.50},
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.95, 2: 0.89, 3: 0.40},
                    verdicts={1: "yes", 2: "yes", 3: "no"},
                    too_repetitive={1: 0.78, 2: 0.12, 3: 0.10},
                )
            q = questions[0]
            if q.key == "lh_play":
                lh_play_states.append(dict(state))
                return {"lh_play": _noul("lh_play", 0.9)}
            if q.key in ("lh_f5_play", "rh_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "rh_f3_pitch":
                return {
                    "rh_f3_pitch": DecisionAnswer(
                        key="rh_f3_pitch",
                        qtype="choice",
                        choice="E4",
                        probabilities={"E4": 0.55, "G4": 0.30, "A4": 0.15},
                        confidence=0.55,
                    )
                }
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(lh_play_states), 2)
        rej = lh_play_states[1]["rejected_attempts"][0]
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
        tick2_lh_states: list[dict] = []
        sp_calls = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                if sp_calls["n"] == 1:
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.90, 2: 0.30, 3: 0.30},
                        verdicts={1: "yes_with_resolution", 2: "no", 3: "no"},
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
                    )
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.93, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                )

            q = questions[0]
            is_t2 = state["composition_so_far"]["total_ticks"] >= 1
            if q.key == "lh_play":
                if is_t2:
                    tick2_lh_states.append(dict(state))
                return {"lh_play": _noul("lh_play", 0.9)}
            if q.key in ("lh_f5_play", "rh_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "rh_f3_pitch":
                rh_note = (
                    "F#4"
                    if not is_t2
                    else ("B4" if len(tick2_lh_states) == 1 else "G4")
                )
                return {"rh_f3_pitch": _choice("rh_f3_pitch", rh_note)}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "sixteenth")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                done_now = state["composition_so_far"]["total_ticks"] >= 2
                return {"is_song_done": _noul("is_song_done", 0.95 if done_now else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        setattr(cfg, "max_tension_beats", 1)
        setattr(cfg, "superposition_max_retries", 2)
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(len(tick2_lh_states), 2)
        self.assertEqual(tick2_lh_states[0]["unresolved_tension_beats"], 1)
        self.assertIn("^F", tick2_lh_states[0]["tension_origin"])
        self.assertIn(
            "tension_cap_reached",
            tick2_lh_states[1]["rejected_attempts"][0]["reason"],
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
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.30, 2: 0.20, 3: 0.10},
                    verdicts={1: "no", 2: "no", 3: "no"},
                )
            q = questions[0]
            if q.key in ("lh_play", "lh_f5_play", "rh_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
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

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(
                    questions[0],
                    {"time_signature": "2/4", "musical_style": "minimalist_pulse"},
                )
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key == "lh_play":
                measures_seen.append(int(state["measure"]))
                play_beat = state["subdivision_index"] == 0
                return {"lh_play": _noul("lh_play", 0.9 if play_beat else 0.05)}
            if q.key == "rh_play":
                play_beat = state["subdivision_index"] == 0
                return {"rh_play": _noul("rh_play", 0.9 if play_beat else 0.05)}
            if q.key in ("lh_f5_play", "rh_f3_play"):
                return {q.key: _noul(q.key, 0.9)}
            if q.key.endswith("_play"):
                return {q.key: _noul(q.key, 0.05)}
            if q.key == "lh_f5_pitch":
                return {"lh_f5_pitch": _choice("lh_f5_pitch", "C3")}
            if q.key == "rh_f3_pitch":
                return {"rh_f3_pitch": _choice("rh_f3_pitch", "E4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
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
        # LH says lh_play=0.90 (Yes), and all 5 LH fingers return 0.24..0.39 (sum = 1.60 -> round = 2)
        # -> LH picks top 2 fingers (f5=0.39, f3=0.37) and asks their pitch -> duration sequentially!
        # RH says rh_play=0.85 (Yes), and all 5 RH fingers return sub-0.5 (sum = 1.31 -> round = 1, max f2=0.46)
        # -> RH picks f2 (E4) and asks its pitch -> duration sequentially!
        lh_pitch_keys: list[str] = []
        rh_pitch_keys: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            if len(questions) == 1:
                ans = self._answer_setup_if_applicable(questions[0])
                if ans is not None:
                    return ans
            keys = {q.key for q in questions}
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            q = questions[0]
            if q.key in ("lh_play", "rh_play"):
                return {q.key: _noul(q.key, 0.9)}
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
            if q.key in lh_nouls:
                return {q.key: _noul(q.key, lh_nouls[q.key])}
            if q.key in rh_nouls:
                return {q.key: _noul(q.key, rh_nouls[q.key])}
            if q.key.startswith("lh_f") and q.key.endswith("_pitch"):
                lh_pitch_keys.append(q.key)
                return {q.key: _choice(q.key, "C2" if q.key == "lh_f5_pitch" else "G2")}
            if q.key.startswith("rh_f") and q.key.endswith("_pitch"):
                rh_pitch_keys.append(q.key)
                return {q.key: _choice(q.key, "E4")}
            if q.key.endswith("_duration"):
                return {q.key: _choice(q.key, "quarter")}
            if q.key == "lh_action":
                return {"lh_action": _choice("lh_action", "chord_block")}
            if q.key.endswith("_articulation"):
                return {q.key: _choice(q.key, "legato")}
            if q.key == "lh_dynamic":
                return {"lh_dynamic": _choice("lh_dynamic", "mp")}
            if q.key == "rh_dynamic":
                return {"rh_dynamic": _choice("rh_dynamic", "mf")}
            if q.key in ("sustain_pedal", "soft_pedal"):
                return {q.key: _choice(q.key, "up")}
            if q.key == "is_song_done":
                return {"is_song_done": _noul("is_song_done", 0.95)}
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


if __name__ == "__main__":
    unittest.main()
