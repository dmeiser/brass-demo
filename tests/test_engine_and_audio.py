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
    def _grid_answers(
        lh_pattern: str = "hold_or_rest",
        rh_pattern: str = "hold_or_rest",
        lh_fingers: str = "f5",
        rh_fingers: str = "f3",
        lh_action: str = "chord_block",
        rh_action: str = "chord_block",
        sustain: str = "up",
        soft: str = "up",
        lh_finger_nouls: dict[int, float] | None = None,
        rh_finger_nouls: dict[int, float] | None = None,
    ) -> dict[str, DecisionAnswer]:
        lh_tokens = set(lh_fingers.split("_")) if lh_fingers else set()
        rh_tokens = set(rh_fingers.split("_")) if rh_fingers else set()
        ans: dict[str, DecisionAnswer] = {
            "lh_rhythm_pattern": _choice("lh_rhythm_pattern", lh_pattern),
            "rh_rhythm_pattern": _choice("rh_rhythm_pattern", rh_pattern),
            "lh_action": _choice("lh_action", lh_action),
            "rh_action": _choice("rh_action", rh_action),
            "sustain_pedal": _choice("sustain_pedal", sustain),
            "soft_pedal": _choice("soft_pedal", soft),
        }
        for f in (5, 4, 3, 2, 1):
            val = (
                lh_finger_nouls[f]
                if lh_finger_nouls is not None and f in lh_finger_nouls
                else (0.90 if f"f{f}" in lh_tokens else 0.05)
            )
            ans[f"lh_f{f}_play"] = _noul(f"lh_f{f}_play", val)
        for f in (1, 2, 3, 4, 5):
            val = (
                rh_finger_nouls[f]
                if rh_finger_nouls is not None and f in rh_finger_nouls
                else (0.90 if f"f{f}" in rh_tokens else 0.05)
            )
            ans[f"rh_f{f}_play"] = _noul(f"rh_f{f}_play", val)
        return ans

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
        ans["superposition_choice"] = _choice(
            "superposition_choice",
            f"candidate_{winner}",
            conf=default_scores.get(winner, 0.91),
        )
        return ans

    def test_full_lifecycle_setup_pickup_batched_calls_rest_and_done(self) -> None:
        # Scripted 16th-note beat-batched sequence with Super-Positioning:
        # Setup: G major, 4/4, 124 BPM, RH Treble, LH Bass, pickup_anacrusis, opening_dynamic=mf
        # Beat 1 (M0 B4.0 -> 4, 4e, 4&, 4a): RH quarter_on_1 f1 (C4 quarter -> holds all 4 ticks -> M1 B1.0)
        # Beat 2 (M1 B1.0 -> 1, 1e, 1&, 1a): LH quarter_on_1 f5 (C3 dotted_eighth=0.75b),
        #         RH two_eighths f3_f4 chord_roll -> s0 RH f3 (E4 eighth=0.5b), s2 (1&) RH f4 (G4 eighth=0.5b), sustain+soft down
        # Beat 3 (M1 B2.0 -> 2, 2e, 2&, 2a): both hold_or_rest -> Rest Beat damp_all -> is_song_done = 0.95
        beat_idx = {"n": 0}
        setup_keys_seen: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            self.assertIn("composition_so_far", state)
            if "key_signature" in keys:
                setup_keys_seen.update(keys)
                return {
                    "key_signature": _choice("key_signature", "G major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "pickup_anacrusis"),
                    "opening_dynamic": _choice("opening_dynamic", "mf"),
                }
            if "lh_rhythm_pattern" in keys:
                expected_keys = {
                    "lh_rhythm_pattern",
                    "rh_rhythm_pattern",
                    "lh_f5_play",
                    "lh_f4_play",
                    "lh_f3_play",
                    "lh_f2_play",
                    "lh_f1_play",
                    "rh_f1_play",
                    "rh_f2_play",
                    "rh_f3_play",
                    "rh_f4_play",
                    "rh_f5_play",
                    "lh_action",
                    "rh_action",
                    "sustain_pedal",
                    "soft_pedal",
                }
                self.assertEqual(keys, expected_keys)
                self.assertIn("lh_fingers_state", state)
                self.assertIn("rh_fingers_state", state)
                self.assertIn("subdivision_index", state)
                self.assertIn("subdivision_label", state)
                for q in questions:
                    if q.key.endswith("_play"):
                        self.assertEqual(q.qtype, "noul")
                        self.assertEqual(q.criteria, {"true": "Yes", "false": "No"})
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        rh_pattern="quarter_on_1",
                        rh_fingers="f1",
                        sustain="up",
                        soft="up",
                    )
                if beat_idx["n"] == 2:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        lh_fingers="f5",
                        rh_pattern="two_eighths",
                        rh_fingers="f2_f4",
                        rh_action="chord_roll",
                        sustain="down",
                        soft="down",
                    )
                return self._grid_answers(sustain="down", soft="up")
            if "rest_behavior" in keys:
                self.assertIn("is_song_done", keys)
                self.assertIn("navigation_direction", keys)
                return {
                    "rest_behavior": _choice("rest_behavior", "damp_all"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "cadence_approach"),
                }
            if "superposition_choice" in keys:
                self.assertIn("superposition_candidates", state)
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                done_q = next(q for q in questions if q.key == "is_song_done")
                self.assertEqual(done_q.qtype, "noul")
                self.assertIsInstance(done_q.criteria, dict)
                self.assertIn("true", done_q.criteria)
                self.assertIn("false", done_q.criteria)
                if beat_idx["n"] == 1:
                    return {
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "C4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "quarter"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "dotted_eighth"),
                    "lh_articulation": _choice("lh_articulation", "tenuto"),
                    "lh_dynamic": _choice("lh_dynamic", "f"),
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "E4"),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "eighth"),
                    "s2_rh_f4_pitch": _choice("s2_rh_f4_pitch", "G4"),
                    "s2_rh_f4_duration": _choice("s2_rh_f4_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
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

        final_snap = engine.run_sync()

        self.assertEqual(
            setup_keys_seen,
            {
                "key_signature",
                "time_signature",
                "tempo_bpm",
                "musical_style",
                "rh_clef",
                "lh_clef",
                "pickup_measure",
                "opening_dynamic",
            },
        )
        # 1 setup call + 3 calls per active beat * 2 beats + 2 calls for rest beat = 9 total HTTP calls for 12 sixteenth ticks!
        self.assertEqual(len(client.calls), 9)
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
        # Verify Beat 1 started on pickup measure 0, beat 4.0 ("4")!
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
        # Verify Rest beat damped pedal-sustained notes cleanly.
        rest_snaps = [
            s
            for s in snapshots
            if s.status == "playing" and not s.active_notes and not s.pedals.sustain
        ]
        self.assertTrue(rest_snaps)

    def test_beat_1_never_allows_both_hands_rest_and_no_consecutive_rests(self) -> None:
        # Beat 1: both choose hold_or_rest -> engine reconciles so RH plays two_eighths!
        # Beat 2 (after active beat): both choose hold_or_rest -> full rest beat allowed!
        # Beat 3 (right after full rest beat): both choose hold_or_rest -> engine reconciles so RH plays!
        beat_idx = {"n": 0}
        rest_beats_played: list[bool] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                beat_idx["n"] += 1
                ans = self._grid_answers(lh_fingers="f5", rh_fingers="f3")
                ans["lh_rhythm_pattern"] = DecisionAnswer(
                    key="lh_rhythm_pattern",
                    qtype="choice",
                    choice="hold_or_rest",
                    probabilities={"hold_or_rest": 0.6, "two_eighths": 0.2},
                    confidence=0.6,
                )
                ans["rh_rhythm_pattern"] = DecisionAnswer(
                    key="rh_rhythm_pattern",
                    qtype="choice",
                    choice="hold_or_rest",
                    probabilities={"hold_or_rest": 0.55, "two_eighths": 0.35},
                    confidence=0.55,
                )
                return ans
            if "rest_behavior" in keys:
                rest_beats_played.append(True)
                return {
                    "rest_behavior": _choice("rest_behavior", "hold_ringing"),
                    "is_song_done": _noul("is_song_done", 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                rest_beats_played.append(False)
                return {
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "eighth"),
                    "s2_rh_f3_pitch": _choice("s2_rh_f3_pitch", "G4"),
                    "s2_rh_f3_duration": _choice("s2_rh_f3_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mp"),
                    "is_song_done": _noul("is_song_done", 0.95 if beat_idx["n"] >= 3 else 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        # Beat 1 played (False), Beat 2 rested (True), Beat 3 forced to play (False)
        self.assertEqual(rest_beats_played, [False, True, False])

    def test_clef_pitch_selection_treble_lh_and_bass_rh(self) -> None:
        pitch_criteria_seen: dict[str, dict] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "F major"),
                    "time_signature": _choice("time_signature", "3/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "romantic_expressive"),
                    "rh_clef": _choice("rh_clef", "Bass"),
                    "lh_clef": _choice("lh_clef", "Treble"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "f"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f3",
                    rh_fingers="f2",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "s0_lh_f3_pitch" in keys:
                for q in questions:
                    if q.key.endswith("_pitch"):
                        pitch_criteria_seen[q.key] = dict(q.criteria)
                return {
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "G5"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "eighth"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "f"),
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "G2"),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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

        # LH in Treble clef -> C4..C6
        self.assertIn("G5", pitch_criteria_seen["s0_lh_f3_pitch"])
        self.assertIn("C6", pitch_criteria_seen["s0_lh_f3_pitch"])
        self.assertNotIn("C2", pitch_criteria_seen["s0_lh_f3_pitch"])

        # RH in Bass clef -> C2..C4
        self.assertIn("C2", pitch_criteria_seen["s0_rh_f2_pitch"])
        self.assertIn("G2", pitch_criteria_seen["s0_rh_f2_pitch"])
        self.assertNotIn("C6", pitch_criteria_seen["s0_rh_f2_pitch"])

        playing = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 2]
        self.assertTrue(playing)
        by_hand = {(n.hand, n.finger): n.note_name for n in playing[0].active_notes}
        self.assertEqual(by_hand, {("LH", 3): "G5", ("RH", 2): "G2"})

    def test_hand_span_adaptation_borrow_other_hand(self) -> None:
        span_triggered = {"called": False, "instruction": ""}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "romantic_expressive"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                # LH chord_block f5_f1 spanning C2..C4 = 24 semitones (>12)!
                return self._grid_answers(lh_pattern="quarter_on_1", lh_fingers="f5_f1")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "s0_lh_f5_pitch" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "eighth"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C4"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "eighth"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "f"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "hand_span_adaptation" in keys:
                span_triggered["called"] = True
                span_triggered["instruction"] = questions[0].instructions
                return {"hand_span_adaptation": _choice("hand_span_adaptation", "borrow_other_hand")}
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

        chord_snaps = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 2]
        self.assertTrue(chord_snaps)
        by_name = {n.note_name: n for n in chord_snaps[0].active_notes}
        self.assertEqual(by_name["C2"].hand, "LH")
        # Borrowed innermost note C4 moved from LH to RH!
        self.assertEqual(by_name["C4"].hand, "RH")

    def test_polyphonic_overlapping_durations_and_dotted_eighth(self) -> None:
        # Beat 1: LH quarter_on_1 f5 plays C3 (half = 2.0b);
        #         RH dotted_eighth_sixteenth f2_f3 (chord_roll) -> s0 f2 plays E4 (dotted_eighth = 0.75b = 3 ticks),
        #         s3 (1a) f3 plays G4 (sixteenth = 0.25b), sustain up.
        # On 1 (0.0b), 1e (0.25b), 1& (0.50b): both C3 and E4 are held!
        # After 1& (0.75b elapsed), E4 lifts on 1a while C3 stays held (remaining=1.25b) and G4 strikes!
        # Beat 2: LH f5 still holding C3 (1.0b), RH plays A4 with sustain=down.
        beat_idx = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        lh_fingers="f5",
                        rh_pattern="dotted_eighth_sixteenth",
                        rh_fingers="f1_f3",
                        rh_action="chord_roll",
                        sustain="up",
                    )
                # On beat 2 (after 1.0 beat), LH f5 is holding C3 (1.0b) and f4..f1 are free!
                self.assertEqual(state["lh_free_fingers"], 4)
                self.assertEqual(state["rh_free_fingers"], 5)
                self.assertEqual(
                    state["lh_fingers_state"],
                    {
                        "f5": "holding C3 (1.0b)",
                        "f4": "free",
                        "f3": "free",
                        "f2": "free",
                        "f1": "free",
                    },
                )
                self.assertNotIn("lh_f5_play", keys)
                for free_f in (4, 3, 2, 1):
                    self.assertIn(f"lh_f{free_f}_play", keys)
                return self._grid_answers(
                    rh_pattern="quarter_on_1",
                    rh_fingers="f4",
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                if beat_idx["n"] == 1:
                    return {
                        "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                        "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "half"),
                        "lh_articulation": _choice("lh_articulation", "tenuto"),
                        "lh_dynamic": _choice("lh_dynamic", "mf"),
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "E4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "dotted_eighth"),
                        "s3_rh_f3_pitch": _choice("s3_rh_f3_pitch", "G4"),
                        "s3_rh_f3_duration": _choice("s3_rh_f3_duration", "sixteenth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_rh_f4_pitch": _choice("s0_rh_f4_pitch", "A4"),
                    "s0_rh_f4_duration": _choice("s0_rh_f4_duration", "sixteenth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected question batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Verify E4 (dotted_eighth = 0.75b) is sounding at 1, 1e, 1&, and releases right before 1a!
        e4_playing_labels = [
            s.subdivision_label
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and any(n.note_name == "E4" and not n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertEqual(e4_playing_labels, ["1", "1e", "1&"])

        # At 1a strike, E4 has lifted and G4 strikes alongside held C3!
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

        # Beat 2 s0 (A4 sixteenth with sustain down) becomes sustained_by_pedal after 0.25b!
        pedal_sustained_snaps = [
            s
            for s in snapshots
            if s.current_stage == "Polyphonic Release"
            and any(n.note_name == "A4" and n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertTrue(pedal_sustained_snaps)
        self.assertEqual(pedal_sustained_snaps[0].rh_free_fingers, 5)

    def test_rhythm_patterns_four_sixteenths_syncopation_and_finger_conflict(self) -> None:
        beat_idx = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "minimalist_pulse"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        lh_fingers="f5_f1",
                        rh_pattern="four_sixteenths",
                        rh_fingers="f1_f2_f3_f5",
                        rh_action="chord_roll",
                        sustain="up",
                    )
                return self._grid_answers(
                    lh_pattern="hold_or_rest",
                    rh_pattern="syncopated_offbeat",
                    rh_fingers="f2_f4",
                    rh_action="chord_roll",
                    sustain="up",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                if beat_idx["n"] == 1:
                    return {
                        "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                        "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "half"),
                        "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C3"),
                        "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "half"),
                        "lh_articulation": _choice("lh_articulation", "tenuto"),
                        "lh_dynamic": _choice("lh_dynamic", "mf"),
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "C4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "half"),
                        "s1_rh_f2_pitch": _choice("s1_rh_f2_pitch", "D4"),
                        "s1_rh_f2_duration": _choice("s1_rh_f2_duration", "sixteenth"),
                        "s2_rh_f3_pitch": _choice("s2_rh_f3_pitch", "E4"),
                        "s2_rh_f3_duration": _choice("s2_rh_f3_duration", "sixteenth"),
                        "s3_rh_f5_pitch": _choice("s3_rh_f5_pitch", "G4"),
                        "s3_rh_f5_duration": _choice("s3_rh_f5_duration", "sixteenth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s1_rh_f2_pitch": _choice("s1_rh_f2_pitch", "F4"),
                    "s1_rh_f2_duration": _choice("s1_rh_f2_duration", "eighth"),
                    "s3_rh_f4_pitch": _choice("s3_rh_f4_pitch", "A4"),
                    "s3_rh_f4_duration": _choice("s3_rh_f4_duration", "sixteenth"),
                    "rh_articulation": _choice("rh_articulation", "accent"),
                    "rh_dynamic": _choice("rh_dynamic", "f"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        client = FakeDecisionClient(resolver)
        engine = PianoDecisionEngine(
            client=client,
            config=self._fast_config(),
        )
        captured_events: list[ScheduledEvent] = []
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        # 1 setup + 3 calls * 2 beats = 7 total calls for 8 sixteenth ticks!
        self.assertEqual(len(client.calls), 7)
        self.assertEqual(len(captured_events), 8)
        self.assertTrue(all(ev.step_beats == 0.25 for ev in captured_events))
        self.assertEqual([ev.subdivision_index for ev in captured_events], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(
            [ev.subdivision_label for ev in captured_events],
            ["1", "1e", "1&", "1a", "2", "2e", "2&", "2a"],
        )

        # Beat 1 four_sixteenths arpeggio walked RH f1->f2->f3->f5 while LH held C2/C3!
        self.assertEqual([n.note_name for n in captured_events[1].newly_struck], ["D4"])
        self.assertEqual([n.note_name for n in captured_events[2].newly_struck], ["E4"])
        self.assertEqual([n.note_name for n in captured_events[3].newly_struck], ["G4"])
        # Beat 2 syncopated_offbeat: 2 (s0) & 2& (s2) are silent for new strikes; 2e (s1) & 2a (s3) strike F4 & A4!
        self.assertEqual(captured_events[4].newly_struck, [])
        self.assertEqual([n.note_name for n in captured_events[5].newly_struck], ["F4"])
        self.assertEqual(captured_events[6].newly_struck, [])
        self.assertEqual([n.note_name for n in captured_events[7].newly_struck], ["A4"])
        # Held notes C2, C3, C4 stayed ringing through Beat 2!
        on_2a = {(n.hand, n.note_name) for n in captured_events[7].active_notes_on_strike}
        self.assertEqual(on_2a, {("LH", "C2"), ("LH", "C3"), ("RH", "C4"), ("RH", "A4")})

    def test_producer_consumer_prebuffer_and_gapless_queued_playback(self) -> None:
        # Prebuffer 4 events (1 full beat = 4 sixteenth ticks); inject a 0.28s delay on Beat 2's HTTP decision.
        # Verify buffering completes with 4 pre-decided events, Events 1..4 play in tempo (~0.121s each)
        # without waiting for Beat 2's slow decision, and queued_events populates!
        beat_idx = {"n": 0}
        strike_times: list[float] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),  # sixteenth = 0.121s
                    "musical_style": _choice("musical_style", "minimalist_pulse"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    time.sleep(0.02)
                    return self._grid_answers(
                        rh_pattern="four_sixteenths",
                        rh_fingers="f1_f2_f3_f5",
                        rh_action="chord_roll",
                    )
                time.sleep(0.28)
                return self._grid_answers(rh_pattern="quarter_on_1", rh_fingers="f2")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                if beat_idx["n"] == 1:
                    return {
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "C4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "sixteenth"),
                        "s1_rh_f2_pitch": _choice("s1_rh_f2_pitch", "D4"),
                        "s1_rh_f2_duration": _choice("s1_rh_f2_duration", "sixteenth"),
                        "s2_rh_f3_pitch": _choice("s2_rh_f3_pitch", "E4"),
                        "s2_rh_f3_duration": _choice("s2_rh_f3_duration", "sixteenth"),
                        "s3_rh_f5_pitch": _choice("s3_rh_f5_pitch", "F4"),
                        "s3_rh_f5_duration": _choice("s3_rh_f5_duration", "sixteenth"),
                        "rh_articulation": _choice("rh_articulation", "staccato"),
                        "rh_dynamic": _choice("rh_dynamic", "mp"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "G4"),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "sixteenth"),
                    "rh_articulation": _choice("rh_articulation", "staccato"),
                    "rh_dynamic": _choice("rh_dynamic", "mp"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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

        # When Event 1 strikes, Events 2..4 are already queued ahead (>= 3)!
        playing_strikes = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertGreaterEqual(playing_strikes[0].queued_events, 3)

        # Pre-buffered events 1 -> 2 -> 3 play cleanly in ~0.121s each (total < 0.35s),
        # completely unaffected by Beat 2's 0.28s HTTP delay!
        gap_1_to_3 = strike_times[2] - strike_times[0]
        self.assertLess(gap_1_to_3, 0.35)

    def test_stop_mid_play_cancels_both_threads_drains_queue_and_is_idempotent(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "72"),  # 16th = 0.208s
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    rh_pattern="quarter_on_1",
                    rh_fingers="f2",
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                return {
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "C4"),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "whole"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.0),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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

        # Idempotent stop before start
        engine.stop()
        self.assertFalse(engine.is_running())

        engine.start()
        self.assertTrue(playing_started.wait(timeout=2.0), "Engine never entered playing state")
        t0 = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - t0
        # Idempotent repeated stop calls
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
            keys = {q.key for q in questions}
            for q in questions:
                all_instructions.append(q.instructions)
            if "key_signature" in keys:
                key_q = next(q for q in questions if q.key == "key_signature")
                self.assertGreaterEqual(len(key_q.criteria), 24)
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mf"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f5_f1",
                    rh_fingers="f3",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "s0_lh_f5_pitch" in keys:
                for q in questions:
                    if q.key.endswith("_pitch"):
                        pitch_instructions[q.key] = q.instructions
                    elif q.key.endswith("_duration"):
                        duration_instructions[q.key] = q.instructions
                # Force duplicate C2 for both LH fingers to verify harmonious +7 (G2) fallback.
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "eighth"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C2"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "eighth"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mf"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "f"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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
        # 1 setup + 3 calls for the beat (Grid, Pitches, Super-Positioning)!
        self.assertEqual(len(client.calls), 4)

        self.assertEqual(
            pitch_instructions["s0_lh_f5_pitch"],
            "Given what has been played so far in this composition, what note should the left pinky finger play next?",
        )
        self.assertEqual(
            pitch_instructions["s0_lh_f1_pitch"],
            "Given what has been played so far in this composition, what note should the left thumb play next?",
        )
        self.assertEqual(
            pitch_instructions["s0_rh_f3_pitch"],
            "Given what has been played so far in this composition, what note should the right middle finger play next?",
        )
        self.assertEqual(
            duration_instructions["s0_lh_f5_duration"],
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
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mf"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f5_f3_f1",
                    rh_fingers="f1_f3_f5",
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "G2"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "quarter"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C3"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "tenuto"),
                    "lh_dynamic": _choice("lh_dynamic", "mf"),
                    "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "E4"),
                    "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "quarter"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "G4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "s0_rh_f5_pitch": _choice("s0_rh_f5_pitch", "C5"),
                    "s0_rh_f5_duration": _choice("s0_rh_f5_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "f"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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
        # 1 setup + 3 calls for the 6-finger chord!
        self.assertEqual(len(client.calls), 4)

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
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "Eb major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "96"),  # 16th = 0.15625s, cap_max = 0.117s (> 0.07s roll)
                    "musical_style": _choice("musical_style", "romantic_expressive"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f5_f3_f1",
                    rh_fingers="f1_f3_f5",
                    lh_action="chord_roll",
                    rh_action="chord_roll",
                    sustain="down",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "G2"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "quarter"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C3"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mf"),
                    "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "Eb4"),
                    "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "quarter"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "G4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "s0_rh_f5_pitch": _choice("s0_rh_f5_pitch", "C5"),
                    "s0_rh_f5_duration": _choice("s0_rh_f5_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "f"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        client = FakeDecisionClient(resolver)
        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=client,
            config=AppConfig(
                audio_enabled=False,
                prebuffer_events=1,
                queue_maxsize=4,
            ),
            on_state=snapshots.append,
        )

        # Spy on enqueued ScheduledEvent to inspect roll_frames directly too.
        captured_events: list[ScheduledEvent] = []
        orig_enqueue = engine._enqueue_event

        def spy_enqueue(ev: ScheduledEvent) -> None:
            if not ev.is_ending:
                captured_events.append(ev)
            orig_enqueue(ev)

        engine._enqueue_event = spy_enqueue  # type: ignore[method-assign]

        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        # Already rolled in Call 1 -> Hand-Span Gate is NOT called (1 setup + 3 calls = 4)!
        self.assertEqual(len(client.calls), 4)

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

        # Verify progressive roll snapshots reached on_state!
        playing_frames = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertEqual([len(s.active_notes) for s in playing_frames], [2, 4, 6])
        self.assertEqual(playing_frames[-1].lh_technique, "chord_roll")
        self.assertEqual(playing_frames[-1].rh_technique, "chord_roll")

    def test_independent_fingers_anchor_holds_across_beats(self) -> None:
        # Beat 1: LH two_eighths (0, 2) independent_fingers f5_f3_f1 ->
        #         s0 anchor f5=C2 (half=2.0b), s2 moving f3_f1=G2/C3 (eighth=0.5b).
        # Beat 2 s0 (after 1.0b): LH f5 is STILL holding C2 (1.0b), while f3 and f1 are FREE!
        #         LH f3_f1 strikes A2, C3 while f5 remains held!
        beat_idx = {"n": 0}
        beat2_lh_state: dict[str, str] = {}
        beat2_lh_finger_options: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        lh_pattern="two_eighths",
                        rh_pattern="quarter_on_1",
                        lh_fingers="f5_f3_f1",
                        rh_fingers="f3",
                        lh_action="independent_fingers",
                    )
                beat2_lh_state.update(state["lh_fingers_state"])
                beat2_lh_finger_options.extend(
                    q.key for q in questions if q.key.startswith("lh_f")
                )
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f3_f1",
                    rh_fingers="f4",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                if beat_idx["n"] == 1:
                    return {
                        "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                        "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "half"),
                        "s2_lh_f3_pitch": _choice("s2_lh_f3_pitch", "G2"),
                        "s2_lh_f3_duration": _choice("s2_lh_f3_duration", "eighth"),
                        "s2_lh_f1_pitch": _choice("s2_lh_f1_pitch", "C3"),
                        "s2_lh_f1_duration": _choice("s2_lh_f1_duration", "eighth"),
                        "lh_articulation": _choice("lh_articulation", "legato"),
                        "lh_dynamic": _choice("lh_dynamic", "mf"),
                        "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                        "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "eighth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "A2"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "eighth"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "C3"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "eighth"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mf"),
                    "s0_rh_f4_pitch": _choice("s0_rh_f4_pitch", "F4"),
                    "s0_rh_f4_duration": _choice("s0_rh_f4_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            beat2_lh_state,
            {
                "f5": "holding C2 (1.0b)",
                "f4": "free",
                "f3": "free",
                "f2": "free",
                "f1": "free",
            },
        )
        # f5 is held, so lh_f5_play is omitted on Beat 2 while lh_f4_play..lh_f1_play are asked!
        self.assertNotIn("lh_f5_play", beat2_lh_finger_options)
        self.assertEqual(
            beat2_lh_finger_options,
            ["lh_f4_play", "lh_f3_play", "lh_f2_play", "lh_f1_play"],
        )

        # On Beat 2 strike, C2 (LH f5) is still held alongside new A2 (f3), C3 (f1), F4 (RH f4)!
        beat2_strike = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and any(n.note_name == "A2" for n in s.active_notes)
        ]
        self.assertTrue(beat2_strike)
        self.assertEqual(
            {(n.hand, n.finger, n.note_name) for n in beat2_strike[0].active_notes},
            {
                ("LH", 5, "C2"),
                ("LH", 3, "A2"),
                ("LH", 1, "C3"),
                ("RH", 4, "F4"),
            },
        )

    def test_single_note_fingering_respects_model_choice_without_directive_override(self) -> None:
        # Verify lh_action/rh_action ONLY expose the 3 multi-finger execution styles,
        # lh_fingers/rh_fingers exclude hold_or_rest, and single-finger choices are respected directly.
        beat_idx = {"n": 0}
        rh_fingers_played: list[list[int]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                for qkey in ("lh_action", "rh_action"):
                    q = next(item for item in questions if item.key == qkey)
                    self.assertEqual(
                        set(q.criteria.keys()),
                        {"chord_block", "chord_roll", "independent_fingers"},
                    )
                for fq in questions:
                    if fq.key.endswith("_play"):
                        self.assertEqual(fq.qtype, "noul")
                        self.assertEqual(fq.criteria, {"true": "Yes", "false": "No"})
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        rh_pattern="quarter_on_1",
                        rh_fingers="f1_f3_f5",
                    )
                if beat_idx["n"] == 2:
                    return self._grid_answers(
                        rh_pattern="quarter_on_1",
                        rh_fingers="f1",
                    )
                if beat_idx["n"] == 3:
                    return self._grid_answers(
                        rh_pattern="quarter_on_1",
                        rh_fingers="f3",
                    )
                return self._grid_answers(
                    rh_pattern="quarter_on_1",
                    rh_fingers="f4",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                if beat_idx["n"] == 1:
                    self.assertIn("s0_rh_f1_pitch", keys)
                    self.assertIn("s0_rh_f3_pitch", keys)
                    self.assertIn("s0_rh_f5_pitch", keys)
                    rh_fingers_played.append([1, 3, 5])
                    return {
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "C4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "eighth"),
                        "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                        "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "eighth"),
                        "s0_rh_f5_pitch": _choice("s0_rh_f5_pitch", "G4"),
                        "s0_rh_f5_duration": _choice("s0_rh_f5_duration", "eighth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mp"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                if beat_idx["n"] == 2:
                    self.assertIn("s0_rh_f1_pitch", keys)
                    rh_fingers_played.append([1])
                    return {
                        "s0_rh_f1_pitch": _choice("s0_rh_f1_pitch", "D4"),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "eighth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mp"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                if beat_idx["n"] == 3:
                    self.assertIn("s0_rh_f3_pitch", keys)
                    rh_fingers_played.append([3])
                    return {
                        "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                        "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "eighth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mp"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                self.assertIn("s0_rh_f4_pitch", keys)
                rh_fingers_played.append([4])
                return {
                    "s0_rh_f4_pitch": _choice("s0_rh_f4_pitch", "F4"),
                    "s0_rh_f4_duration": _choice("s0_rh_f4_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mp"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(rh_fingers_played, [[1, 3, 5], [1], [3], [4]])

    def test_anatomical_finger_pitch_alignment_preserves_durations(self) -> None:
        # Even if model returns inverted pitches (LH f5=C3 > f3=C2; RH f2=B4 > f3=G#4),
        # pitches sort ascending left-to-right (LH 5->1, RH 1->5) while keeping each finger's duration!
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "A minor"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f5_f3_f1",
                    rh_fingers="f2_f4",
                    lh_action="independent_fingers",
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            if "is_song_done" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "half"),
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "C2"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "eighth"),
                    "s0_lh_f1_pitch": _choice("s0_lh_f1_pitch", "G2"),
                    "s0_lh_f1_duration": _choice("s0_lh_f1_duration", "eighth"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mf"),
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "B4"),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "quarter"),
                    "s0_rh_f4_pitch": _choice("s0_rh_f4_pitch", "Ab4"),
                    "s0_rh_f4_duration": _choice("s0_rh_f4_duration", "eighth"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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
        # Beat 1: Call 2 returns a probability distribution for LH f2 ("C3":0.50, "E3":0.35, "G3":0.15)
        # and RH four_sixteenths f1_f2_f3_f5.
        # Super-Positioning scores Candidate 2 highest (0.94 vs 0.35 and 0.60) -> engine collapses to Candidate 2 ("E3")!
        # Beat 2: Super-Positioning has a tie in noul scores (0.88 vs 0.88) -> tie-broken by superposition_choice ("candidate_3")!
        beat_idx = {"n": 0}
        sp_states_seen: list[dict] = []
        sp_questions_seen: list[list[DecisionQuestion]] = []
        call2_questions_seen: list[dict[str, str]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                q_map = {q.key: q.instructions for q in questions}
                self.assertEqual(
                    q_map,
                    {
                        "key_signature": "What key should this musical composition use?",
                        "time_signature": "What time signature should this musical composition use?",
                        "tempo_bpm": "What tempo in BPM should this musical composition use?",
                        "musical_style": "What musical style should this musical composition use?",
                        "rh_clef": "What clef should the right hand use?",
                        "lh_clef": "What clef should the left hand use?",
                        "pickup_measure": "Should this musical composition start on beat 1 or a pickup measure?",
                        "opening_dynamic": "What opening dynamic should this musical composition use?",
                    },
                )
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                q_map = {q.key: q.instructions for q in questions}
                self.assertEqual(
                    q_map,
                    {
                        "lh_rhythm_pattern": "Given what has been played so far in this composition, what rhythm pattern should the left hand play next?",
                        "rh_rhythm_pattern": "Given what has been played so far in this composition, what rhythm pattern should the right hand play next?",
                        "lh_f5_play": "Given what has been played so far in this composition, should the left pinky finger play on this beat?",
                        "lh_f4_play": "Given what has been played so far in this composition, should the left ring finger play on this beat?",
                        "lh_f3_play": "Given what has been played so far in this composition, should the left middle finger play on this beat?",
                        "lh_f2_play": "Given what has been played so far in this composition, should the left index finger play on this beat?",
                        "lh_f1_play": "Given what has been played so far in this composition, should the left thumb play on this beat?",
                        "rh_f1_play": "Given what has been played so far in this composition, should the right thumb play on this beat?",
                        "rh_f2_play": "Given what has been played so far in this composition, should the right index finger play on this beat?",
                        "rh_f3_play": "Given what has been played so far in this composition, should the right middle finger play on this beat?",
                        "rh_f4_play": "Given what has been played so far in this composition, should the right ring finger play on this beat?",
                        "rh_f5_play": "Given what has been played so far in this composition, should the right pinky finger play on this beat?",
                        "lh_action": "Given what has been played so far in this composition, how should the left hand play multiple fingers?",
                        "rh_action": "Given what has been played so far in this composition, how should the right hand play multiple fingers?",
                        "sustain_pedal": "Given what has been played so far in this composition, what should the right foot do with the sustain pedal?",
                        "soft_pedal": "Given what has been played so far in this composition, what should the left foot do with the soft pedal?",
                    },
                )
                beat_idx["n"] += 1
                if beat_idx["n"] == 1:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        lh_fingers="f2",
                        rh_pattern="dotted_eighth_sixteenth",
                        rh_fingers="f1_f3",
                        rh_action="chord_roll",
                    )
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f4",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f5",
                )
            if "is_song_done" in keys:
                call2_questions_seen.append({q.key: q.instructions for q in questions})
                if beat_idx["n"] == 1:
                    return {
                        "s0_lh_f2_pitch": DecisionAnswer(
                            key="s0_lh_f2_pitch",
                            qtype="choice",
                            choice="C3",
                            probabilities={"C3": 0.50, "E3": 0.35, "G3": 0.15},
                            confidence=0.50,
                        ),
                        "s0_lh_f2_duration": _choice("s0_lh_f2_duration", "quarter"),
                        "lh_articulation": _choice("lh_articulation", "legato"),
                        "lh_dynamic": _choice("lh_dynamic", "mp"),
                        "s0_rh_f1_pitch": DecisionAnswer(
                            key="s0_rh_f1_pitch",
                            qtype="choice",
                            choice="C4",
                            probabilities={"C4": 0.45, "E4": 0.35, "G4": 0.20},
                            confidence=0.45,
                        ),
                        "s0_rh_f1_duration": _choice("s0_rh_f1_duration", "dotted_eighth"),
                        "s3_rh_f3_pitch": DecisionAnswer(
                            key="s3_rh_f3_pitch",
                            qtype="choice",
                            choice="D4",
                            probabilities={"D4": 0.50, "F4": 0.30, "A4": 0.20},
                            confidence=0.50,
                        ),
                        "s3_rh_f3_duration": _choice("s3_rh_f3_duration", "sixteenth"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_lh_f4_pitch": DecisionAnswer(
                        key="s0_lh_f4_pitch",
                        qtype="choice",
                        choice="D2",
                        probabilities={"D2": 0.45, "F2": 0.30, "A2": 0.25},
                        confidence=0.45,
                    ),
                    "s0_lh_f4_duration": _choice("s0_lh_f4_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f5_pitch": DecisionAnswer(
                        key="s0_rh_f5_pitch",
                        qtype="choice",
                        choice="G4",
                        probabilities={"G4": 0.40, "A4": 0.35, "C5": 0.25},
                        confidence=0.40,
                    ),
                    "s0_rh_f5_duration": _choice("s0_rh_f5_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                sp_states_seen.append(dict(state))
                sp_questions_seen.append(list(questions))
                if beat_idx["n"] == 1:
                    # Candidate 2 wins with highest noul score (0.94)!
                    return self._superposition_answers(
                        winner=2,
                        scores={1: 0.35, 2: 0.94, 3: 0.60},
                    )
                # Beat 2: Candidate 2 and Candidate 3 tie at 0.88 -> tie-broken by superposition_choice="candidate_3"!
                return self._superposition_answers(
                    winner=3,
                    scores={1: 0.40, 2: 0.88, 3: 0.88},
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
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Verify Call 2 human finger names, composition-so-far phrasing, and slot disambiguation ("on 1", "on 1a"):
        self.assertEqual(
            call2_questions_seen[0]["s0_lh_f2_pitch"],
            "Given what has been played so far in this composition, what note should the left index finger play next?",
        )
        self.assertEqual(
            call2_questions_seen[0]["s0_lh_f2_duration"],
            "Given what has been played so far in this composition, what duration should the left index finger hold?",
        )
        self.assertEqual(
            call2_questions_seen[0]["s0_rh_f1_pitch"],
            "Given what has been played so far in this composition, what note should the right thumb play on 1?",
        )
        self.assertEqual(
            call2_questions_seen[0]["s3_rh_f3_pitch"],
            "Given what has been played so far in this composition, what note should the right middle finger play on 1a?",
        )
        self.assertEqual(
            call2_questions_seen[0]["s3_rh_f3_duration"],
            "Given what has been played so far in this composition, what duration should the right middle finger hold on 1a?",
        )
        self.assertEqual(
            call2_questions_seen[0]["lh_articulation"],
            "Given what has been played so far in this composition, what articulation should the left hand use?",
        )
        self.assertEqual(
            call2_questions_seen[0]["rh_dynamic"],
            "Given what has been played so far in this composition, what dynamic should the right hand use?",
        )
        self.assertEqual(
            call2_questions_seen[0]["is_song_done"],
            "Given what has been played so far in this composition, is this musical composition done?",
        )
        self.assertEqual(
            call2_questions_seen[0]["navigation_direction"],
            "Given what has been played so far in this composition, what should happen next?",
        )

        # Verify Super-Positioning questions and candidates in state:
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
        sg_q1 = next(
            q for q in sp_questions_seen[0] if q.key == "candidate_1_sound_good"
        )
        self.assertEqual(sg_q1.qtype, "choice")
        self.assertEqual(
            sg_q1.criteria,
            {
                "yes": "Yes",
                "yes_with_resolution": "Yes, with resolution",
                "no": "No",
            },
        )
        ms_q1 = next(
            q for q in sp_questions_seen[0] if q.key == "candidate_1_makes_sense"
        )
        self.assertEqual(ms_q1.qtype, "noul")
        self.assertEqual(ms_q1.criteria, {"true": "Yes", "false": "No"})
        tr_q1 = next(
            q for q in sp_questions_seen[0] if q.key == "candidate_1_too_repetitive"
        )
        self.assertEqual(tr_q1.qtype, "noul")
        self.assertEqual(
            tr_q1.criteria,
            {
                "true": "Yes, it is too repetitive.",
                "false": "No, it is not too repetitive.",
            },
        )
        cands_b1 = sp_states_seen[0]["superposition_candidates"]
        self.assertIn("C3/f2", cands_b1["candidate_1"]["summary"])
        self.assertIn("E3/f2", cands_b1["candidate_2"]["summary"])
        self.assertIn("G3/f2", cands_b1["candidate_3"]["summary"])

        # Beat 1 collapsed to Candidate 2 (E3, E4 on 1, F4 on 1a) and recorded it in composition_so_far for Beat 2!
        comp_on_b2 = sp_states_seen[1]["composition_so_far"]
        self.assertEqual(comp_on_b2["total_beats_recorded"], 1)
        self.assertIn("E3/f2:quarter", comp_on_b2["timeline"])
        self.assertIn("E4/f1:dotted_eighth", comp_on_b2["timeline"])
        self.assertIn("F4/f3:sixteenth", comp_on_b2["timeline"])

        # Beat 2 collapsed to Candidate 3 (A2 and C5) via tie-breaker!
        playing_b2 = [
            s
            for s in snapshots
            if s.status == "playing"
            and s.current_stage == "Playing"
            and s.subdivision_label == "2"
        ]
        self.assertTrue(playing_b2)
        self.assertEqual(
            {(n.hand, n.finger, n.note_name) for n in playing_b2[0].active_notes},
            {("LH", 4, "A2"), ("RH", 5, "C5")},
        )
        self.assertAlmostEqual(playing_b2[0].superposition_score, 0.88, places=2)
        self.assertEqual(playing_b2[0].composition_beats_count, 2)
        self.assertTrue(any(d.stage == "Super-Positioning" for d in decisions))

    def test_superposition_discard_and_retry_when_sound_good_no(self) -> None:
        # Attempt 1: plays C3 / E4, all candidates have sound_good == "no" -> discarded!
        # Attempt 2: plays G2 / G4, candidate 1 has sound_good == "yes" & makes_sense == 0.92 -> accepted!
        call1_states: list[dict] = []
        call2_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                call1_states.append(dict(state))
                if len(call1_states) == 1:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        lh_fingers="f2",
                        rh_pattern="quarter_on_1",
                        rh_fingers="f3",
                    )
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f4",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f5",
                )
            if "is_song_done" in keys:
                call2_states.append(dict(state))
                if len(call2_states) == 1:
                    return {
                        "s0_lh_f2_pitch": _choice("s0_lh_f2_pitch", "C3"),
                        "s0_lh_f2_duration": _choice("s0_lh_f2_duration", "quarter"),
                        "lh_articulation": _choice("lh_articulation", "legato"),
                        "lh_dynamic": _choice("lh_dynamic", "mp"),
                        "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                        "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.95),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "s0_lh_f4_pitch": _choice("s0_lh_f4_pitch", "G2"),
                    "s0_lh_f4_duration": _choice("s0_lh_f4_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f5_pitch": _choice("s0_rh_f5_pitch", "G4"),
                    "s0_rh_f5_duration": _choice("s0_rh_f5_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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

        # Call 1 and Call 2 both ran twice!
        self.assertEqual(len(call1_states), 2)
        self.assertEqual(len(call2_states), 2)
        self.assertEqual(call1_states[0]["rejected_attempts"], [])
        self.assertEqual(len(call1_states[1]["rejected_attempts"]), 1)
        self.assertIn(
            "sound_good=no", call1_states[1]["rejected_attempts"][0]["reason"]
        )
        self.assertIn(
            "C3/f2", call1_states[1]["rejected_attempts"][0]["summary"]
        )
        self.assertEqual(len(call2_states[1]["rejected_attempts"]), 1)

        # Attempt 1 was NOT committed to _planned_composition_history; only Attempt 2 was committed!
        self.assertEqual(len(engine._planned_composition_history), 1)
        committed = engine._planned_composition_history[0]
        self.assertNotIn("C3/f2", committed["summary"])
        self.assertIn("G2/f4", committed["summary"])
        self.assertIn("G4/f5", committed["summary"])
        self.assertEqual(committed["superposition_retries"], 1)
        self.assertEqual(committed["sound_good_verdict"], "yes")

        playing = [
            s
            for s in snapshots
            if s.status == "playing" and s.current_stage == "Playing"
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

    def test_superposition_discard_and_retry_when_makes_sense_below_threshold(
        self,
    ) -> None:
        # Attempt 1: sound_good == "yes" for all candidates, but makes_sense < 0.5 -> rejected ("makes_sense=no")!
        # Attempt 2: sound_good == "yes" and makes_sense == 0.89 -> accepted!
        call1_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                call1_states.append(dict(state))
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f3",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f2",
                )
            if "is_song_done" in keys:
                pitch_rh = "D4" if len(call1_states) == 1 else "E4"
                return {
                    "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "C3"),
                    "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", pitch_rh),
                    "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(call1_states), 2)
        self.assertIn(
            "makes_sense=no", call1_states[1]["rejected_attempts"][0]["reason"]
        )
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertIn("E4/f2", engine._planned_composition_history[0]["summary"])
        self.assertEqual(
            engine._planned_composition_history[0]["superposition_retries"], 1
        )

    def test_superposition_yes_with_resolution_tension_and_resolution_lifecycle(
        self,
    ) -> None:
        # max_tension_beats=1:
        # Beat 1: sound_good="yes_with_resolution", makes_sense=0.90 -> accepted, unresolved_tension_beats becomes 1!
        # Beat 2 attempt 1: sound_good="yes_with_resolution", makes_sense=0.90 -> rejected ("tension_cap_reached")!
        # Beat 2 attempt 2: sound_good="yes", makes_sense=0.93 -> accepted, resolves unresolved_tension_beats back to 0!
        beat2_call1_states: list[dict] = []
        sp_calls = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                if state["beat"] == 2.0:
                    beat2_call1_states.append(dict(state))
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f5",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f3",
                )
            if "is_song_done" in keys:
                is_b2 = state["beat"] == 2.0
                rh_note = (
                    "F#4"
                    if not is_b2
                    else ("B4" if len(beat2_call1_states) == 1 else "G4")
                )
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", rh_note),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95 if is_b2 else 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                if sp_calls["n"] == 1:
                    # Beat 1: yes_with_resolution is allowed (0 < 1)
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.90, 2: 0.30, 3: 0.30},
                        verdicts={
                            1: "yes_with_resolution",
                            2: "no",
                            3: "no",
                        },
                    )
                if sp_calls["n"] == 2:
                    # Beat 2 attempt 1: yes_with_resolution rejected (1 == max_tension_beats)
                    return self._superposition_answers(
                        winner=1,
                        scores={1: 0.90, 2: 0.85, 3: 0.80},
                        verdicts={
                            1: "yes_with_resolution",
                            2: "yes_with_resolution",
                            3: "yes_with_resolution",
                        },
                    )
                # Beat 2 attempt 2: yes resolves tension back to 0!
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.93, 2: 0.40, 3: 0.40},
                    verdicts={1: "yes", 2: "no", 3: "no"},
                )
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        setattr(cfg, "max_tension_beats", 1)
        setattr(cfg, "superposition_max_retries", 2)
        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Beat 2 Call 1 ran twice: attempt 1 saw unresolved_tension_beats == 1 and tension_origin;
        # attempt 2 saw tension_cap_reached in rejected_attempts!
        self.assertEqual(len(beat2_call1_states), 2)
        self.assertEqual(beat2_call1_states[0]["unresolved_tension_beats"], 1)
        self.assertIn("F#4/f3", beat2_call1_states[0]["tension_origin"])
        self.assertIn(
            "tension_cap_reached",
            beat2_call1_states[1]["rejected_attempts"][0]["reason"],
        )

        # History has 2 committed beats: Beat 1 (tension=1, retries=0) and Beat 2 (tension=0, retries=1)!
        self.assertEqual(len(engine._planned_composition_history), 2)
        b1_hist, b2_hist = engine._planned_composition_history
        self.assertEqual(b1_hist["unresolved_tension_beats"], 1)
        self.assertEqual(b1_hist["superposition_retries"], 0)
        self.assertEqual(b1_hist["sound_good_verdict"], "yes_with_resolution")
        self.assertEqual(b2_hist["unresolved_tension_beats"], 0)
        self.assertEqual(b2_hist["superposition_retries"], 1)
        self.assertEqual(b2_hist["sound_good_verdict"], "yes")
        self.assertIn("G4/f3", b2_hist["summary"])

    def test_superposition_max_retries_fallback_stops_cleanly(self) -> None:
        # When every attempt returns sound_good == "no", stops after superposition_max_retries + 1 attempts.
        sp_calls = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f5",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f3",
                )
            if "is_song_done" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                sp_calls["n"] += 1
                return self._superposition_answers(
                    winner=1,
                    scores={1: 0.30, 2: 0.20, 3: 0.10},
                    verdicts={1: "no", 2: "no", 3: "no"},
                )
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
        # superposition_max_retries=2 -> 3 total attempts (initial + 2 retries)
        self.assertEqual(sp_calls["n"], 3)
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertEqual(
            engine._planned_composition_history[0]["superposition_retries"], 2
        )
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
        # Keeps opening 4 beats (M1B1..M1B4) as thematic motif anchor + 2 most recent beats (M3B1, M3B2)!
        included_positions = [(b["measure"], b["beat"]) for b in ctx["beats"]]
        self.assertEqual(
            included_positions,
            [(1, 1), (1, 2), (1, 3), (1, 4), (3, 1), (3, 2)],
        )

        # Now enforce tight max_chars=512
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

    def test_composition_continues_past_16_measures_and_ends_when_model_decides_done(
        self,
    ) -> None:
        # Verify there is NO measure limit cap: when is_song_done < 0.5, composition continues past
        # measure 16 into measure 18, and stops immediately on the beat where is_song_done >= 0.5 (e.g. 0.55).
        measures_seen: list[int] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "2/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "minimalist_pulse"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                measures_seen.append(int(state["measure"]))
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f5",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f3",
                )
            if "is_song_done" in keys:
                # End immediately on Measure 18 Beat 1 with noul=0.55 (>= 0.5)
                done_score = 0.55 if int(state["measure"]) >= 18 else 0.10
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f3_pitch": _choice("s0_rh_f3_pitch", "E4"),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", done_score),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        # Before start, bpm is undecided (0)
        self.assertEqual(engine._snapshot().bpm, 0)

        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(final_snap.bpm, 124)
        self.assertIn(17, measures_seen)
        self.assertIn(18, measures_seen)
        self.assertEqual(max(measures_seen), 18)

    def test_per_finger_noul_questions_beat1_fallback_and_composition_played_so_far(
        self,
    ) -> None:
        # Beat 1: LH chooses quarter_on_1 and all 5 LH finger noul probabilities are 0.24..0.39
        #         (sum = 1.60 -> round = 2) -> LH plays top 2 fingers (f5=0.39, f3=0.37) instead of turning into a rest!
        #         RH chooses quarter_on_1 with sub-0.5 finger nouls (sum = 1.31 -> round = 1, max f2=0.46) -> RH plays f2 (E4 for half=2.0b).
        # Beat 2: RH f2 is held, so rh_f2_play is excluded from Call 1;
        #         LH chooses hold_or_rest -> LH rests while RH f4 (0.88) plays G4!
        call1_states: list[dict] = []
        call1_key_lists: list[list[str]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            self.assertEqual(next(iter(state.keys())), "composition_played_so_far")
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                call1_states.append(dict(state))
                call1_key_lists.append([q.key for q in questions])
                if len(call1_states) == 1:
                    return self._grid_answers(
                        lh_pattern="quarter_on_1",
                        rh_pattern="quarter_on_1",
                        lh_finger_nouls={5: 0.39, 4: 0.24, 3: 0.37, 2: 0.28, 1: 0.32},
                        rh_finger_nouls={1: 0.20, 2: 0.46, 3: 0.35, 4: 0.18, 5: 0.12},
                    )
                return self._grid_answers(
                    lh_pattern="hold_or_rest",
                    rh_pattern="quarter_on_1",
                    lh_finger_nouls={5: 0.22, 4: 0.10, 3: 0.15, 2: 0.12, 1: 0.18},
                    rh_finger_nouls={1: 0.10, 3: 0.15, 4: 0.88, 5: 0.12},
                )
            if "is_song_done" in keys:
                if len(call1_states) == 1:
                    # Top 2 LH fingers (f5=0.39, f3=0.37) and top 1 RH finger (f2=0.46) must be asked!
                    self.assertIn("s0_lh_f5_pitch", keys)
                    self.assertIn("s0_lh_f3_pitch", keys)
                    self.assertNotIn("s0_lh_f4_pitch", keys)
                    self.assertNotIn("s0_lh_f2_pitch", keys)
                    self.assertNotIn("s0_lh_f1_pitch", keys)
                    self.assertIn("s0_rh_f2_pitch", keys)
                    return {
                        "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C2"),
                        "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                        "s0_lh_f3_pitch": _choice("s0_lh_f3_pitch", "G2"),
                        "s0_lh_f3_duration": _choice("s0_lh_f3_duration", "quarter"),
                        "lh_articulation": _choice("lh_articulation", "legato"),
                        "lh_dynamic": _choice("lh_dynamic", "mp"),
                        "s0_rh_f2_pitch": _choice("s0_rh_f2_pitch", "E4"),
                        "s0_rh_f2_duration": _choice("s0_rh_f2_duration", "half"),
                        "rh_articulation": _choice("rh_articulation", "legato"),
                        "rh_dynamic": _choice("rh_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                self.assertNotIn("s0_lh_f5_pitch", keys)
                self.assertIn("s0_rh_f4_pitch", keys)
                return {
                    "s0_rh_f4_pitch": _choice("s0_rh_f4_pitch", "G4"),
                    "s0_rh_f4_duration": _choice("s0_rh_f4_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(call1_states), 2)
        self.assertEqual(
            call1_states[0]["composition_played_so_far"],
            "Start of composition (no notes played yet).",
        )
        self.assertIn("C2/f5:quarter", call1_states[1]["composition_played_so_far"])
        self.assertIn("G2/f3:quarter", call1_states[1]["composition_played_so_far"])
        self.assertIn("E4/f2:half", call1_states[1]["composition_played_so_far"])
        self.assertIn("rh_f2_play", call1_key_lists[0])
        self.assertNotIn("rh_f2_play", call1_key_lists[1])

    def test_superposition_discard_and_retry_when_too_repetitive(self) -> None:
        # Attempt 1: all candidates have sound_good="yes" and makes_sense=0.90,
        #            but candidate_i_too_repetitive >= 0.5 -> rejected ("too_repetitive=yes")!
        # Attempt 2: candidate_1 has too_repetitive=0.75 (rejected), candidate_2 has too_repetitive=0.12 (accepted)!
        call1_states: list[dict] = []
        sp_attempts = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "lh_rhythm_pattern" in keys:
                call1_states.append(dict(state))
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    lh_fingers="f5",
                    rh_pattern="quarter_on_1",
                    rh_fingers="f3",
                )
            if "is_song_done" in keys:
                return {
                    "s0_lh_f5_pitch": _choice("s0_lh_f5_pitch", "C3"),
                    "s0_lh_f5_duration": _choice("s0_lh_f5_duration", "quarter"),
                    "lh_articulation": _choice("lh_articulation", "legato"),
                    "lh_dynamic": _choice("lh_dynamic", "mp"),
                    "s0_rh_f3_pitch": DecisionAnswer(
                        key="s0_rh_f3_pitch",
                        qtype="choice",
                        choice="E4",
                        probabilities={"E4": 0.55, "G4": 0.30, "A4": 0.15},
                        confidence=0.55,
                    ),
                    "s0_rh_f3_duration": _choice("s0_rh_f3_duration", "quarter"),
                    "rh_articulation": _choice("rh_articulation", "legato"),
                    "rh_dynamic": _choice("rh_dynamic", "mf"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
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
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(call1_states), 2)
        rej = call1_states[1]["rejected_attempts"][0]
        self.assertIn("too_repetitive=yes", rej["reason"])
        self.assertTrue(all(c["reason"] == "too_repetitive=yes" for c in rej["candidates"]))
        # On Attempt 2, Candidate 1 was rejected as too_repetitive=0.78, so Candidate 2 (G4) won!
        self.assertEqual(len(engine._planned_composition_history), 1)
        self.assertIn("G4/f3", engine._planned_composition_history[0]["summary"])
        self.assertEqual(
            engine._planned_composition_history[0]["superposition_retries"], 1
        )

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

        # 1. Deterministic (sampling_temperature = 0.0): always returns argmax ("C4")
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

        # 2. Weighted sampling (sampling_temperature = 1.0, sampling_top_p = 0.90):
        #    samples both "C4" (0.55) and "E4" (0.38, cumulative 0.93 >= 0.90),
        #    while filtering out tail option "G4" (0.07).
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

        # 3. Per-finger Bernoulli sampling when sampling_temperature > 0.0 vs 0.0:
        finger_ans = _noul("rh_f3_play", 0.40)
        self.assertEqual(engine_det._select_finger_play(finger_ans), (False, 0.40))
        bernoulli_draws = [
            engine_sample._select_finger_play(finger_ans)[0] for _ in range(100)
        ]
        self.assertIn(True, bernoulli_draws)
        self.assertIn(False, bernoulli_draws)


if __name__ == "__main__":
    unittest.main()
