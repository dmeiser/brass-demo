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
        max_measures: int = 8,
        prebuffer_events: int = 2,
        queue_maxsize: int = 12,
    ) -> AppConfig:
        # High BPM keeps cooperative timed sleeps quick in unit tests.
        return AppConfig(
            default_bpm=240,
            max_measures=max_measures,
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
    ) -> dict[str, DecisionAnswer]:
        return {
            "lh_rhythm_pattern": _choice("lh_rhythm_pattern", lh_pattern),
            "rh_rhythm_pattern": _choice("rh_rhythm_pattern", rh_pattern),
            "lh_fingers": _choice("lh_fingers", lh_fingers),
            "rh_fingers": _choice("rh_fingers", rh_fingers),
            "lh_action": _choice("lh_action", lh_action),
            "rh_action": _choice("rh_action", rh_action),
            "sustain_pedal": _choice("sustain_pedal", sustain),
            "soft_pedal": _choice("soft_pedal", soft),
        }

    def test_full_lifecycle_setup_pickup_batched_calls_rest_and_done(self) -> None:
        # Scripted 16th-note beat-batched sequence (<=2 HTTP calls per 4-tick beat!):
        # Setup: G major, 4/4, 124 BPM, RH Treble, LH Bass, pickup_anacrusis, opening_dynamic=mf
        # Beat 1 (M0 B4.0 -> 4, 4e, 4&, 4a): RH quarter_on_1 f1 (C4 quarter -> holds all 4 ticks -> M1 B1.0)
        # Beat 2 (M1 B1.0 -> 1, 1e, 1&, 1a): LH quarter_on_1 f5 (C3 dotted_eighth=0.75b),
        #         RH two_eighths f3_f4 chord_roll -> s0 RH f3 (E4 eighth=0.5b), s2 (1&) RH f4 (G4 eighth=0.5b), sustain+soft down
        # Beat 3 (M1 B2.0 -> 2, 2e, 2&, 2a): both hold_or_rest -> Rest Beat damp_all -> is_song_done = 0.95
        beat_idx = {"n": 0}
        setup_keys_seen: set[str] = set()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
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
                    "lh_fingers",
                    "rh_fingers",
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
                # Primary grip questions must not dilute probabilities with hold_or_rest when free fingers exist.
                for fkey in ("lh_fingers", "rh_fingers"):
                    fq = next(q for q in questions if q.key == fkey)
                    self.assertNotIn("hold_or_rest", fq.criteria)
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
        # 1 setup call + 2 calls per beat * 3 beats = 7 total HTTP calls for 12 sixteenth ticks!
        self.assertEqual(len(client.calls), 7)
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

        playing_snaps = [s for s in snapshots if s.status == "playing" and s.active_notes]
        # Verify Beat 1 started on pickup measure 0, beat 4.0 ("4")!
        self.assertEqual(playing_snaps[0].measure, 0)
        self.assertAlmostEqual(playing_snaps[0].beat, 4.0, places=2)
        self.assertEqual(playing_snaps[0].subdivision_index, 0)
        self.assertEqual(playing_snaps[0].subdivision_label, "4")
        self.assertEqual(playing_snaps[0].lh_technique, "rest")
        self.assertEqual(playing_snaps[0].rh_technique, "single_note")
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
        span_triggered = {"called": False}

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
                lh_f_q = next(q for q in questions if q.key == "lh_fingers")
                self.assertNotIn("f5", lh_f_q.criteria)
                self.assertNotIn("f5_f3_f1", lh_f_q.criteria)
                return self._grid_answers(
                    rh_pattern="quarter_on_1",
                    rh_fingers="f4",
                    sustain="down",
                )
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
        # Beat 1 (4 ticks in 2 HTTP calls):
        # - LH quarter_on_1 f5_f1 (C2, C3, half=2.0b) holds across Beat 1 AND Beat 2!
        # - RH four_sixteenths f1_f2_f3_f5 chord_roll -> walks f1 (s0: C4 half=2.0b!), f2 (s1: D4 16th),
        #   f3 (s2: E4 16th), f5 (s3: G4 16th) across 1, 1e, 1&, 1a!
        # Beat 2 (4 ticks in 2 HTTP calls):
        # - LH holds C2/C3; RH syncopated_offbeat (2e, 2a) requests f2 (free!) / and let's test f1 conflict:
        #   Actually RH f1 (C4 half) is still held on Beat 2, so lh_fingers/rh_fingers excludes f1,
        #   OR if Beat 1 s2 held f2 (E4 dotted_eighth=0.75b) while Beat 2 s1 strikes f2 (or f3):
        #   Let's have Beat 1 s2 play f3 (E4 quarter=1.0b -> still held on Beat 2 s0 & s1!),
        #   and Beat 2 syncopated_offbeat f2_f3 (chord_roll) requests f3 on Beat 2 s3? Wait: on Beat 2 start,
        #   f3 is held so rh_fingers picks f2, and on s1 (2e) & s3 (2a) plays E4/F4!
        #   Also verify four_sixteenths, syncopated_offbeat, step_beats == 0.25, and <= 2 calls per beat!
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
        # 1 setup + 2 calls * 2 beats = 5 total calls for 8 sixteenth ticks!
        self.assertEqual(len(client.calls), 5)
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
            default_bpm=124,
            max_measures=8,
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
                default_bpm=72,
                max_measures=16,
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

    def test_voice_role_hints_and_harmonious_collision_fallback(self) -> None:
        pitch_instructions: dict[str, str] = {}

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
                    lh_fingers="f5_f1",
                    rh_fingers="f3",
                )
            if "s0_lh_f5_pitch" in keys:
                for q in questions:
                    if q.key.endswith("_pitch"):
                        pitch_instructions[q.key] = q.instructions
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
        # 1 setup + 2 calls for the beat!
        self.assertEqual(len(client.calls), 3)

        self.assertIn("lowest bass root", pitch_instructions["s0_lh_f5_pitch"])
        self.assertIn("upper bass/tenor", pitch_instructions["s0_lh_f1_pitch"])
        self.assertIn("top melody line", pitch_instructions["s0_rh_f3_pitch"])
        self.assertNotEqual(
            pitch_instructions["s0_lh_f5_pitch"], pitch_instructions["s0_lh_f1_pitch"]
        )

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
        # 1 setup + 2 calls for the 6-finger chord!
        self.assertEqual(len(client.calls), 3)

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
                default_bpm=96,
                max_measures=8,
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
        # Already rolled in Call 1 -> Hand-Span Gate is NOT called (1 setup + 2 calls = 3)!
        self.assertEqual(len(client.calls), 3)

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
                lh_f_q = next(q for q in questions if q.key == "lh_fingers")
                beat2_lh_finger_options.extend(lh_f_q.criteria.keys())
                return self._grid_answers(
                    lh_pattern="quarter_on_1",
                    rh_pattern="quarter_on_1",
                    lh_fingers="f3_f1",
                    rh_fingers="f4",
                )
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
        # f5 is held, so no option using f5 may be offered in lh_fingers on Beat 2!
        self.assertTrue(all("f5" not in opt for opt in beat2_lh_finger_options))
        self.assertIn("f3_f1", beat2_lh_finger_options)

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

    def test_single_note_varied_fingering_and_action_reconciliation(self) -> None:
        # Verify lh_action/rh_action ONLY expose the 3 multi-finger execution styles,
        # lh_fingers/rh_fingers exclude hold_or_rest, and consecutive f1 varies to f3!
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
                for fkey in ("lh_fingers", "rh_fingers"):
                    fq = next(item for item in questions if item.key == fkey)
                    self.assertNotIn("hold_or_rest", fq.criteria)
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
                    ans = self._grid_answers(rh_pattern="quarter_on_1")
                    ans["rh_fingers"] = DecisionAnswer(
                        key="rh_fingers",
                        qtype="choice",
                        choice="f1",
                        probabilities={"f1": 0.42, "f3": 0.34, "f2": 0.15},
                        confidence=0.42,
                    )
                    return ans
                return self._grid_answers(
                    rh_pattern="quarter_on_1",
                    rh_fingers="f4",
                )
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


if __name__ == "__main__":
    unittest.main()
