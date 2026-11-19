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

        ev = ScheduledEvent(event_index=1, is_ending=True)
        self.assertEqual(ev.event_index, 1)
        self.assertTrue(ev.is_ending)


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
        queue_maxsize: int = 6,
    ) -> AppConfig:
        # High BPM keeps cooperative timed sleeps quick in unit tests.
        return AppConfig(
            default_bpm=240,
            max_measures=max_measures,
            audio_enabled=False,
            prebuffer_events=prebuffer_events,
            queue_maxsize=queue_maxsize,
        )

    def test_full_lifecycle_setup_pickup_batched_calls_rest_and_done(self) -> None:
        # Scripted sequence (<=2 HTTP calls per event!):
        # Setup: G major, 4/4, 124 BPM, RH Treble, LH Bass, pickup_anacrusis, opening_dynamic=mf
        # Event 1 (M0 B4.0): 1 note (melody_only_rh -> RH C4 quarter -> advances to M1 B1.0)
        # Event 2 (M1 B1.0): 2 notes (balanced_both_hands -> LH C3 eighth, RH E4 eighth) with sustain+soft down
        # Event 3 (M1 B1.5): 0 notes (Rest eighth, damp_all) -> bundled with is_song_done = 0.95
        event_idx = {"n": 0}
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
            if "note_count" in keys:
                self.assertEqual(
                    keys,
                    {"note_count", "hand_balance", "sustain_pedal", "soft_pedal"},
                )
                event_idx["n"] += 1
                if event_idx["n"] == 1:
                    return {
                        "note_count": _choice("note_count", "1"),
                        "hand_balance": _choice("hand_balance", "melody_only_rh"),
                        "sustain_pedal": _choice("sustain_pedal", "up"),
                        "soft_pedal": _choice("soft_pedal", "up"),
                    }
                if event_idx["n"] == 2:
                    return {
                        "note_count": _choice("note_count", "2"),
                        "hand_balance": _choice("hand_balance", "balanced_both_hands"),
                        "sustain_pedal": _choice("sustain_pedal", "down"),
                        "soft_pedal": _choice("soft_pedal", "down"),
                    }
                return {
                    "note_count": _choice("note_count", "0"),
                    "hand_balance": _choice("hand_balance", "balanced_both_hands"),
                    "sustain_pedal": _choice("sustain_pedal", "down"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "rest_duration" in keys:
                self.assertIn("is_song_done", keys)
                self.assertIn("navigation_direction", keys)
                return {
                    "rest_duration": _choice("rest_duration", "eighth"),
                    "rest_behavior": _choice("rest_behavior", "damp_all"),
                    "is_song_done": _noul("is_song_done", 0.95),
                    "navigation_direction": _choice("navigation_direction", "cadence_approach"),
                }
            if "note_1_pitch" in keys:
                done_q = next(q for q in questions if q.key == "is_song_done")
                self.assertEqual(done_q.qtype, "noul")
                self.assertIsInstance(done_q.criteria, dict)
                self.assertIn("true", done_q.criteria)
                self.assertIn("false", done_q.criteria)
                if event_idx["n"] == 1:
                    return {
                        "note_1_pitch": _choice("note_1_pitch", "C4"),
                        "note_1_duration": _choice("note_1_duration", "quarter"),
                        "note_1_articulation": _choice("note_1_articulation", "legato"),
                        "note_1_dynamic": _choice("note_1_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C3"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "tenuto"),
                    "note_1_dynamic": _choice("note_1_dynamic", "f"),
                    "note_2_pitch": _choice("note_2_pitch", "E4"),
                    "note_2_duration": _choice("note_2_duration", "eighth"),
                    "note_2_articulation": _choice("note_2_articulation", "legato"),
                    "note_2_dynamic": _choice("note_2_dynamic", "mf"),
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
        # 1 setup call + 2 calls per event * 3 events = 7 total HTTP calls!
        self.assertEqual(len(client.calls), 7)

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
        # Verify Event 1 started on pickup measure 0, beat 4.0!
        self.assertEqual(playing_snaps[0].measure, 0)
        self.assertAlmostEqual(playing_snaps[0].beat, 4.0, places=2)
        self.assertTrue(any(len(s.active_notes) == 1 and s.active_notes[0].note_name == "C4" for s in playing_snaps))
        self.assertTrue(
            any(
                len(s.active_notes) == 2
                and {n.note_name for n in s.active_notes} == {"C3", "E4"}
                and s.pedals.sustain
                and s.pedals.soft
                for s in playing_snaps
            )
        )
        # Verify Rest damped pedal-sustained notes cleanly.
        rest_snaps = [s for s in snapshots if s.status == "playing" and not s.active_notes and not s.pedals.sustain]
        self.assertTrue(rest_snaps)

    def test_beat_1_never_offers_rest_and_no_consecutive_rests(self) -> None:
        # Event 1 (beat 1): "0" MUST NOT be offered in note_count.criteria.
        # Event 2 (after note): "0" IS offered -> choose rest ("0").
        # Event 3 (after rest): "0" MUST NOT be offered again (prevents consecutive rests).
        event_idx = {"n": 0}
        note_count_options_per_event: list[list[str]] = []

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
            if "note_count" in keys:
                nc_q = next(q for q in questions if q.key == "note_count")
                note_count_options_per_event.append(list(nc_q.criteria.keys()))
                event_idx["n"] += 1
                if event_idx["n"] == 2:
                    return {
                        "note_count": _choice("note_count", "0"),
                        "hand_balance": _choice("hand_balance", "balanced_both_hands"),
                        "sustain_pedal": _choice("sustain_pedal", "up"),
                        "soft_pedal": _choice("soft_pedal", "up"),
                    }
                return {
                    "note_count": _choice("note_count", "1"),
                    "hand_balance": _choice("hand_balance", "right_hand_lead"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "rest_duration" in keys:
                return {
                    "rest_duration": _choice("rest_duration", "eighth"),
                    "rest_behavior": _choice("rest_behavior", "hold_ringing"),
                    "is_song_done": _noul("is_song_done", 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            if "note_1_pitch" in keys:
                return {
                    "note_1_pitch": _choice("note_1_pitch", "E4"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mp"),
                    "is_song_done": _noul("is_song_done", 0.95 if event_idx["n"] >= 3 else 0.1),
                    "navigation_direction": _choice("navigation_direction", "next_beat"),
                }
            raise AssertionError(f"Unexpected batch: {keys}")

        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(note_count_options_per_event), 3)
        self.assertNotIn("0", note_count_options_per_event[0])
        self.assertIn("0", note_count_options_per_event[1])
        self.assertNotIn("0", note_count_options_per_event[2])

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
            if "note_count" in keys:
                return {
                    "note_count": _choice("note_count", "2"),
                    "hand_balance": _choice("hand_balance", "balanced_both_hands"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                for q in questions:
                    if q.key.endswith("_pitch"):
                        pitch_criteria_seen[q.key] = dict(q.criteria)
                return {
                    "note_1_pitch": _choice("note_1_pitch", "G5"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "f"),
                    "note_2_pitch": _choice("note_2_pitch", "G2"),
                    "note_2_duration": _choice("note_2_duration", "eighth"),
                    "note_2_articulation": _choice("note_2_articulation", "legato"),
                    "note_2_dynamic": _choice("note_2_dynamic", "mf"),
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
        self.assertIn("G5", pitch_criteria_seen["note_1_pitch"])
        self.assertIn("C6", pitch_criteria_seen["note_1_pitch"])
        self.assertNotIn("C2", pitch_criteria_seen["note_1_pitch"])

        # RH in Bass clef -> C2..C4
        self.assertIn("C2", pitch_criteria_seen["note_2_pitch"])
        self.assertIn("G2", pitch_criteria_seen["note_2_pitch"])
        self.assertNotIn("C6", pitch_criteria_seen["note_2_pitch"])

        playing = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 2]
        self.assertTrue(playing)
        by_hand = {n.hand: n.note_name for n in playing[0].active_notes}
        self.assertEqual(by_hand, {"LH": "G5", "RH": "G2"})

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
            if "note_count" in keys:
                # Put both notes in LH via bass_only_lh so span C2..C4 = 24 semitones (>12)!
                return {
                    "note_count": _choice("note_count", "2"),
                    "hand_balance": _choice("hand_balance", "bass_only_lh"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C2"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "f"),
                    "note_2_pitch": _choice("note_2_pitch", "C4"),
                    "note_2_duration": _choice("note_2_duration", "eighth"),
                    "note_2_articulation": _choice("note_2_articulation", "legato"),
                    "note_2_dynamic": _choice("note_2_dynamic", "mf"),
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

    def test_polyphonic_overlapping_durations_and_pedal_sustain(self) -> None:
        # Event 1: LH plays C3 (half = 2.0 beats), RH plays E4 (eighth = 0.5 beats), sustain up.
        # After Event 1 step (0.5 beats), E4 lifts (rh_free_fingers == 5) while C3 stays held (remaining=1.5, lh_free_fingers=4)!
        # Event 2: RH plays G4 (eighth = 0.5 beats), sustain down.
        event_idx = {"n": 0}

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
            if "note_count" in keys:
                event_idx["n"] += 1
                if event_idx["n"] == 1:
                    return {
                        "note_count": _choice("note_count", "2"),
                        "hand_balance": _choice("hand_balance", "balanced_both_hands"),
                        "sustain_pedal": _choice("sustain_pedal", "up"),
                        "soft_pedal": _choice("soft_pedal", "up"),
                    }
                # On event 2, LH has 4 free fingers, RH has 5 free fingers!
                self.assertEqual(state["lh_free_fingers"], 4)
                self.assertEqual(state["rh_free_fingers"], 5)
                return {
                    "note_count": _choice("note_count", "1"),
                    "hand_balance": _choice("hand_balance", "melody_only_rh"),
                    "sustain_pedal": _choice("sustain_pedal", "down"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                if event_idx["n"] == 1:
                    return {
                        "note_1_pitch": _choice("note_1_pitch", "C3"),
                        "note_1_duration": _choice("note_1_duration", "half"),
                        "note_1_articulation": _choice("note_1_articulation", "tenuto"),
                        "note_1_dynamic": _choice("note_1_dynamic", "mf"),
                        "note_2_pitch": _choice("note_2_pitch", "E4"),
                        "note_2_duration": _choice("note_2_duration", "eighth"),
                        "note_2_articulation": _choice("note_2_articulation", "legato"),
                        "note_2_dynamic": _choice("note_2_dynamic", "mf"),
                        "is_song_done": _noul("is_song_done", 0.1),
                        "navigation_direction": _choice("navigation_direction", "next_beat"),
                    }
                return {
                    "note_1_pitch": _choice("note_1_pitch", "G4"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mf"),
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

        poly_release_snaps = [
            s
            for s in snapshots
            if s.current_stage == "Polyphonic Release"
            and len(s.active_notes) == 1
            and s.active_notes[0].note_name == "C3"
        ]
        self.assertTrue(poly_release_snaps)
        self.assertAlmostEqual(poly_release_snaps[0].active_notes[0].remaining_beats, 1.5, places=3)
        self.assertEqual(poly_release_snaps[0].lh_free_fingers, 4)
        self.assertEqual(poly_release_snaps[0].rh_free_fingers, 5)

        pedal_sustained_snaps = [
            s
            for s in snapshots
            if s.current_stage == "Polyphonic Release"
            and any(n.note_name == "G4" and n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertTrue(pedal_sustained_snaps)
        self.assertEqual(pedal_sustained_snaps[0].rh_free_fingers, 5)

    def test_producer_consumer_prebuffer_and_gapless_queued_playback(self) -> None:
        # Prebuffer 3 events; inject a 0.28s delay on Event #4's HTTP decision.
        # Verify buffering completes with 3 pre-decided events, Event 1..3 play in tempo
        # without waiting for Event #4's slow decision, and queued_events populates!
        event_idx = {"n": 0}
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
            if "note_count" in keys:
                event_idx["n"] += 1
                if event_idx["n"] <= 3:
                    time.sleep(0.03)
                elif event_idx["n"] == 4:
                    time.sleep(0.28)
                return {
                    "note_count": _choice("note_count", "1"),
                    "hand_balance": _choice("hand_balance", "melody_only_rh"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C4"),
                    "note_1_duration": _choice("note_1_duration", "sixteenth"),
                    "note_1_articulation": _choice("note_1_articulation", "staccato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mp"),
                    "is_song_done": _noul("is_song_done", 0.95 if event_idx["n"] >= 4 else 0.1),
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
            prebuffer_events=3,
            queue_maxsize=8,
        )
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=on_state,
        )
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(strike_times), 4)

        buffering_snaps = [s for s in snapshots if s.status == "buffering"]
        self.assertTrue(buffering_snaps)
        self.assertTrue(any(s.prebuffer_target == 3 for s in buffering_snaps))

        # When Event 1 strikes, Events 2 and 3 are already queued ahead (>= 2)!
        playing_strikes = [
            s for s in snapshots if s.status == "playing" and s.current_stage == "Playing"
        ]
        self.assertGreaterEqual(playing_strikes[0].queued_events, 2)

        # Consecutive pre-buffered events 1 -> 2 -> 3 play cleanly in ~0.121s each (total < 0.35s),
        # completely unaffected by Event 4's 0.28s HTTP delay!
        gap_1_to_3 = strike_times[2] - strike_times[0]
        self.assertLess(gap_1_to_3, 0.35)

    def test_stop_mid_play_cancels_both_threads_and_drains_queue(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "72"),  # Whole note = 3.33 seconds
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                    "rh_clef": _choice("rh_clef", "Treble"),
                    "lh_clef": _choice("lh_clef", "Bass"),
                    "pickup_measure": _choice("pickup_measure", "beat_1"),
                    "opening_dynamic": _choice("opening_dynamic", "mp"),
                }
            if "note_count" in keys:
                return {
                    "note_count": _choice("note_count", "1"),
                    "hand_balance": _choice("hand_balance", "melody_only_rh"),
                    "sustain_pedal": _choice("sustain_pedal", "down"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C4"),
                    "note_1_duration": _choice("note_1_duration", "whole"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mf"),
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
                queue_maxsize=6,
            ),
            on_state=on_state,
        )

        engine.start()
        self.assertTrue(playing_started.wait(timeout=2.0), "Engine never entered playing state")
        t0 = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 0.5)
        self.assertFalse(engine.is_running())
        self.assertEqual(engine._event_queue.qsize(), 0)
        self.assertEqual(snapshots[-1].status, "idle")
        self.assertEqual(snapshots[-1].active_notes, [])
        self.assertFalse(snapshots[-1].pedals.sustain)
        self.assertEqual(snapshots[-1].queued_events, 0)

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
            if "note_count" in keys:
                # 3 notes with left_hand_accompaniment -> LH=2, RH=1!
                return {
                    "note_count": _choice("note_count", "3"),
                    "hand_balance": _choice("hand_balance", "left_hand_accompaniment"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "note_1_pitch" in keys:
                for q in questions:
                    if q.key.endswith("_pitch"):
                        pitch_instructions[q.key] = q.instructions
                # Force duplicate C2 for both LH notes to verify harmonious +7 (G2) fallback.
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C2"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mf"),
                    "note_2_pitch": _choice("note_2_pitch", "C2"),
                    "note_2_duration": _choice("note_2_duration", "eighth"),
                    "note_2_articulation": _choice("note_2_articulation", "legato"),
                    "note_2_dynamic": _choice("note_2_dynamic", "mf"),
                    "note_3_pitch": _choice("note_3_pitch", "E4"),
                    "note_3_duration": _choice("note_3_duration", "eighth"),
                    "note_3_articulation": _choice("note_3_articulation", "legato"),
                    "note_3_dynamic": _choice("note_3_dynamic", "f"),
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
        # 1 setup + 2 calls for the 3-note event!
        self.assertEqual(len(client.calls), 3)

        self.assertIn("lowest bass root", pitch_instructions["note_1_pitch"])
        self.assertIn("upper bass fifth", pitch_instructions["note_2_pitch"])
        self.assertIn("top melody line", pitch_instructions["note_3_pitch"])
        self.assertNotEqual(
            pitch_instructions["note_1_pitch"], pitch_instructions["note_2_pitch"]
        )

        playing_snaps = [s for s in snapshots if s.status == "playing" and len(s.active_notes) == 3]
        self.assertTrue(playing_snaps)
        lh_names = sorted(n.note_name for n in playing_snaps[0].active_notes if n.hand == "LH")
        self.assertEqual(lh_names, ["C2", "G2"])


if __name__ == "__main__":
    unittest.main()
