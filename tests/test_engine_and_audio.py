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
    is_black_key,
    midi_to_freq,
    midi_to_note_name,
    note_name_to_midi,
)


class FakeDecisionClient:
    """Deterministic fake SystemOneDecisionClient driven by queued stage handlers."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver
        self.calls: list[tuple[dict, list[str]]] = []

    def decide(self, state, questions, cancel_event=None) -> DecisionResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise DecisionModelError("Decision request cancelled")

        qlist = list(questions.values()) if isinstance(questions, dict) else list(questions)
        self.calls.append((dict(state), [q.key for q in qlist]))
        answers = self._resolver(state, qlist, len(self.calls), cancel_event)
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
    def _fast_config(self, max_measures: int = 8) -> AppConfig:
        # High BPM keeps cooperative timed sleeps quick in unit tests.
        return AppConfig(default_bpm=240, max_measures=max_measures, audio_enabled=False)

    def test_full_lifecycle_setup_single_chord_rest_and_done(self) -> None:
        # Scripted sequence:
        # Event 1: 1 note (RH C4 eighth)
        # Event 2: 2 notes (LH C3 quarter, RH E4 quarter) with sustain down
        # Event 3: 0 notes (Rest eighth, damp_all) -> then is_song_done = 0.95
        event_idx = {"n": 0}

        def resolver(state, questions: list[DecisionQuestion], call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "G major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "124"),  # overridden? No, 124 BPM (~0.48s/beat)
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                }
            if "note_count" in keys:
                event_idx["n"] += 1
                if event_idx["n"] == 1:
                    return {"note_count": _choice("note_count", "1")}
                if event_idx["n"] == 2:
                    return {"note_count": _choice("note_count", "2")}
                return {"note_count": _choice("note_count", "0")}
            if "rest_duration" in keys:
                return {
                    "rest_duration": _choice("rest_duration", "eighth"),
                    "rest_behavior": _choice("rest_behavior", "damp_all"),
                }
            if "hand_split" in keys:
                if event_idx["n"] == 1:
                    return {"hand_split": _choice("hand_split", "LH0_RH1")}
                return {"hand_split": _choice("hand_split", "LH1_RH1")}
            if "note_1_pitch" in keys:
                if event_idx["n"] == 1:
                    return {
                        "note_1_pitch": _choice("note_1_pitch", "C4"),
                        "note_1_duration": _choice("note_1_duration", "eighth"),
                        "note_1_articulation": _choice("note_1_articulation", "legato"),
                        "note_1_dynamic": _choice("note_1_dynamic", "mf"),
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
                }
            if "sustain_pedal" in keys:
                sustain = "down" if event_idx["n"] == 2 else "up"
                soft = "down" if event_idx["n"] == 2 else "up"
                return {
                    "sustain_pedal": _choice("sustain_pedal", sustain),
                    "soft_pedal": _choice("soft_pedal", soft),
                }
            if "is_song_done" in keys:
                done_q = next(q for q in questions if q.key == "is_song_done")
                self.assertEqual(done_q.qtype, "noul")
                self.assertIsInstance(done_q.criteria, dict)
                self.assertIn("true", done_q.criteria)
                self.assertIn("false", done_q.criteria)
                done_val = 0.95 if event_idx["n"] >= 3 else 0.1
                return {"is_song_done": _noul("is_song_done", done_val)}
            if "navigation_direction" in keys:
                return {"navigation_direction": _choice("navigation_direction", "next_beat")}
            raise AssertionError(f"Unexpected question batch: {keys}")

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
        self.assertEqual(final_snap.key_signature, "G major")
        self.assertEqual(final_snap.bpm, 124)
        self.assertEqual(final_snap.active_notes, [])
        self.assertFalse(final_snap.pedals.sustain)
        self.assertFalse(final_snap.pedals.soft)
        self.assertEqual(final_snap.lh_free_fingers, 5)
        self.assertEqual(final_snap.rh_free_fingers, 5)

        playing_snaps = [s for s in snapshots if s.status == "playing" and s.active_notes]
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
        self.assertTrue(any(d.stage == "Rest" for d in decisions))
        self.assertTrue(any(d.stage == "Completion Check" for d in decisions))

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
                }
            if "note_count" in keys:
                return {"note_count": _choice("note_count", "2")}
            if "hand_split" in keys:
                # Put both notes in LH so span C2..C4 = 24 semitones (>12)!
                return {"hand_split": _choice("hand_split", "LH2_RH0")}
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
                }
            if "hand_span_adaptation" in keys:
                span_triggered["called"] = True
                return {"hand_span_adaptation": _choice("hand_span_adaptation", "borrow_other_hand")}
            if "sustain_pedal" in keys:
                return {
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "is_song_done" in keys:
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
                }
            if "note_count" in keys:
                event_idx["n"] += 1
                return {"note_count": _choice("note_count", "2" if event_idx["n"] == 1 else "1")}
            if "hand_split" in keys:
                if event_idx["n"] == 1:
                    return {"hand_split": _choice("hand_split", "LH1_RH1")}
                # On event 2, LH has 4 free fingers, RH has 5 free fingers!
                self.assertEqual(state["lh_free_fingers"], 4)
                self.assertEqual(state["rh_free_fingers"], 5)
                return {"hand_split": _choice("hand_split", "LH0_RH1")}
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
                    }
                return {
                    "note_1_pitch": _choice("note_1_pitch", "G4"),
                    "note_1_duration": _choice("note_1_duration", "eighth"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mf"),
                }
            if "sustain_pedal" in keys:
                return {
                    "sustain_pedal": _choice("sustain_pedal", "down" if event_idx["n"] == 2 else "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if "is_song_done" in keys:
                return {"is_song_done": _noul("is_song_done", 0.95 if event_idx["n"] >= 2 else 0.1)}
            if "navigation_direction" in keys:
                return {"navigation_direction": _choice("navigation_direction", "next_beat")}
            raise AssertionError(f"Unexpected question batch: {keys}")

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # After event 1 release, C3 should still be held with 1.5 beats remaining and rh_free == 5.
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

        # After event 2 release with sustain down, G4 should be sustained_by_pedal=True and RH finger free!
        pedal_sustained_snaps = [
            s
            for s in snapshots
            if s.current_stage == "Polyphonic Release"
            and any(n.note_name == "G4" and n.sustained_by_pedal for n in s.active_notes)
        ]
        self.assertTrue(pedal_sustained_snaps)
        self.assertEqual(pedal_sustained_snaps[0].rh_free_fingers, 5)

    def test_stop_mid_play_cancels_cleanly(self) -> None:
        playing_started = threading.Event()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            keys = {q.key for q in questions}
            if "key_signature" in keys:
                return {
                    "key_signature": _choice("key_signature", "C major"),
                    "time_signature": _choice("time_signature", "4/4"),
                    "tempo_bpm": _choice("tempo_bpm", "72"),  # Whole note = 3.33 seconds
                    "musical_style": _choice("musical_style", "classical_lyrical"),
                }
            if "note_count" in keys:
                return {"note_count": _choice("note_count", "1")}
            if "hand_split" in keys:
                return {"hand_split": _choice("hand_split", "LH0_RH1")}
            if "note_1_pitch" in keys:
                return {
                    "note_1_pitch": _choice("note_1_pitch", "C4"),
                    "note_1_duration": _choice("note_1_duration", "whole"),
                    "note_1_articulation": _choice("note_1_articulation", "legato"),
                    "note_1_dynamic": _choice("note_1_dynamic", "mf"),
                }
            if "sustain_pedal" in keys:
                return {
                    "sustain_pedal": _choice("sustain_pedal", "down"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            return {"is_song_done": _noul("is_song_done", 0.0)}

        snapshots: list[PianoStateSnapshot] = []

        def on_state(snap: PianoStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.active_notes:
                playing_started.set()

        synth = PianoAudioSynth(enabled=False)
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            audio=synth,
            config=AppConfig(default_bpm=72, max_measures=16, audio_enabled=False),
            on_state=on_state,
        )

        engine.start()
        self.assertTrue(playing_started.wait(timeout=2.0), "Engine never entered playing state")
        t0 = time.monotonic()
        engine.stop()
        elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 0.5)
        self.assertFalse(engine.is_running())
        self.assertEqual(snapshots[-1].status, "idle")
        self.assertEqual(snapshots[-1].active_notes, [])
        self.assertFalse(snapshots[-1].pedals.sustain)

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
                }
            if "note_count" in keys:
                return {"note_count": _choice("note_count", "3")}
            if "hand_split" in keys:
                return {"hand_split": _choice("hand_split", "LH2_RH1")}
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
                }
            if "sustain_pedal" in keys:
                return {
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            return {"is_song_done": _noul("is_song_done", 0.95)}

        snapshots: list[PianoStateSnapshot] = []
        engine = PianoDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=self._fast_config(),
            on_state=snapshots.append,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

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
