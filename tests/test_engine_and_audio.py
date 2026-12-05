"""Unit tests for brass_demo.models, brass_demo.audio, and brass_demo.decision_tree."""

from __future__ import annotations

from array import array
import math
import struct
import threading
import time
import unittest

try:
    from brass_demo.audio import BrassAudioSynth, synthesize_chord_pcm
except ImportError:  # pragma: no cover - e.g. before audio branch is merged
    BrassAudioSynth = None  # type: ignore[assignment,misc]
    synthesize_chord_pcm = None  # type: ignore[assignment]
from brass_demo.config import DEFAULT_COMPOSITION_PRINCIPLES, AppConfig
from brass_demo.decision_client import (
    DecisionAnswer,
    DecisionModelError,
    DecisionQuestion,
    DecisionResponse,
)
from brass_demo.decision_tree import (
    _ACTIVE_16TH_MASK_CRITERIA,
    _ACTIVE_16TH_MASKS,
    _BEAT_16TH_MASK_CRITERIA,
    _BEAT_16TH_MASKS,
    _DURATION_BEATS,
    _DURATION_CRITERIA,
    _build_pitch_criteria_for_range,
    BrassDecisionEngine,
)
from brass_demo.models import (
    MAX_NOTES_PER_VOICE,
    MIDI_MAX,
    MIDI_MIN,
    ActiveNote,
    DecisionTraceEntry,
    BrassStateSnapshot,
    ScheduledEvent,
    ScrollNote,
    format_beat_subdivision,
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
    def test_midi_range_and_names(self) -> None:
        self.assertEqual(MIDI_MIN, 21)
        self.assertEqual(MIDI_MAX, 108)
        self.assertEqual(MAX_NOTES_PER_VOICE, 1)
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

    def test_frequencies(self) -> None:
        self.assertAlmostEqual(midi_to_freq(69), 440.0, places=5)
        self.assertAlmostEqual(midi_to_freq(57), 220.0, places=5)
        self.assertAlmostEqual(midi_to_freq(81), 880.0, places=5)

    def test_snapshot_defaults_scroll_note_and_scheduled_event(self) -> None:
        snap = BrassStateSnapshot()
        self.assertEqual(snap.bpm, 0)
        self.assertEqual(snap.v1_clef, "Bass")
        self.assertEqual(snap.v1_active_count, 0)
        self.assertEqual(snap.v1_max_notes, MAX_NOTES_PER_VOICE)
        self.assertEqual(snap.v1_style, "idle")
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
        self.assertFalse(hasattr(snap, "pedals"))
        self.assertFalse(hasattr(snap, "v2_active_count"))

        note = ActiveNote(60, "C4", "V1", 1.0, 1.0, 80, "legato")
        self.assertEqual(note.voice, "V1")
        self.assertFalse(hasattr(note, "sustained_by_pedal"))
        self.assertFalse(hasattr(note, "onset_offset_sec"))

        s_note = ScrollNote(
            start_tick=4,
            duration_ticks=6,
            midi=64,
            note_name="E4",
            voice="V1",
            measure=1,
        )
        self.assertEqual(s_note.articulation, "legato")
        self.assertFalse(hasattr(s_note, "rolled"))

        ev = ScheduledEvent(event_index=1, is_ending=True)
        self.assertEqual(ev.event_index, 1)
        self.assertEqual(ev.tick_index, 0)
        self.assertTrue(ev.is_ending)
        self.assertEqual(ev.step_beats, 0.25)
        self.assertEqual(ev.v1_style, "idle")
        self.assertEqual(ev.v1_clef, "Bass")
        self.assertFalse(hasattr(ev, "pedals"))
        self.assertFalse(hasattr(ev, "roll_frames"))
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
        if synthesize_chord_pcm is None:
            self.skipTest("audio.py pending merge")
        self.assertEqual(synthesize_chord_pcm([], 0.0, sample_rate=22050), b"")
        silence = synthesize_chord_pcm([], 0.1, sample_rate=22050)
        self.assertEqual(len(silence), 2205 * 2)
        self.assertEqual(self._rms(silence), 0.0)

    def test_synthesize_brass_pcm_non_empty_and_bounded(self) -> None:
        if synthesize_chord_pcm is None:
            self.skipTest("audio.py pending merge")
        notes = [ActiveNote(60, "C4", "V1", 1.0, 1.0, 100, "legato")]
        pcm = synthesize_chord_pcm(notes, 0.25, sample_rate=22050)
        self.assertEqual(len(pcm), int(round(0.25 * 22050)) * 2)
        self.assertGreater(self._rms(pcm), 500.0)

    def test_clipping_prevention_on_ff_note(self) -> None:
        if synthesize_chord_pcm is None:
            self.skipTest("audio.py pending merge")
        note = [ActiveNote(48, "C3", "V1", 1.0, 1.0, 127, "accent")]
        pcm = synthesize_chord_pcm(note, 0.15, sample_rate=22050)
        arr = array("h")
        arr.frombytes(pcm)
        self.assertTrue(all(-32767 <= s <= 32767 for s in arr))
        self.assertGreater(max(abs(s) for s in arr), 1000)

    def test_brass_audio_synth_headless_safe(self) -> None:
        if BrassAudioSynth is None:
            self.skipTest("audio.py pending merge")
        synth = BrassAudioSynth(enabled=True, sample_rate=22050)
        note = ActiveNote(60, "C4", "V1", 0.5, 0.5, 90, "legato")
        synth.play_notes([note], bpm=120)
        synth.set_enabled(False)
        self.assertFalse(synth.enabled)
        synth.play_notes([note], bpm=120)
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
        keys = {q.key for q in questions}
        if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
            if isinstance(v1_masks, dict):
                active_beats = sorted(b for b, m in v1_masks.items() if m != "....")
                has_onsets = 0.95 if active_beats else 0.05
                skel = ",".join(str(b) for b in active_beats) if active_beats else "1"
            else:
                has_onsets = 0.05 if v1_masks == "...." else 0.95
                skel_q = next((q for q in questions if q.key == "v1_beat_skeleton"), None)
                skel = list(skel_q.criteria.keys())[0] if skel_q is not None else "1"
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                ans["v1_has_onsets"] = _noul("v1_has_onsets", has_onsets)
            if "v1_beat_skeleton" in keys:
                skel_q = next((q for q in questions if q.key == "v1_beat_skeleton"), None)
                if skel_q is not None and skel not in skel_q.criteria:
                    skel = next(iter(skel_q.criteria.keys()))
                ans["v1_beat_skeleton"] = _choice("v1_beat_skeleton", skel)
        for q in questions:
            if q.key.startswith("v1_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = v1_masks.get(b, "x...") if isinstance(v1_masks, dict) else v1_masks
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
        keys = {q.key for q in questions}
        if "v2_has_onsets" in keys:
            if isinstance(v2_masks, dict):
                active_beats = sorted(b for b, m in v2_masks.items() if m != "....")
                has_onsets = 0.95 if active_beats else 0.05
                skel = ",".join(str(b) for b in active_beats) if active_beats else "1"
            else:
                has_onsets = 0.05 if v2_masks == "...." else 0.95
                skel_q = next((q for q in questions if q.key == "v2_beat_skeleton"), None)
                skel = list(skel_q.criteria.keys())[-1] if skel_q is not None else "1"
            ans["v2_has_onsets"] = _noul("v2_has_onsets", has_onsets)
            if "v2_beat_skeleton" in keys:
                ans["v2_beat_skeleton"] = _choice("v2_beat_skeleton", skel)
        for q in questions:
            if q.key.startswith("v2_b") and q.key.endswith("_mask"):
                b = int(q.key.split("_")[1][1:])
                val = v2_masks.get(b, "x...") if isinstance(v2_masks, dict) else v2_masks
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

    def test_complete_durations_masks_and_brass_pitches(self) -> None:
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
        self.assertEqual(_ACTIVE_16TH_MASKS, expected_masks[1:])
        self.assertEqual(len(_ACTIVE_16TH_MASKS), 15)
        self.assertNotIn("....", _ACTIVE_16TH_MASKS)
        self.assertEqual(set(_ACTIVE_16TH_MASK_CRITERIA.keys()), set(expected_masks[1:]))

        # Dynamic instrument pitch criteria cover full chromatic range for each brass instrument
        tuba_criteria = _build_pitch_criteria_for_range(28, 60, "Bb major")
        trumpet_criteria = _build_pitch_criteria_for_range(52, 84, "Bb major")
        tuba_midis = [note_name_to_midi(p) for p in tuba_criteria]
        trumpet_midis = [note_name_to_midi(p) for p in trumpet_criteria]
        self.assertEqual(tuba_midis, list(range(28, 61)))
        self.assertEqual(trumpet_midis, list(range(52, 85)))
        self.assertEqual({m % 12 for m in tuba_midis}, set(range(12)))
        self.assertEqual({m % 12 for m in trumpet_midis}, set(range(12)))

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
                            str(state["pickup_measure"]),
                            str(state["opening_dynamic"]),
                        ],
                    )
                )
                return setup_ans

            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "D4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {[x.key for x in questions]}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.style = "romantic_expressive"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        final_snap = engine.run_sync(max_steps=1)
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(final_snap.v1_clef, "Treble")
        self.assertEqual(final_snap.musical_style, "romantic_expressive")
        self.assertEqual(
            [k for k, _, _ in setup_calls],
            [
                ["time_signature", "tempo_bpm"],
                ["pickup_measure", "opening_dynamic"],
            ],
        )
        from brass_demo.models import get_style_spec

        romantic_pool = get_style_spec("romantic_expressive").key_pool
        self.assertEqual(setup_calls[0][1]["musical_style"], "romantic_expressive")
        self.assertIn(setup_calls[0][1]["key_signature"], romantic_pool)
        self.assertEqual(
            setup_calls[1][1],
            {
                "musical_style": "romantic_expressive",
                "key_signature": setup_calls[0][1]["key_signature"],
                "time_signature": "3/4",
                "tempo_bpm": 108,
            },
        )

    def test_monophonic_v1_planning_and_zero_physical_fields(self) -> None:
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
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                call_stages.append("v1_rhythm_stage1")
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "..x."},
                )
            if keys == {"v1_b1_mask", "v1_b2_mask"}:
                call_stages.append("v1_rhythm_masks")
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "..x."},
                )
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
            if "superposition_choice" in keys:
                call_stages.append("superposition")
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        self.assertEqual(
            call_stages,
            [
                "setup",
                "setup",
                "v1_rhythm_stage1",
                "v1_rhythm_masks",
                "v1_pitch_t0",
                "v1_pitch_t6",
                "v1_call_c",
                "superposition",
            ],
        )

        # Zero physical pianist/pedal keys or phrasing anywhere in state payloads or questions
        forbidden_state_keys = {
            "lh_free_fingers",
            "rh_free_fingers",
            "lh_fingers_state",
            "rh_fingers_state",
            "navigation_direction",
            "lh_clef",
            "rh_clef",
            "v2_clef",
            "v2_active_count",
            "pedals",
            "last_lh_action",
            "last_rh_action",
            "last_v2_action",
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
            self.assertNotIn("sustain pedal", low_inst)
            self.assertNotIn("una corda", low_inst)

    def test_measure_grid_16_masks_skips_dot_slots_with_zero_http_calls(self) -> None:
        v1_stage1_qs: list[DecisionQuestion] = []
        v1_mask_qs: list[DecisionQuestion] = []
        pitch_keys_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                v1_stage1_qs.extend(questions)
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x.x.", 2: ".x.x", 3: "....", 4: "...x"},
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                v1_mask_qs.extend(questions)
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x.x.", 2: ".x.x", 4: "...x"},
                )
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch_keys_seen.append(questions[0].key)
                pitches = {
                    "v1_t0_pitch": "E4",
                    "v1_t2_pitch": "F4",
                    "v1_t5_pitch": "G4",
                    "v1_t7_pitch": "A4",
                    "v1_t15_pitch": "C5",
                }
                return {questions[0].key: _choice(questions[0].key, pitches[questions[0].key])}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="sixteenth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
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
            [q.key for q in v1_stage1_qs],
            ["v1_beat_skeleton"],
        )
        self.assertEqual(
            [q.key for q in v1_mask_qs],
            ["v1_b1_mask", "v1_b2_mask", "v1_b4_mask"],
        )
        for q in v1_mask_qs:
            self.assertEqual(set(q.criteria.keys()), set(_ACTIVE_16TH_MASKS))
            self.assertNotIn("....", q.criteria)

        self.assertEqual(
            set(pitch_keys_seen),
            {
                "v1_t0_pitch",
                "v1_t2_pitch",
                "v1_t5_pitch",
                "v1_t7_pitch",
                "v1_t15_pitch",
            },
        )

        v1_strike_ticks = [i for i, ev in enumerate(captured_events) if any(n.voice == "V1" for n in ev.newly_struck)]
        self.assertEqual(v1_strike_ticks, [0, 2, 5, 7, 15])

    def test_dotted_quarter_dotted_half_and_whole_cross_barline_monophonic(self) -> None:
        m2_v1_pitch_state: dict = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                if measure == 1:
                    return self._answer_v1_rhythm_and_pedals(
                        questions,
                        v1_masks={1: "x...", 2: "..x.", 3: "....", 4: "...."},
                    )
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "....", 2: "x...", 3: "....", 4: "x..."},
                )
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E3")}
            if keys == {"v1_t6_pitch"}:
                return {"v1_t6_pitch": _choice("v1_t6_pitch", "G3")}
            if keys == {"v1_t4_pitch"}:
                if measure == 2:
                    m2_v1_pitch_state.update(state)
                return {"v1_t4_pitch": _choice("v1_t4_pitch", "A3")}
            if keys == {"v1_t12_pitch"}:
                return {"v1_t12_pitch": _choice("v1_t12_pitch", "B3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(
                    questions,
                    durations={
                        "v1_t0_duration": "dotted_quarter",
                        "v1_t6_duration": "dotted_half",
                        "v1_t4_duration": "quarter",
                    },
                )
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "euphonium"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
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

        e3_ticks = [
            i
            for i, ev in enumerate(captured_events[:16])
            if any(n.note_name == "E3" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(e3_ticks, [0, 1, 2, 3, 4, 5])

        g3_ticks = [
            i
            for i, ev in enumerate(captured_events)
            if any(n.note_name == "G3" for n in ev.active_notes_on_strike)
        ]
        self.assertEqual(g3_ticks, list(range(6, 18)))

        # Entering M2, V1 holds G3 (1 active note) across barline
        self.assertEqual(m2_v1_pitch_state["v1_active_count"], 1)

        abc = engine.get_abc_score()
        self.assertIn("E,6 G,10- | G,2", abc)

    def test_silent_held_measure_fast_path_skips_notes_and_superposition(self) -> None:
        m2_call_keys: list[list[str]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])
            if measure >= 4:
                m2_call_keys.append([q.key for q in questions])

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                if measure <= 3:
                    return self._answer_v1_rhythm_and_pedals(
                        questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "x..."}
                    )
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="....")
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C2")}
            if "v1_articulation" in keys:
                dyn = "ff" if measure <= 2 else "pp"
                return self._answer_call_c(questions, durations="quarter", dynamics=dyn)
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95)}
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "tuba"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        # M4 (after air depleted below 0.15) made ONLY 2 HTTP calls: Step 1A V1 Rhythm -> Ending Check
        self.assertEqual(len(m2_call_keys), 2)
        self.assertEqual(m2_call_keys[0], ["v1_has_onsets", "v1_beat_skeleton"])
        self.assertEqual(m2_call_keys[1], ["is_song_done"])

    def test_first_sound_guard_on_pickup_measure(self) -> None:
        # V1 First-Sound Guard -> forces V1 Step 1B masks & V1 Notes even when v1_has_onsets < 0.5
        v1_pitches_seen: list[str] = []

        def resolver_v1_guard(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"pickup_measure": "pickup_anacrusis"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                return {"v1_has_onsets": _noul("v1_has_onsets", 0.40)}
            if keys == {"v1_b4_mask"}:
                self.assertNotIn("....", questions[0].criteria)
                return {"v1_b4_mask": _choice("v1_b4_mask", "x.x.")}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                v1_pitches_seen.append(questions[0].key)
                return {questions[0].key: _choice(questions[0].key, "G3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="eighth")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        engine1 = BrassDecisionEngine(
            client=FakeDecisionClient(resolver_v1_guard),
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
        self.assertEqual(v1_pitches_seen, ["v1_t0_pitch", "v1_t2_pitch"])
        self.assertTrue(captured_v1[0].newly_struck)
        self.assertTrue(captured_v1[2].newly_struck)

    def test_max_steps_trims_measure_beats_without_wasted_calls(self) -> None:
        grid_keys_seen: list[str] = []
        pitch_keys_seen: list[str] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                grid_keys_seen.extend(q.key for q in questions)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch_keys_seen.append(questions[0].key)
                return {questions[0].key: _choice(questions[0].key, "C3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.1)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync(max_steps=12)
        self.assertEqual(final_snap.status, "done")
        self.assertNotIn("v1_b4_mask", grid_keys_seen)
        self.assertEqual(pitch_keys_seen, ["v1_t0_pitch", "v1_t4_pitch", "v1_t8_pitch"])

    def test_sequential_measure_onset_walk_and_call_c_batching(self) -> None:
        observed_decisions_by_key: dict[str, list[dict]] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            decs = [dict(d) for d in state.get("current_measure_decisions", [])]

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions,
                    v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."},
                )
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                k = questions[0].key
                observed_decisions_by_key[k] = decs
                val = {
                    "v1_t0_pitch": "E4",
                    "v1_t4_pitch": "G4",
                    "v1_t8_pitch": "C5",
                }[k]
                return {k: _choice(k, val)}
            if "v1_articulation" in keys:
                observed_decisions_by_key["v1_call_c"] = decs
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                observed_decisions_by_key["superposition"] = decs
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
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
        self.assertIn("v1_t8_duration", sp_decs)

    def test_strict_monophony_new_note_evicts_prior_held_note(self) -> None:
        observed_snaps: list[BrassStateSnapshot] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions, {"time_signature": "2/4"})
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "x..."})
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "C3")}
            if keys == {"v1_t4_pitch"}:
                return {"v1_t4_pitch": _choice("v1_t4_pitch", "G3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations={"v1_t0_duration": "half", "v1_t4_duration": "quarter"})
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected question batch: {[x.key for x in questions]}")

        cfg = self._fast_config()
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_state=observed_snaps.append,
        )
        final_snap = engine.run_sync(max_steps=8)
        self.assertEqual(final_snap.status, "done")
        for snap in observed_snaps:
            self.assertLessEqual(len(snap.active_notes), 1)
            self.assertLessEqual(snap.v1_active_count, 1)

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

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                if measure == 1:
                    m1_grid_states.append(dict(state))
                else:
                    m2_grid_states.append(dict(state))
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x..."}
                )
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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
        cfg.instrument = "euphonium"
        cfg.max_tension_beats = 1
        cfg.superposition_max_retries = 2
        cfg.speculative_prefetch = False
        decisions: list[DecisionTraceEntry] = []
        from unittest import mock

        engine = BrassDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_decision=decisions.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        with mock.patch("brass_demo.decision_tree.pick_key_for_style", return_value="C major"):
            final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(len(m1_grid_states), 3)
        self.assertIn("sound_good=no", m1_grid_states[1]["rejected_attempts"][0]["reason"])
        self.assertIn("too_repetitive=yes", m1_grid_states[2]["rejected_attempts"][1]["reason"])

        self.assertEqual(len(m2_grid_states), 2)
        self.assertEqual(m2_grid_states[0]["unresolved_tension_beats"], 1)
        self.assertIn("V:1: !mf!E8", m2_grid_states[0]["tension_origin"])
        self.assertIn("tension_cap_reached", m2_grid_states[1]["rejected_attempts"][0]["reason"])

        self.assertEqual(final_snap.unresolved_tension_beats, 0)
        self.assertEqual(final_snap.sound_good_verdict, "yes")
        self.assertIn("V:1: !mf!E8", sp_cands_seen[0]["candidate_2"]["abc"])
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
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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
        from unittest import mock

        engine = BrassDecisionEngine(
            client=FakeDecisionClient(resolver),
            config=cfg,
            on_decision=decisions.append,
        )
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        with mock.patch("brass_demo.decision_tree.pick_key_for_style", return_value="C major"):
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

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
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
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x..."}
                )
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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
        cfg.instrument = "euphonium"
        cfg.speculative_prefetch = True
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        final_snap = engine.run_sync()

        self.assertEqual(final_snap.status, "done")
        self.assertEqual(grid_calls, [1, 2])
        self.assertIn("brass-decider", grid_threads[1])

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

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                if measure == 2:
                    if threading.current_thread().name.startswith("brass-decider"):
                        if cancel_event is not None:
                            spec_cancel_events.append(cancel_event)
                    else:
                        m2_abc_seen.append(str(state["composition_played_so_far"]))
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "...."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x..."}
                )
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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
        cfg.instrument = "euphonium"
        cfg.speculative_prefetch = True
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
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

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                with lock:
                    if not threading.current_thread().name.startswith("brass-decider"):
                        measures_seen.append(measure)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "...."})
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "...."})
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.55 if measure >= 18 else 0.10)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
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

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                if measure == 1:
                    time.sleep(0.04)
                else:
                    time.sleep(0.28)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "...."})
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "...."})
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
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

        snapshots: list[BrassStateSnapshot] = []

        def on_state(snap: BrassStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.current_stage == "Playing":
                strike_times.append(time.monotonic())

        cfg = AppConfig(
            audio_enabled=False,
            prebuffer_events=4,
            queue_maxsize=12,
            speculative_prefetch=False,
        )
        engine = BrassDecisionEngine(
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
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x..."}
                )
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E3")}
            if keys == {"v1_t4_pitch"}:
                return {"v1_t4_pitch": _choice("v1_t4_pitch", "G3")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[BrassStateSnapshot] = []

        def on_state(snap: BrassStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.playhead_tick >= 4:
                playing_started.set()

        cfg = self._fast_config()
        cfg.instrument = "euphonium"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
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
        # Monophonic: ticks 0..7 each emit 1 Playing frame
        self.assertEqual([s.playhead_tick for s in playing_snaps], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(len(s.scroll_notes) == 2 for s in playing_snaps))
        self.assertTrue(all('V:1 clef=bass name="V1"' in s.abc_score for s in playing_snaps))
        self.assertEqual(
            [(sn.start_tick, sn.duration_ticks, sn.voice, sn.note_name) for sn in final_snap.scroll_notes],
            [
                (0, 4, "V1", "E3"),
                (4, 4, "V1", "G3"),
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
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."}
                )
            if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.0)
            raise AssertionError(f"Unexpected batch: {keys}")

        snapshots: list[BrassStateSnapshot] = []

        def on_state(snap: BrassStateSnapshot) -> None:
            snapshots.append(snap)
            if snap.status == "playing" and snap.active_notes:
                playing_started.set()

        synth = BrassAudioSynth(enabled=False) if BrassAudioSynth is not None else None
        engine = BrassDecisionEngine(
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

        engine = BrassDecisionEngine(client=FailingClient(), config=self._fast_config())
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
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."}
                )
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "E4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = self._fast_config()
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(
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
        engine = BrassDecisionEngine(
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
                    ActiveNote(64, "E4", "V1", 0.5, 0.5, 80, "legato"),
                ],
                v1_style="single_note",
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
        engine_abc = BrassDecisionEngine(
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
        engine_det = BrassDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_det)
        self.assertEqual(
            {engine_det._select_choice(make_answers(), "pitch", valid_pitches) for _ in range(40)},
            {"C4"},
        )

        cfg_sample = self._fast_config()
        cfg_sample.sampling_temperature = 1.0
        cfg_sample.sampling_top_p = 0.90
        engine_sample = BrassDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_sample)
        engine_sample._rng.seed(42)
        sampled_picks = [
            engine_sample._select_choice(make_answers(), "pitch", valid_pitches)
            for _ in range(100)
        ]
        self.assertIn("C4", sampled_picks)
        self.assertIn("E4", sampled_picks)
        self.assertNotIn("G4", sampled_picks)

    def test_composition_principles_injected_into_all_stages_and_custom_override(self) -> None:
        observed_by_stage: list[tuple[str, dict]] = []
        spec_states: list[dict] = []
        lock = threading.Lock()

        def make_resolver(expected_principles: str):
            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
                self.assertEqual(state.get("composition_principles"), expected_principles)
                keys = {q.key for q in questions}
                setup_ans = self._answer_setup_if_applicable(
                    questions, {"time_signature": "2/4"}
                )
                if setup_ans is not None:
                    with lock:
                        observed_by_stage.append(("Setup", dict(state)))
                    return setup_ans
                if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                    if threading.current_thread().name.startswith("brass-decider"):
                        with lock:
                            spec_states.append(dict(state))
                    else:
                        with lock:
                            observed_by_stage.append(("V1 Rhythm", dict(state)))
                    return self._answer_v1_rhythm_and_pedals(
                        questions, v1_masks={1: "x...", 2: "...."}
                    )
                if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                    with lock:
                        observed_by_stage.append(("V1 Rhythm", dict(state)))
                    return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x..."})
                if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                    with lock:
                        observed_by_stage.append(("V1 Notes", dict(state)))
                    return {questions[0].key: _choice(questions[0].key, "E4")}
                if "v1_articulation" in keys:
                    return self._answer_call_c(questions, durations="half")
                if "superposition_choice" in keys:
                    with lock:
                        observed_by_stage.append(("Super-Positioning", dict(state)))
                    measure = int(state["measure"])
                    return self._superposition_answers(
                        winner=1, is_song_done=0.95 if measure >= 2 else 0.10
                    )
                raise AssertionError(f"Unexpected batch: {keys}")

            return resolver

        # Default AppConfig uses DEFAULT_COMPOSITION_PRINCIPLES
        cfg_default = self._fast_config()
        cfg_default.speculative_prefetch = True
        eng_default = BrassDecisionEngine(
            client=FakeDecisionClient(make_resolver(DEFAULT_COMPOSITION_PRINCIPLES)),
            config=cfg_default,
        )
        eng_default._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap_default = eng_default.run_sync()
        self.assertEqual(snap_default.status, "done")
        seen_stages = {name for name, _ in observed_by_stage}
        self.assertEqual(
            seen_stages,
            {
                "Setup",
                "V1 Rhythm",
                "V1 Notes",
                "Super-Positioning",
            },
        )
        self.assertTrue(spec_states)
        self.assertEqual(
            spec_states[0]["composition_principles"],
            DEFAULT_COMPOSITION_PRINCIPLES,
        )

        # Custom AppConfig override
        observed_by_stage.clear()
        spec_states.clear()
        custom_principles = "Develop a lyrical 4-bar motif with clear tonic-dominant cadences."
        cfg_custom = AppConfig(
            audio_enabled=False,
            prebuffer_events=2,
            queue_maxsize=16,
            speculative_prefetch=True,
            composition_principles=custom_principles,
        )
        eng_custom = BrassDecisionEngine(
            client=FakeDecisionClient(make_resolver(custom_principles)),
            config=cfg_custom,
        )
        eng_custom._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap_custom = eng_custom.run_sync()
        self.assertEqual(snap_custom.status, "done")
        self.assertTrue(spec_states)
        self.assertEqual(spec_states[0]["composition_principles"], custom_principles)

        # Empty/whitespace fallback
        class BlankPrinciplesConfig:
            audio_enabled = False
            prebuffer_events = 2
            queue_maxsize = 16
            composition_principles = "   \n\t  "

        eng_blank = BrassDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            config=BlankPrinciplesConfig(),  # type: ignore[arg-type]
        )
        self.assertEqual(
            eng_blank._planned_state_context()["composition_principles"],
            DEFAULT_COMPOSITION_PRINCIPLES,
        )

    def test_opening_motif_abc_pinned_across_many_measures_and_phrase_position_cycles(self) -> None:
        measure_states: dict[int, dict] = {}
        spec_m2_state: dict = {}
        lock = threading.Lock()

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(
                questions, {"time_signature": "4/4"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            measure = int(state["measure"])

            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                with lock:
                    if threading.current_thread().name.startswith("brass-decider"):
                        if measure == 2:
                            spec_m2_state.update(state)
                    else:
                        measure_states.setdefault(measure, dict(state))
                return self._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "...."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                with lock:
                    measure_states[measure] = dict(state)
                return self._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if "v2_has_onsets" in keys:
                return self._answer_v2_rhythm(questions, v2_masks="....")
            if keys == {"v1_t0_mode"}:
                return {"v1_t0_mode": _choice("v1_t0_mode", "single_note")}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                pitch = "C5" if measure == 1 else ("D5" if measure == 2 else "G4")
                return {questions[0].key: _choice(questions[0].key, pitch)}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return self._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 10 else 0.10
                )
            if keys == {"is_song_done"}:
                return {"is_song_done": _noul("is_song_done", 0.95 if measure >= 10 else 0.10)}
            raise AssertionError(f"Unexpected batch at M{measure}: {keys}")

        cfg = AppConfig(
            audio_enabled=False,
            prebuffer_events=2,
            queue_maxsize=16,
            composition_context_max_beats=8,
            composition_context_max_chars=12000,
            speculative_prefetch=True,
            instrument="trumpet",
        )
        from unittest import mock

        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        with mock.patch("brass_demo.decision_tree.pick_key_for_style", return_value="C major"):
            final_snap = engine.run_sync()
        self.assertEqual(final_snap.status, "done")

        # Verify pickup measure phrase position is 0
        engine._planned_measure = 0
        self.assertEqual(engine._planned_state_context()["measure_in_phrase"], 0)

        # Verify measure_in_phrase cycles 1..4 and total_measures_composed increments 0..9
        self.assertNotIn("opening_motif_abc", measure_states[1])
        self.assertEqual(measure_states[1]["measure_in_phrase"], 1)
        self.assertEqual(measure_states[1]["total_measures_composed"], 0)

        # M2 prefetch AND M2 real state both have M1's opening_motif_abc
        self.assertIn("opening_motif_abc", spec_m2_state)
        self.assertIn("(!mf!d4 d4 d4) z4", spec_m2_state["opening_motif_abc"])
        self.assertEqual(spec_m2_state["measure_in_phrase"], 2)
        self.assertEqual(spec_m2_state["total_measures_composed"], 1)

        self.assertEqual(measure_states[2]["measure_in_phrase"], 2)
        self.assertEqual(measure_states[2]["total_measures_composed"], 1)
        self.assertIn("(!mf!d4 d4 d4) z4", measure_states[2]["opening_motif_abc"])

        # After 2 measures (32 ticks in 4/4), opening_motif_abc pins M1+M2 verbatim across M3..M10
        pinned_motif = measure_states[3]["opening_motif_abc"]
        self.assertIn("(!mf!d4 d4 d4) z4 | (e4 e4 e4) z4", pinned_motif)
        for m in range(3, 11):
            self.assertEqual(measure_states[m]["opening_motif_abc"], pinned_motif)
            self.assertEqual(measure_states[m]["measure_in_phrase"], ((m - 1) % 4) + 1)
            self.assertEqual(measure_states[m]["total_measures_composed"], m - 1)

        # Later bars truncated in composition_so_far, yet opening_motif_abc stayed intact!
        self.assertTrue(measure_states[10]["composition_so_far"]["truncated"])
        self.assertEqual(measure_states[10]["opening_motif_abc"], pinned_motif)

    def test_two_stage_bar_rhythm_skeleton_active_masks_first_sound_guard_and_partial_beats(self) -> None:
        # 1. Active beat skeleton criteria: 2^N - 1 non-empty subsets, ascending, no rest
        skel_4 = BrassDecisionEngine._build_active_beat_skeleton_criteria([1, 2, 3, 4])
        self.assertEqual(len(skel_4), 15)
        self.assertNotIn("", skel_4)
        self.assertEqual(skel_4["1"], "Beat 1 only")
        self.assertEqual(skel_4["1,3"], "Beats 1 and 3")
        self.assertEqual(skel_4["1,2,3,4"], "All beats (1, 2, 3, 4)")
        self.assertEqual(
            list(skel_4.keys()),
            [
                "1", "2", "3", "4",
                "1,2", "1,3", "1,4", "2,3", "2,4", "3,4",
                "1,2,3", "1,2,4", "1,3,4", "2,3,4",
                "1,2,3,4",
            ],
        )

        # 2. _valid_active_masks_for_beat: 15 active masks for full beat, restricted for partial beat, NEVER "...."
        full_slot_by_bs = {(1, s): s for s in range(4)}
        full_masks = BrassDecisionEngine._valid_active_masks_for_beat(1, full_slot_by_bs)
        self.assertEqual(set(full_masks.keys()), set(_ACTIVE_16TH_MASKS))
        self.assertNotIn("....", full_masks)

        partial_slot_by_bs = {(1, 0): 0, (1, 1): 1}  # only first 2 sixteenths available
        partial_masks = BrassDecisionEngine._valid_active_masks_for_beat(1, partial_slot_by_bs)
        self.assertNotIn("....", partial_masks)
        self.assertNotIn("..x.", partial_masks)
        self.assertNotIn("...x", partial_masks)
        self.assertNotIn("..xx", partial_masks)
        self.assertEqual(len(partial_masks), 12)
        for m in partial_masks:
            self.assertTrue(any(m[s] == "x" and (1, s) in partial_slot_by_bs for s in range(4)))

        # 3. _select_noul_bool deterministic vs temperature > 0 Bernoulli draw
        cfg_det = self._fast_config()
        cfg_det.sampling_temperature = 0.0
        eng_det = BrassDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_det)
        self.assertEqual(eng_det._select_noul_bool(_noul("k", 0.50)), (True, 0.50))
        self.assertEqual(eng_det._select_noul_bool(_noul("k", 0.49)), (False, 0.49))
        self.assertEqual(eng_det._select_noul_bool(None), (False, 0.0))

        cfg_stoch = self._fast_config()
        cfg_stoch.sampling_temperature = 1.0
        eng_stoch = BrassDecisionEngine(client=FakeDecisionClient(lambda *_: {}), config=cfg_stoch)
        eng_stoch._rng.seed(7)
        draws = [eng_stoch._select_noul_bool(_noul("k", 0.65))[0] for _ in range(100)]
        self.assertIn(True, draws)
        self.assertIn(False, draws)

        # 4. Full 4/4 First-Sound Guard uses already-answered beat_skeleton + active-only masks
        v1_masks_asked: list[str] = []

        def guard_resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = self._answer_setup_if_applicable(questions)
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                return {
                    "v1_has_onsets": _noul("v1_has_onsets", 0.35),
                    "v1_beat_skeleton": _choice("v1_beat_skeleton", "1,3"),
                    "sustain_pedal": _choice("sustain_pedal", "up"),
                    "soft_pedal": _choice("soft_pedal", "up"),
                }
            if keys == {"v2_has_onsets", "v2_beat_skeleton"}:
                return {
                    "v2_has_onsets": _noul("v2_has_onsets", 0.15),
                    "v2_beat_skeleton": _choice("v2_beat_skeleton", "1"),
                }
            if keys == {"v1_b1_mask", "v1_b3_mask"}:
                for q in questions:
                    self.assertNotIn("....", q.criteria)
                    v1_masks_asked.append(q.key)
                return {
                    "v1_b1_mask": _choice("v1_b1_mask", "x..."),
                    "v1_b3_mask": _choice("v1_b3_mask", "x..."),
                }
            if keys == {"v1_t0_mode", "v1_t8_mode"}:
                return {q.key: _choice(q.key, "single_note") for q in questions}
            if keys == {"v1_t0_pitch"}:
                return {"v1_t0_pitch": _choice("v1_t0_pitch", "E4")}
            if keys == {"v1_t8_pitch"}:
                return {"v1_t8_pitch": _choice("v1_t8_pitch", "G4")}
            if "v1_articulation" in keys:
                return self._answer_call_c(questions, durations="half")
            if "superposition_choice" in keys:
                return self._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg_guard = self._fast_config()
        cfg_guard.instrument = "trumpet"
        cfg_guard.speculative_prefetch = False
        eng_guard = BrassDecisionEngine(
            client=FakeDecisionClient(guard_resolver), config=cfg_guard
        )
        eng_guard._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap_guard = eng_guard.run_sync()
        self.assertEqual(snap_guard.status, "done")
        self.assertEqual(v1_masks_asked, ["v1_b1_mask", "v1_b3_mask"])
        self.assertEqual(
            [(sn.start_tick, sn.note_name) for sn in snap_guard.scroll_notes],
            [(0, "E4"), (8, "G4")],
        )

    def test_37_chromatic_bass_and_treble_pitches_and_setup_clef_labels(self) -> None:
        from brass_demo.models import get_instrument_spec, midi_to_note_name

        expected_specs = [
            ("tuba", 33, "Bass clef (E1-C4)"),
            ("euphonium", 31, "Bass clef (E2-Bb4)"),
            ("trumpet", 33, "Treble clef (E3-C6)"),
        ]

        for inst_id, expected_count, expected_default_label in expected_specs:
            clef_criteria_seen: dict[str, dict[str, str]] = {}
            inst_spec = get_instrument_spec(inst_id)

            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel, _spec=inst_spec, _count=expected_count):
                for q in questions:
                    if q.key in ("v1_clef", "v2_clef"):
                        clef_criteria_seen[q.key] = dict(q.criteria)
                setup_ans = self._answer_setup_if_applicable(
                    questions, {"time_signature": "2/4"}
                )
                if setup_ans is not None:
                    return setup_ans
                keys = {q.key for q in questions}
                if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys or all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                    return self._answer_v1_rhythm_and_pedals(questions, v1_masks={1: "x...", 2: "...."})
                if "v2_has_onsets" in keys or all(k.startswith("v2_b") and k.endswith("_mask") for k in keys):
                    return self._answer_v2_rhythm(questions, v2_masks={1: "x...", 2: "...."})
                if any(k.endswith("_mode") for k in keys):
                    return {q.key: _choice(q.key, "single_note") for q in questions}
                key_sig = str(state.get("key_signature") or "C major")
                expected_low = midi_to_note_name(_spec.midi_min, key_signature=key_sig)
                expected_high = midi_to_note_name(_spec.midi_max, key_signature=key_sig)
                if keys == {"v1_t0_pitch"}:
                    self.assertEqual(len(questions[0].criteria), _count)
                    self.assertIn(expected_low, questions[0].criteria)
                    self.assertIn(expected_high, questions[0].criteria)
                    return {"v1_t0_pitch": _choice("v1_t0_pitch", expected_high)}
                if keys == {"v2_t0_pitch"}:
                    self.assertEqual(len(questions[0].criteria), _count)
                    self.assertIn(expected_low, questions[0].criteria)
                    self.assertIn(expected_high, questions[0].criteria)
                    return {"v2_t0_pitch": _choice("v2_t0_pitch", expected_low)}
                if "v1_articulation" in keys or "v2_articulation" in keys:
                    return self._answer_call_c(questions, durations="half")
                if "superposition_choice" in keys:
                    return self._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            cfg = self._fast_config()
            cfg.instrument = inst_id
            cfg.speculative_prefetch = False
            engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
            engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
            snap = engine.run_sync()

            self.assertEqual(snap.status, "done")
            self.assertEqual(snap.instrument, inst_id)
            if inst_id == "euphonium":
                self.assertIn(expected_default_label, clef_criteria_seen["v1_clef"].values())
            else:
                self.assertNotIn("v1_clef", clef_criteria_seen)
                expected_clef = "Treble" if inst_id == "trumpet" else "Bass"
                self.assertEqual(snap.v1_clef, expected_clef)

    def test_brass_instrument_registry_and_engine_set_instrument(self) -> None:
        from brass_demo.models import (
            BRASS_INSTRUMENTS,
            BRASS_INSTRUMENT_LIST,
            BrassInstrumentId,
            DEFAULT_INSTRUMENT_ID,
            get_instrument_spec,
            normalize_instrument_id,
        )

        self.assertEqual(DEFAULT_INSTRUMENT_ID, "tuba")
        self.assertEqual(len(BRASS_INSTRUMENT_LIST), 3)
        self.assertEqual(
            [s.id for s in BRASS_INSTRUMENT_LIST],
            ["tuba", "euphonium", "trumpet"],
        )
        self.assertEqual(normalize_instrument_id(None), "tuba")
        self.assertEqual(normalize_instrument_id("Euphonium"), "euphonium")
        self.assertEqual(normalize_instrument_id(BrassInstrumentId.TRUMPET), "trumpet")
        with self.assertRaises(ValueError):
            normalize_instrument_id("kazoo")

        tuba = get_instrument_spec("tuba")
        self.assertEqual((tuba.midi_min, tuba.midi_max), (28, 60))
        baritone = BRASS_INSTRUMENTS["euphonium"]
        self.assertEqual((baritone.midi_min, baritone.midi_max), (40, 70))
        trumpet = BRASS_INSTRUMENTS["trumpet"]
        self.assertEqual((trumpet.midi_min, trumpet.midi_max), (52, 84))

        # Audio synth and engine set_instrument integration
        if BrassAudioSynth is not None:
            audio = BrassAudioSynth(enabled=False)
            self.assertEqual(audio.instrument, "tuba")
        else:
            class _StubAudio:
                def __init__(self) -> None:
                    self.instrument = "tuba"
                def set_instrument(self, inst: str) -> None:
                    self.instrument = inst
            audio = _StubAudio()  # type: ignore[assignment]
        emitted: list[BrassStateSnapshot] = []
        cfg = self._fast_config()
        engine = BrassDecisionEngine(
            client=FakeDecisionClient(lambda *_: {}),
            audio=audio,
            config=cfg,
            on_state=emitted.append,
        )
        self.assertEqual(engine.instrument, "tuba")

        engine.set_instrument("trumpet")
        self.assertEqual(engine.instrument, "trumpet")
        self.assertEqual(cfg.instrument, "trumpet")
        self.assertEqual(audio.instrument, "trumpet")
        self.assertEqual(emitted[-1].instrument, "trumpet")
        self.assertEqual(emitted[-1].v1_clef, "Treble")

        # Synthesize PCM for all 3 brass instruments without clipping or errors
        if synthesize_chord_pcm is not None:
            for inst_id, midi_val, note_str in (
                ("tuba", 36, "C2"),
                ("euphonium", 48, "C3"),
                ("trumpet", 60, "C4"),
            ):
                pcm = synthesize_chord_pcm(
                    [ActiveNote(midi=midi_val, note_name=note_str, velocity=96)],
                    duration_sec=0.1,
                    sample_rate=22050,
                    instrument=inst_id,
                )
                self.assertGreater(len(pcm), 0)


class TestBrassDomainFixes(unittest.TestCase):
    """Focused tests for brass-domain & monophonic overlap fixes (#1-#15)."""

    def test_no_overlapping_scroll_notes_and_clamped_durations(self) -> None:
        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = TestDecisionEngine._answer_setup_if_applicable(
                questions, {"time_signature": "4/4", "tempo_bpm": "96"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                return TestDecisionEngine._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "x..."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return TestDecisionEngine._answer_v1_rhythm_and_pedals(
                    questions, v1_masks="x..."
                )
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C3")}
            if "v1_articulation" in keys:
                # Try to pick 'whole' (4.0b) on beat 4 even though M2 beat 1 strikes 1.0b later
                return TestDecisionEngine._answer_call_c(questions, durations="whole")
            if "superposition_choice" in keys:
                measure = int(state["measure"])
                return TestDecisionEngine._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            if keys == {"is_song_done"}:
                measure = int(state["measure"])
                return {"is_song_done": _noul("is_song_done", 0.95 if measure >= 2 else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = TestDecisionEngine._fast_config(None)
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap = engine.run_sync()
        self.assertEqual(snap.status, "done")
        notes = snap.scroll_notes
        self.assertGreaterEqual(len(notes), 8)
        for i in range(len(notes) - 1):
            self.assertLessEqual(
                notes[i].start_tick + notes[i].duration_ticks,
                notes[i + 1].start_tick,
                f"Overlapping ScrollNotes at index {i}: {notes[i]} vs {notes[i+1]}",
            )

    def test_6_8_compound_meter_and_projected_state_instrument_fields(self) -> None:
        beat_nums_seen: list[list[int]] = []
        projected_states_seen: list[dict] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = TestDecisionEngine._answer_setup_if_applicable(
                questions, {"time_signature": "6/8", "tempo_bpm": "96"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                if threading.current_thread().name.startswith("brass-decider"):
                    projected_states_seen.append(dict(state))
                return TestDecisionEngine._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x.....", 2: "x....."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                beat_nums_seen.append([int(k.split("_b")[1].split("_")[0]) for k in sorted(keys)])
                return {q.key: _choice(q.key, "x.....") for q in questions}
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                return {questions[0].key: _choice(questions[0].key, "C5")}
            if "v1_articulation" in keys:
                return TestDecisionEngine._answer_call_c(questions, durations="dotted_quarter")
            if "superposition_choice" in keys:
                measure = int(state["measure"])
                return TestDecisionEngine._superposition_answers(
                    winner=1, is_song_done=0.95 if measure >= 2 else 0.1
                )
            if keys == {"is_song_done"}:
                measure = int(state["measure"])
                return {"is_song_done": _noul("is_song_done", 0.95 if measure >= 2 else 0.1)}
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = TestDecisionEngine._fast_config(None)
        cfg.instrument = "trumpet"
        cfg.speculative_prefetch = True
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap = engine.run_sync()
        self.assertEqual(snap.status, "done")
        # 6/8 has 2 compound beats (1 and 2) x 6 sixteenths = 12 ticks per bar
        self.assertEqual(beat_nums_seen[0], [1, 2])
        self.assertEqual(len(snap.scroll_notes), 4)
        self.assertEqual(
            [(sn.start_tick, sn.duration_ticks) for sn in snap.scroll_notes],
            [(0, 6), (6, 6), (12, 6), (18, 6)],
        )
        # Speculative prefetch projected_state includes all instrument fields (#13)
        self.assertTrue(projected_states_seen)
        self.assertEqual(projected_states_seen[0]["instrument"], "trumpet")
        self.assertIn("instrument_midi_min", projected_states_seen[0])
        self.assertIn("air_remaining", projected_states_seen[0])

    def test_clef_restrictions_and_flat_key_spelling(self) -> None:
        from brass_demo.models import midi_to_note_name

        self.assertEqual(midi_to_note_name(58, key_signature="Bb major"), "Bb3")
        self.assertEqual(midi_to_note_name(63, key_signature="Eb major"), "Eb4")
        self.assertEqual(midi_to_note_name(68, key_signature="Ab major"), "Ab4")

        for inst_id, expected_clefs, expected_snap_clef in (
            ("trumpet", set(), "Treble"),
            ("tuba", set(), "Bass"),
            ("euphonium", {"Bass", "Tenor"}, "Bass"),
        ):
            seen_clefs: set[str] = set()

            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
                for q in questions:
                    if q.key == "v1_clef":
                        seen_clefs.update(q.criteria.keys())
                setup_ans = TestDecisionEngine._answer_setup_if_applicable(
                    questions, {"key_signature": "Bb major"}
                )
                if setup_ans is not None:
                    return setup_ans
                keys = {q.key for q in questions}
                if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
                if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
                if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                    first_p = next(iter(questions[0].criteria.keys()))
                    return {questions[0].key: _choice(questions[0].key, first_p)}
                if "v1_articulation" in keys:
                    return TestDecisionEngine._answer_call_c(questions, durations="quarter")
                if "superposition_choice" in keys:
                    return TestDecisionEngine._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            cfg = TestDecisionEngine._fast_config(None)
            cfg.instrument = inst_id
            cfg.speculative_prefetch = False
            engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
            engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
            snap = engine.run_sync()
            self.assertEqual(snap.status, "done")
            self.assertEqual(seen_clefs, expected_clefs)
            self.assertEqual(snap.v1_clef, expected_snap_clef)

    def test_choice_questions_sent_to_client_always_have_2_to_255_options(self) -> None:
        """All choice questions sent to client must have 2 <= len(options) <= 255 across instruments, consecutive 16ths, and fast tempo."""
        for inst_id, bpm, mask in (
            ("tuba", "124", "x.x."),
            ("euphonium", "124", "xxxx"),
            ("trumpet", "124", "xxxx"),
        ):
            sent_choice_counts: list[tuple[str, int]] = []
            sent_keys_all_calls: list[list[str]] = []

            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel, _mask=mask, _bpm=bpm):
                sent_keys_all_calls.append([q.key for q in questions])
                for q in questions:
                    if q.qtype == "choice":
                        opt_count = len(q.criteria)
                        sent_choice_counts.append((q.key, opt_count))
                        self.assertGreaterEqual(
                            opt_count,
                            2,
                            f"{inst_id}: choice question {q.key!r} had {opt_count} options",
                        )
                        self.assertLessEqual(
                            opt_count,
                            255,
                            f"{inst_id}: choice question {q.key!r} had {opt_count} options",
                        )

                setup_ans = TestDecisionEngine._answer_setup_if_applicable(
                    questions,
                    {"tempo_bpm": _bpm, "time_signature": "4/4"},
                )
                if setup_ans is not None:
                    return setup_ans
                keys = {q.key for q in questions}
                if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks=_mask)
                if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks=_mask)
                if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                    first_p = next(iter(questions[0].criteria.keys()))
                    return {questions[0].key: _choice(questions[0].key, first_p)}
                if "v1_dynamic" in keys or any(k.endswith("_duration") for k in keys):
                    return TestDecisionEngine._answer_call_c(questions, durations="sixteenth")
                if "superposition_choice" in keys:
                    return TestDecisionEngine._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            cfg = TestDecisionEngine._fast_config(None)
            cfg.instrument = inst_id
            cfg.speculative_prefetch = False
            engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
            engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
            snap = engine.run_sync()
            self.assertEqual(snap.status, "done")
            self.assertTrue(sent_choice_counts)
            if inst_id in ("euphonium", "trumpet"):
                # Consecutive 16ths at 124 BPM collapse articulation to 1 option (legato)
                # and 16th-apart durations to 1 option (sixteenth); neither should hit the API.
                all_sent_keys = {k for batch in sent_keys_all_calls for k in batch}
                self.assertNotIn("v1_articulation", all_sent_keys)
                self.assertNotIn("v1_t0_duration", all_sent_keys)
                self.assertIn("v1_dynamic", all_sent_keys)

    def test_raw_decide_local_resolution_and_255_cap(self) -> None:
        """_raw_decide resolves <2-option choice locally without API calls and caps >255-option choices."""
        api_calls: list[list[tuple[str, int]]] = []

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            api_calls.append([(q.key, len(q.criteria)) for q in questions])
            return {
                q.key: _choice(q.key, next(iter(q.criteria.keys())))
                for q in questions
            }

        cfg = TestDecisionEngine._fast_config(None)
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)

        # All-local batch: 1-option choice must not call the client at all
        only_one = DecisionQuestion(
            key="single_opt",
            qtype="choice",
            instructions="Only one option",
            criteria={"legato": "Legato"},
        )
        res1 = engine._raw_decide([only_one])
        self.assertEqual(api_calls, [])
        self.assertEqual(res1.answers["single_opt"].choice, "legato")
        self.assertEqual(res1.answers["single_opt"].confidence, 1.0)

        # Mixed batch: 1-option choice resolved locally + >255-option choice capped to 255
        many_opts = {f"opt_{i}": f"Option {i}" for i in range(300)}
        big_q = DecisionQuestion(
            key="big_opt",
            qtype="choice",
            instructions="Many options",
            criteria=many_opts,
        )
        res2 = engine._raw_decide([only_one, big_q])
        self.assertEqual(len(api_calls), 1)
        self.assertEqual(api_calls[0], [("big_opt", 255)])
        self.assertEqual(res2.answers["single_opt"].choice, "legato")
        self.assertEqual(res2.answers["big_opt"].choice, "opt_0")

    def test_no_silent_bar_or_sparse_skeleton_when_air_healthy(self) -> None:
        """Active bars must not offer full silent bars or 1-beat sparse skeletons unless air is low."""
        qs_healthy = BrassDecisionEngine._build_v1_rhythm_stage1_questions(
            1, [1, 2, 3, 4], air_remaining=1.0
        )
        self.assertEqual([q.key for q in qs_healthy], ["v1_beat_skeleton"])
        skel_keys = list(qs_healthy[0].criteria.keys())
        self.assertNotIn("1", skel_keys)
        self.assertNotIn("2", skel_keys)
        self.assertNotIn("3", skel_keys)
        self.assertNotIn("4", skel_keys)
        self.assertEqual(skel_keys[0], "1,2,3,4")

        qs_catch = BrassDecisionEngine._build_v1_rhythm_stage1_questions(
            4, [1, 2, 3, 4], air_remaining=0.25
        )
        self.assertEqual([q.key for q in qs_catch], ["v1_beat_skeleton"])
        self.assertIn("1", qs_catch[0].criteria)

        qs_empty = BrassDecisionEngine._build_v1_rhythm_stage1_questions(
            5, [1, 2, 3, 4], air_remaining=0.10
        )
        self.assertEqual([q.key for q in qs_empty], ["v1_has_onsets", "v1_beat_skeleton"])

    def test_connected_durations_and_breath_cadence_per_instrument(self) -> None:
        """Durations avoid isolated 16th blips when air is healthy, and breath cadence matches brass range."""
        dur_criteria_seen: dict[str, list[str]] = {}

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            setup_ans = TestDecisionEngine._answer_setup_if_applicable(
                questions, {"time_signature": "4/4", "tempo_bpm": "96"}
            )
            if setup_ans is not None:
                return setup_ans
            keys = {q.key for q in questions}
            if "v1_beat_skeleton" in keys or "v1_has_onsets" in keys:
                return TestDecisionEngine._answer_v1_rhythm_and_pedals(
                    questions, v1_masks={1: "x...", 2: "x...", 3: "x...", 4: "x..."}
                )
            if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
            if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                first_p = next(iter(questions[0].criteria.keys()))
                return {questions[0].key: _choice(questions[0].key, first_p)}
            if "v1_articulation" in keys:
                for q in questions:
                    if q.key.endswith("_duration"):
                        dur_criteria_seen[q.key] = list(q.criteria.keys())
                return TestDecisionEngine._answer_call_c(questions, durations="quarter")
            if "superposition_choice" in keys:
                return TestDecisionEngine._superposition_answers(winner=1, is_song_done=0.95)
            raise AssertionError(f"Unexpected batch: {keys}")

        cfg = TestDecisionEngine._fast_config(None)
        cfg.instrument = "euphonium"
        cfg.speculative_prefetch = False
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
        snap = engine.run_sync()
        self.assertEqual(snap.status, "done")
        self.assertIn("v1_t0_duration", dur_criteria_seen)
        self.assertNotIn("sixteenth", dur_criteria_seen["v1_t0_duration"])
        self.assertEqual(dur_criteria_seen["v1_t0_duration"][0], "quarter")

        from brass_demo.decision_tree import _BREATH_CATCH_THRESHOLD, _compute_air_burn_per_tick

        expected_bars = {
            "tuba": (2, 4, 48),
            "euphonium": (3, 6, 55),
            "trumpet": (4, 8, 67),
        }
        for inst, (min_bars, max_bars, midi) in expected_bars.items():
            air = 1.0
            bars = 0
            burn_per_bar = 16 * _compute_air_burn_per_tick(inst, midi, 88)
            while air > _BREATH_CATCH_THRESHOLD and bars < 20:
                air -= burn_per_bar
                bars += 1
            self.assertGreaterEqual(bars, min_bars, f"{inst} ran out too fast: {bars} bars")
            self.assertLessEqual(bars, max_bars, f"{inst} lasted too long: {bars} bars")

    def test_brass_style_registry_and_engine_set_style(self) -> None:
        from brass_demo.models import (
            BRASS_STYLE_LIST,
            BRASS_STYLE_OPTIONS,
            BRASS_STYLES,
            DEFAULT_STYLE_ID,
            RANDOM_STYLE_ID,
            get_style_spec,
            normalize_style_id,
            pick_key_for_style,
            resolve_concrete_style_id,
        )

        self.assertEqual(DEFAULT_STYLE_ID, "random")
        self.assertEqual(RANDOM_STYLE_ID, "random")
        self.assertEqual(
            [s.id for s in BRASS_STYLE_LIST],
            [
                "big_band",
                "brass_fanfare",
                "classical_lyrical",
                "romantic_expressive",
                "jazz_solo",
                "minimalist_pulse",
            ],
        )
        self.assertEqual(
            [s.display_name for s in BRASS_STYLE_OPTIONS],
            [
                "Random",
                "Big band",
                "Brass fanfare",
                "Classical lyrical",
                "Romantic expressive",
                "Jazz solo",
                "Minimalist pulse",
            ],
        )
        self.assertEqual(normalize_style_id(None), "random")
        self.assertEqual(normalize_style_id("Big band"), "big_band")
        self.assertEqual(normalize_style_id("big-band"), "big_band")
        self.assertEqual(get_style_spec("random").display_name, "Random")
        self.assertEqual(get_style_spec("big_band").display_name, "Big band")
        self.assertIn("Bb major", BRASS_STYLES["big_band"].key_pool)

        import random as _random

        rng = _random.Random(42)
        resolved = resolve_concrete_style_id("random", rng=rng)
        self.assertIn(resolved, BRASS_STYLES)
        picked_key = pick_key_for_style("big_band", rng=rng)
        self.assertIn(picked_key, BRASS_STYLES["big_band"].key_pool)

        def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
            return {}

        cfg = TestDecisionEngine._fast_config(None)
        engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
        self.assertEqual(engine.style, "random")

        engine.set_style("big_band")
        self.assertEqual(engine.style, "big_band")
        self.assertEqual(cfg.style, "big_band")
        snap = engine._snapshot()
        self.assertEqual(snap.style, "big_band")
        self.assertEqual(snap.musical_style, "big_band")

        engine.set_style("random")
        self.assertEqual(engine.style, "random")
        self.assertEqual(cfg.style, "random")

        with self.assertRaises(ValueError):
            engine.set_style("invalid_style")

    def test_setup_resolves_random_and_big_band_style_without_llm_key_or_style_questions(self) -> None:
        from brass_demo.models import BRASS_STYLES

        for configured_style in ("random", "big_band"):
            setup_question_keys: list[str] = []
            observed_states: list[dict] = []

            def resolver(state, questions: list[DecisionQuestion], _call_no: int, _cancel):
                observed_states.append(dict(state))
                setup_ans = TestDecisionEngine._answer_setup_if_applicable(questions)
                if setup_ans is not None:
                    setup_question_keys.extend(q.key for q in questions)
                    return setup_ans
                keys = {q.key for q in questions}
                if "v1_has_onsets" in keys or "v1_beat_skeleton" in keys:
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
                if all(k.startswith("v1_b") and k.endswith("_mask") for k in keys):
                    return TestDecisionEngine._answer_v1_rhythm_and_pedals(questions, v1_masks="x...")
                if len(questions) == 1 and questions[0].key.endswith("_pitch"):
                    first_p = next(iter(questions[0].criteria.keys()))
                    return {questions[0].key: _choice(questions[0].key, first_p)}
                if "v1_articulation" in keys:
                    return TestDecisionEngine._answer_call_c(questions, durations="quarter")
                if "superposition_choice" in keys:
                    return TestDecisionEngine._superposition_answers(winner=1, is_song_done=0.95)
                raise AssertionError(f"Unexpected batch: {keys}")

            cfg = TestDecisionEngine._fast_config(None)
            cfg.style = configured_style
            cfg.speculative_prefetch = False
            engine = BrassDecisionEngine(client=FakeDecisionClient(resolver), config=cfg)
            engine._sleep_until = lambda _end: None  # type: ignore[method-assign]
            snap = engine.run_sync()
            self.assertEqual(snap.status, "done")
            self.assertNotIn("key_signature", setup_question_keys)
            self.assertNotIn("musical_style", setup_question_keys)
            self.assertIn(snap.musical_style, BRASS_STYLES)
            if configured_style == "big_band":
                self.assertEqual(snap.musical_style, "big_band")
                self.assertTrue(
                    any("Big band" in str(st.get("style_prompt", "")) for st in observed_states)
                )
                self.assertTrue(
                    any("Swing-era big band" in str(st.get("style_guidance", "")) for st in observed_states)
                )
            self.assertIn(snap.key_signature, BRASS_STYLES[snap.musical_style].key_pool)


if __name__ == "__main__":
    unittest.main()
