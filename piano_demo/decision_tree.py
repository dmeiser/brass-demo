"""Human Pianist Decision Tree engine driven by SystemOneDecisionClient."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import threading
from typing import Any

from piano_demo.audio import PianoAudioSynth
from piano_demo.config import AppConfig
from piano_demo.decision_client import (
    DecisionAnswer,
    DecisionModelError,
    DecisionQuestion,
    SystemOneDecisionClient,
)
from piano_demo.models import (
    ActiveNote,
    DecisionTraceEntry,
    PedalState,
    PianoStateSnapshot,
    midi_to_note_name,
    note_name_to_midi,
)

_DURATION_BEATS: dict[str, float] = {
    "sixteenth": 0.25,
    "eighth": 0.5,
    "quarter": 1.0,
    "half": 2.0,
    "whole": 4.0,
}

_DYNAMIC_VELOCITY: dict[str, int] = {
    "pp": 42,
    "p": 56,
    "mp": 72,
    "mf": 88,
    "f": 106,
    "ff": 120,
}

_TIME_SIG_BEATS: dict[str, float] = {
    "2/4": 2.0,
    "3/4": 3.0,
    "4/4": 4.0,
    "6/8": 3.0,
}

_LH_PITCH_CRITERIA: dict[str, str] = {
    "C2": "Deep bass C2",
    "D2": "Low bass D2",
    "E2": "Low bass E2",
    "F2": "Bass F2",
    "G2": "Bass G2",
    "A2": "Bass A2",
    "Bb2": "Bass Bb2",
    "B2": "Bass B2",
    "C3": "Tenor C3",
    "D3": "Tenor D3",
    "Eb3": "Tenor Eb3",
    "E3": "Tenor E3",
    "F3": "Tenor F3",
    "F#3": "Tenor F#3",
    "G3": "Tenor G3",
    "Ab3": "Tenor Ab3",
    "A3": "Tenor A3",
    "Bb3": "Tenor Bb3",
    "B3": "Tenor B3",
    "C4": "Middle C4",
}

_RH_PITCH_CRITERIA: dict[str, str] = {
    "C4": "Middle C4",
    "D4": "Treble D4",
    "Eb4": "Treble Eb4",
    "E4": "Treble E4",
    "F4": "Treble F4",
    "F#4": "Treble F#4",
    "G4": "Treble G4",
    "Ab4": "Treble Ab4",
    "A4": "Treble A4",
    "Bb4": "Treble Bb4",
    "B4": "Treble B4",
    "C5": "Upper C5",
    "D5": "Upper D5",
    "Eb5": "Upper Eb5",
    "E5": "Upper E5",
    "F5": "Upper F5",
    "F#5": "Upper F#5",
    "G5": "Upper G5",
    "A5": "Upper A5",
    "C6": "High C6",
}


class _StoppedSignal(Exception):
    """Internal cooperative cancellation signal."""


class PianoDecisionEngine:
    """Executes the Human Pianist Decision Tree via System One decisions."""

    def __init__(
        self,
        client: SystemOneDecisionClient | Any,
        audio: PianoAudioSynth | None = None,
        config: AppConfig | None = None,
        on_state: Callable[[PianoStateSnapshot], None] | None = None,
        on_decision: Callable[[DecisionTraceEntry], None] | None = None,
    ) -> None:
        self._client = client
        self._audio = audio
        self._config = config or AppConfig()
        self._on_state = on_state
        self._on_decision = on_decision

        self._stop_event = threading.Event()
        self._run_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False

        self._max_measures = max(1, int(getattr(self._config, "max_measures", 16)))
        self._default_bpm = max(20, int(getattr(self._config, "default_bpm", 100)))

        # Live musical state
        self._status = "idle"
        self._key_signature = "C major"
        self._time_signature = "4/4"
        self._bpm = self._default_bpm
        self._musical_style = "classical_lyrical"
        self._measure = 1
        self._beat = 1.0
        self._active_notes: list[ActiveNote] = []
        self._pedals = PedalState()
        self._current_stage = "Idle"
        self._last_decision: DecisionTraceEntry | None = None
        self._error_message: str | None = None
        self._step_id = 0
        self._recent_notes: list[str] = []

    def start(self) -> None:
        """Start the decision engine asynchronously on a background thread."""
        with self._run_lock:
            if self._running or (self._thread is not None and self._thread.is_alive()):
                return
            self._stop_event.clear()
            self._running = True
            self._reset_musical_state()
            self._status = "starting"
            self._current_stage = "Starting"
            self._emit_state()
            self._thread = threading.Thread(
                target=self._worker_entry,
                name="piano-decision-engine",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Cooperatively stop the running engine, release keys/pedals, and halt audio."""
        self._stop_event.set()
        if self._audio is not None:
            self._audio.stop_all()

        with self._run_lock:
            thread = self._thread

        if (
            thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            thread.join(timeout=3.0)

        with self._run_lock:
            self._running = False
            self._release_all_resources()
            self._status = "idle"
            self._current_stage = "Idle"
            self._error_message = None
            self._emit_state()

    def is_running(self) -> bool:
        """Return True while the engine is actively executing."""
        with self._run_lock:
            return self._running or (
                self._thread is not None and self._thread.is_alive()
            )

    def run_sync(self, max_steps: int | None = None) -> PianoStateSnapshot:
        """Run the decision tree synchronously in the current thread."""
        with self._run_lock:
            if self._running:
                raise RuntimeError("PianoDecisionEngine is already running")
            self._stop_event.clear()
            self._running = True
            self._reset_musical_state()
            self._status = "starting"
            self._current_stage = "Starting"
            self._emit_state()

        try:
            return self._execute(max_steps=max_steps)
        finally:
            with self._run_lock:
                self._running = False

    def _worker_entry(self) -> None:
        try:
            self._execute(max_steps=None)
        finally:
            with self._run_lock:
                self._running = False

    def _reset_musical_state(self) -> None:
        self._key_signature = "C major"
        self._time_signature = "4/4"
        self._bpm = self._default_bpm
        self._musical_style = "classical_lyrical"
        self._measure = 1
        self._beat = 1.0
        self._active_notes = []
        self._pedals = PedalState(sustain=False, soft=False)
        self._last_decision = None
        self._error_message = None
        self._step_id = 0
        self._recent_notes = []

    def _release_all_resources(self) -> None:
        self._active_notes.clear()
        self._pedals = PedalState(sustain=False, soft=False)
        if self._audio is not None:
            self._audio.stop_all()

    def _free_fingers(self, hand: str) -> int:
        held = sum(
            1
            for n in self._active_notes
            if n.hand == hand and not n.sustained_by_pedal
        )
        return max(0, 5 - held)

    def _snapshot(self) -> PianoStateSnapshot:
        return PianoStateSnapshot(
            status=self._status,
            key_signature=self._key_signature,
            time_signature=self._time_signature,
            bpm=self._bpm,
            measure=self._measure,
            beat=round(self._beat, 3),
            active_notes=[replace(n) for n in self._active_notes],
            pedals=PedalState(sustain=self._pedals.sustain, soft=self._pedals.soft),
            lh_free_fingers=self._free_fingers("LH"),
            rh_free_fingers=self._free_fingers("RH"),
            current_stage=self._current_stage,
            last_decision=replace(self._last_decision) if self._last_decision else None,
            error_message=self._error_message,
        )

    def _emit_state(self) -> PianoStateSnapshot:
        snap = self._snapshot()
        if self._on_state is not None:
            self._on_state(snap)
        return snap

    def _emit_decision(self, entry: DecisionTraceEntry) -> None:
        self._last_decision = entry
        if self._on_decision is not None:
            self._on_decision(entry)

    def _check_stopped(self) -> None:
        if self._stop_event.is_set():
            raise _StoppedSignal()

    def _state_context(self) -> dict[str, Any]:
        return {
            "key_signature": self._key_signature,
            "time_signature": self._time_signature,
            "bpm": self._bpm,
            "musical_style": self._musical_style,
            "measure": self._measure,
            "max_measures": self._max_measures,
            "beat": round(self._beat, 2),
            "lh_free_fingers": self._free_fingers("LH"),
            "rh_free_fingers": self._free_fingers("RH"),
            "held_notes": [
                {
                    "note": n.note_name,
                    "hand": n.hand,
                    "finger": n.finger,
                    "remaining_beats": round(n.remaining_beats, 2),
                }
                for n in self._active_notes
                if not n.sustained_by_pedal
            ],
            "pedals": {
                "sustain": self._pedals.sustain,
                "soft": self._pedals.soft,
            },
            "recent_notes": list(self._recent_notes[-6:]),
        }

    def _ask(
        self,
        stage: str,
        questions: list[DecisionQuestion],
        detail_fn: Callable[[str, DecisionAnswer | None], str] | None = None,
    ) -> dict[str, DecisionAnswer]:
        self._check_stopped()
        self._status = "thinking"
        self._current_stage = stage
        self._emit_state()

        try:
            response = self._client.decide(
                self._state_context(),
                questions,
                cancel_event=self._stop_event,
            )
        except DecisionModelError:
            if self._stop_event.is_set():
                raise _StoppedSignal()
            raise

        self._check_stopped()
        answers = response.answers or {}

        for q in questions:
            ans = answers.get(q.key)
            choice_str, confidence, probs, detail = self._format_answer_trace(q, ans)
            if detail_fn is not None:
                extra = detail_fn(q.key, ans)
                if extra:
                    detail = f"{detail}; {extra}" if detail else extra

            self._step_id += 1
            entry = DecisionTraceEntry(
                step_id=self._step_id,
                stage=stage,
                question=q.instructions,
                choice=choice_str,
                confidence=confidence,
                probabilities=probs,
                detail=detail,
            )
            self._emit_decision(entry)

        return answers

    @staticmethod
    def _format_answer_trace(
        q: DecisionQuestion, ans: DecisionAnswer | None
    ) -> tuple[str, float, dict[str, float], str]:
        if ans is None:
            fallback = (
                next(iter(q.criteria.keys()))
                if isinstance(q.criteria, dict) and q.criteria
                else "default"
            )
            return fallback, 0.0, {}, "missing answer (fallback)"

        if ans.refusal:
            fallback = (
                next(iter(q.criteria.keys()))
                if isinstance(q.criteria, dict) and q.criteria
                else "no"
            )
            return fallback, 0.0, dict(ans.probabilities), f"refusal: {ans.refusal}"

        if q.qtype == "noul":
            val = float(ans.noul if ans.noul is not None else 0.0)
            label = "yes" if val >= 0.5 else "no"
            conf = val if val >= 0.5 else (1.0 - val)
            return f"{label} ({val:.2f})", max(0.0, min(1.0, conf)), dict(ans.probabilities), ""

        if q.qtype == "score":
            sc = ans.score if ans.score is not None else 0
            return str(sc), float(ans.confidence), dict(ans.probabilities), ""

        choice = ans.choice or ""
        if isinstance(q.criteria, dict) and q.criteria and choice not in q.criteria:
            choice = next(iter(q.criteria.keys()))
        return choice, float(ans.confidence), dict(ans.probabilities), ""

    @staticmethod
    def _pick_choice(
        answers: dict[str, DecisionAnswer],
        key: str,
        valid_options: dict[str, Any] | list[str] | tuple[str, ...],
        default: str | None = None,
    ) -> str:
        ans = answers.get(key)
        if ans is not None and not ans.refusal and ans.choice in valid_options:
            return ans.choice
        if default is not None and default in valid_options:
            return default
        return next(iter(valid_options))

    def _sleep_beats(self, beats: float) -> None:
        beat_sec = 60.0 / max(20, self._bpm)
        total_sec = max(0.0, float(beats)) * beat_sec
        if total_sec <= 0.0:
            return
        deadline = threading.Event()
        # Sleep in <=20ms slices on _stop_event so Stop aborts nearly instantaneously.
        import time

        end_time = time.monotonic() + total_sec
        while True:
            self._check_stopped()
            remaining = end_time - time.monotonic()
            if remaining <= 0.0:
                break
            if self._stop_event.wait(timeout=min(0.02, remaining)):
                raise _StoppedSignal()
        del deadline

    def _execute(self, max_steps: int | None = None) -> PianoStateSnapshot:
        try:
            self._run_setup_stage()
            steps_done = 0

            while self._measure <= self._max_measures:
                self._check_stopped()
                if max_steps is not None and steps_done >= max_steps:
                    break

                self._run_musical_event()
                steps_done += 1

                if max_steps is not None and steps_done >= max_steps:
                    break

                if self._measure > self._max_measures:
                    break

                if self._run_completion_and_navigation():
                    break

            self._run_ending_sequence()
            return self._emit_state()
        except _StoppedSignal:
            self._release_all_resources()
            self._status = "idle"
            self._current_stage = "Idle"
            self._error_message = None
            return self._emit_state()
        except Exception as exc:  # noqa: BLE001 - surface cleanly in snapshot
            self._release_all_resources()
            self._status = "error"
            self._current_stage = "Error"
            self._error_message = str(exc)
            return self._emit_state()

    def _run_setup_stage(self) -> None:
        questions = [
            DecisionQuestion(
                key="key_signature",
                qtype="choice",
                instructions="Sub-Flow A: Choose the key signature for this piano piece.",
                criteria={
                    "C major": "No sharps or flats",
                    "G major": "1 sharp (F#)",
                    "F major": "1 flat (Bb)",
                    "D minor": "1 flat (Bb), minor tonality",
                    "A minor": "No sharps/flats, minor tonality",
                    "Eb major": "3 flats (Bb, Eb, Ab)",
                },
            ),
            DecisionQuestion(
                key="time_signature",
                qtype="choice",
                instructions="Sub-Flow A: Choose the time signature / meter.",
                criteria={
                    "4/4": "Common time (4 quarter beats per bar)",
                    "3/4": "Waltz time (3 quarter beats per bar)",
                    "6/8": "Compound duple (6 eighth subdivisions)",
                    "2/4": "March time (2 quarter beats per bar)",
                },
            ),
            DecisionQuestion(
                key="tempo_bpm",
                qtype="choice",
                instructions="Sub-Flow A: Choose the starting tempo in BPM.",
                criteria={
                    "72": "Adagio (72 BPM)",
                    "96": "Andante (96 BPM)",
                    "108": "Moderato (108 BPM)",
                    "124": "Allegro (124 BPM)",
                },
            ),
            DecisionQuestion(
                key="musical_style",
                qtype="choice",
                instructions="Sub-Flow A: Choose the musical style and accompaniment character.",
                criteria={
                    "classical_lyrical": "Balanced melody and classical harmony",
                    "romantic_expressive": "Warm arpeggios and expressive pedaling",
                    "jazz_voicing": "Extended harmonic voicings",
                    "minimalist_pulse": "Steady rhythmic pulse and motifs",
                },
            ),
        ]
        answers = self._ask("Setup", questions)
        self._key_signature = self._pick_choice(
            answers, "key_signature", questions[0].criteria, "C major"
        )
        self._time_signature = self._pick_choice(
            answers, "time_signature", questions[1].criteria, "4/4"
        )
        tempo_choice = self._pick_choice(
            answers, "tempo_bpm", questions[2].criteria, None
        )
        try:
            self._bpm = max(20, int(tempo_choice))
        except ValueError:
            self._bpm = self._default_bpm
        self._musical_style = self._pick_choice(
            answers, "musical_style", questions[3].criteria, "classical_lyrical"
        )
        self._emit_state()

    def _run_musical_event(self) -> None:
        lh_free = self._free_fingers("LH")
        rh_free = self._free_fingers("RH")
        total_free = min(10, lh_free + rh_free)

        count_criteria: dict[str, str] = {
            "0": "0 notes (rest or hold currently ringing notes)"
        }
        for k in range(1, total_free + 1):
            count_criteria[str(k)] = f"Play {k} new note{'s' if k > 1 else ''}"

        count_q = DecisionQuestion(
            key="note_count",
            qtype="choice",
            instructions=(
                f"SEED: Should I play 0, 1, 2... up to {total_free} notes? "
                f"(Free fingers: LH={lh_free}, RH={rh_free})"
            ),
            criteria=count_criteria,
        )
        count_ans = self._ask("Event Count", [count_q])
        note_count_str = self._pick_choice(count_ans, "note_count", count_criteria, "0")
        note_count = int(note_count_str)

        if note_count == 0:
            step_beats = self._handle_rest_event()
            newly_struck: list[ActiveNote] = []
        else:
            planned_notes = self._handle_notes_config(note_count, lh_free, rh_free)
            planned_notes = self._handle_hand_span_gate(planned_notes)
            self._handle_pedals()
            newly_struck = self._strike_planned_notes(planned_notes)
            step_beats = self._next_step_beats(newly_struck)

        # Execute & Emit Playing Snapshot
        self._status = "playing"
        self._current_stage = "Playing"
        if self._audio is not None and newly_struck:
            self._audio.play_notes(newly_struck, self._bpm, self._pedals)
        self._emit_state()

        # Cooperative timed hold until earliest finger release or rest end
        self._sleep_beats(step_beats)

        # Polyphonic Release Loop & Barline Advancement
        self._advance_and_release_polyphony(step_beats)

    def _handle_rest_event(self) -> float:
        dur_criteria = {
            "quarter": "Quarter rest (1.0 beat)",
            "eighth": "Eighth rest (0.5 beats)",
            "half": "Half rest (2.0 beats)",
            "whole": "Whole rest (4.0 beats)",
        }
        behavior_criteria = {
            "hold_ringing": "Keep currently held fingers / sustain pedal ringing",
            "damp_all": "Lift sustain pedal to damp sustained strings",
        }
        questions = [
            DecisionQuestion(
                key="rest_duration",
                qtype="choice",
                instructions="Sub-Flow B (Rest): Choose rest duration.",
                criteria=dur_criteria,
            ),
            DecisionQuestion(
                key="rest_behavior",
                qtype="choice",
                instructions="Sub-Flow B (Rest): Hold ringing notes or damp pedal?",
                criteria=behavior_criteria,
            ),
        ]
        answers = self._ask("Rest", questions)
        dur_name = self._pick_choice(answers, "rest_duration", dur_criteria, "quarter")
        behavior = self._pick_choice(
            answers, "rest_behavior", behavior_criteria, "hold_ringing"
        )
        if behavior == "damp_all":
            self._pedals.sustain = False
            self._clear_pedal_sustained_notes()

        rest_beats = _DURATION_BEATS[dur_name]
        held_finger_notes = [n for n in self._active_notes if not n.sustained_by_pedal]
        if held_finger_notes:
            earliest_held = min(n.remaining_beats for n in held_finger_notes)
            return max(0.25, min(rest_beats, earliest_held))
        return rest_beats

    def _handle_notes_config(
        self, note_count: int, lh_free: int, rh_free: int
    ) -> list[dict[str, Any]]:
        # Sub-Flow B: Hand Split within free finger budgets
        split_criteria: dict[str, str] = {}
        split_pairs: dict[str, tuple[int, int]] = {}
        for lh_c in range(0, min(lh_free, note_count) + 1):
            rh_c = note_count - lh_c
            if 0 <= rh_c <= rh_free:
                key = f"LH{lh_c}_RH{rh_c}"
                split_criteria[key] = f"Left Hand: {lh_c}, Right Hand: {rh_c}"
                split_pairs[key] = (lh_c, rh_c)

        if len(split_criteria) == 1:
            split_key = next(iter(split_criteria))
        else:
            split_q = DecisionQuestion(
                key="hand_split",
                qtype="choice",
                instructions=(
                    f"Sub-Flow B: Split {note_count} note(s) between "
                    f"Left Hand (max {lh_free}) and Right Hand (max {rh_free})."
                ),
                criteria=split_criteria,
            )
            split_ans = self._ask("Hand Split", [split_q])
            split_key = self._pick_choice(split_ans, "hand_split", split_criteria)

        lh_c, rh_c = split_pairs[split_key]
        hands_plan = [("LH", pos, lh_c) for pos in range(lh_c)] + [
            ("RH", pos, rh_c) for pos in range(rh_c)
        ]
        recent_str = ", ".join(self._recent_notes[-4:]) if self._recent_notes else "start of piece"

        # Sub-Flow C: Per-note pitch, duration, articulation, dynamics (batched in 1-2 calls)
        per_note_questions: list[DecisionQuestion] = []
        for idx, (hand, hand_pos, hand_total) in enumerate(hands_plan, start=1):
            pitch_criteria = _LH_PITCH_CRITERIA if hand == "LH" else _RH_PITCH_CRITERIA
            voice_role = self._voice_role_hint(hand, hand_pos, hand_total)
            per_note_questions.extend(
                [
                    DecisionQuestion(
                        key=f"note_{idx}_pitch",
                        qtype="choice",
                        instructions=(
                            f"SEED: Which note is note {idx} ({hand}, role: {voice_role}) "
                            f"in {self._key_signature} (M{self._measure} B{self._beat:.1f}; "
                            f"recent: {recent_str})? Progress harmonically/melodically and "
                            "choose a distinct pitch from other notes in this chord."
                        ),
                        criteria=pitch_criteria,
                    ),
                    DecisionQuestion(
                        key=f"note_{idx}_duration",
                        qtype="choice",
                        instructions=(
                            f"SEED: Should note {idx} be a sixteenth, eighth, "
                            "quarter, half, or whole?"
                        ),
                        criteria={
                            "sixteenth": "0.25 beats",
                            "eighth": "0.5 beats",
                            "quarter": "1.0 beat",
                            "half": "2.0 beats",
                            "whole": "4.0 beats",
                        },
                    ),
                    DecisionQuestion(
                        key=f"note_{idx}_articulation",
                        qtype="choice",
                        instructions=f"Sub-Flow C: Articulation for note {idx}?",
                        criteria={
                            "legato": "Smooth connected release",
                            "non_legato": "Natural detached touch",
                            "staccato": "Short crisp release",
                            "tenuto": "Full sustained weight",
                            "accent": "Emphasized strike",
                        },
                    ),
                    DecisionQuestion(
                        key=f"note_{idx}_dynamic",
                        qtype="choice",
                        instructions=f"Sub-Flow C: Dynamic level for note {idx}?",
                        criteria={
                            "pp": "Pianissimo (very soft)",
                            "p": "Piano (soft)",
                            "mp": "Mezzo-piano (moderately soft)",
                            "mf": "Mezzo-forte (moderately loud)",
                            "f": "Forte (loud)",
                            "ff": "Fortissimo (very loud)",
                        },
                    ),
                ]
            )

        answers: dict[str, DecisionAnswer] = {}
        # Batch up to 3 notes (12 questions) per System One call to stay snappy.
        batch_size = 12
        for start_i in range(0, len(per_note_questions), batch_size):
            batch = per_note_questions[start_i : start_i + batch_size]
            answers.update(self._ask("Per-Note Config", batch))

        planned: list[dict[str, Any]] = []
        used_midis: set[int] = set()
        for idx, (hand, _hand_pos, _hand_total) in enumerate(hands_plan, start=1):
            pitch_criteria = _LH_PITCH_CRITERIA if hand == "LH" else _RH_PITCH_CRITERIA
            pitch_name = self._pick_choice(
                answers, f"note_{idx}_pitch", pitch_criteria
            )
            midi = note_name_to_midi(pitch_name)
            # Prevent two brand-new notes in the same event striking the exact same key.
            if midi in used_midis:
                midi = self._pick_harmonious_fallback(midi, pitch_criteria, used_midis)
            used_midis.add(midi)

            dur_key = self._pick_choice(
                answers, f"note_{idx}_duration", _DURATION_BEATS, "quarter"
            )
            artic = self._pick_choice(
                answers,
                f"note_{idx}_articulation",
                ("legato", "non_legato", "staccato", "tenuto", "accent"),
                "legato",
            )
            dyn_key = self._pick_choice(
                answers, f"note_{idx}_dynamic", _DYNAMIC_VELOCITY, "mf"
            )
            planned.append(
                {
                    "midi": midi,
                    "note_name": midi_to_note_name(midi),
                    "hand": hand,
                    "duration_beats": _DURATION_BEATS[dur_key],
                    "velocity": _DYNAMIC_VELOCITY[dyn_key],
                    "articulation": artic,
                }
            )
        return planned

    @staticmethod
    def _voice_role_hint(hand: str, pos: int, total: int) -> str:
        if hand == "LH":
            if total <= 1:
                return "bass root / foundation"
            if pos == 0:
                return "lowest bass root (C2-B2)"
            if pos == total - 1:
                return "upper bass fifth or tenor voice (C3-C4)"
            return "middle bass harmonic fifth/third (G2-G3)"

        if total <= 1:
            return "top melody line"
        if pos == 0:
            return "lower harmony third/sixth (C4-B4)"
        if pos == total - 1:
            return "top soprano melody (G4-C6)"
        return "inner harmony voice (E4-E5)"

    @staticmethod
    def _pick_harmonious_fallback(
        base_midi: int,
        pitch_criteria: dict[str, str],
        used_midis: set[int],
    ) -> int:
        """Choose the nearest consonant interval (fifth, third, octave) not yet used."""
        available = [note_name_to_midi(name) for name in pitch_criteria]
        avail_set = set(available)
        for offset in (7, 4, 3, 12, 5, -5, -4, -3, -7, 9, 2):
            candidate = base_midi + offset
            if candidate in avail_set and candidate not in used_midis:
                return candidate
        for candidate in available:
            if candidate not in used_midis:
                return candidate
        return base_midi

    def _hand_span_semitones(self, hand: str, planned: list[dict[str, Any]]) -> int:
        midis = [n["midi"] for n in planned if n["hand"] == hand]
        midis.extend(
            n.midi
            for n in self._active_notes
            if n.hand == hand and not n.sustained_by_pedal
        )
        if len(midis) < 2:
            return 0
        return max(midis) - min(midis)

    def _handle_hand_span_gate(
        self, planned: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        lh_span = self._hand_span_semitones("LH", planned)
        rh_span = self._hand_span_semitones("RH", planned)

        over_hands: list[str] = []
        if lh_span > 12:
            over_hands.append("LH")
        if rh_span > 12:
            over_hands.append("RH")
        if not over_hands:
            return planned

        for hand in over_hands:
            other = "RH" if hand == "LH" else "LH"
            other_planned = sum(1 for n in planned if n["hand"] == other)
            other_free_after = self._free_fingers(other) - other_planned
            hand_new_notes = [n for n in planned if n["hand"] == hand]

            criteria: dict[str, str] = {
                "roll": f"Roll / arpeggiate {hand} chord rapidly",
            }
            if other_free_after >= 1 and hand_new_notes:
                criteria["borrow_other_hand"] = (
                    f"Redistribute innermost {hand} note to {other}"
                )

            span_val = self._hand_span_semitones(hand, planned)
            q = DecisionQuestion(
                key="hand_span_adaptation",
                qtype="choice",
                instructions=(
                    f"Hand-Span Gate: {hand} span is {span_val} semitones (>12). "
                    "Roll chord or borrow finger from other hand?"
                ),
                criteria=criteria,
            )
            answers = self._ask("Hand-Span Check", [q])
            choice = self._pick_choice(answers, "hand_span_adaptation", criteria, "roll")

            if choice == "borrow_other_hand" and other_free_after >= 1 and hand_new_notes:
                # Move the note closest to the center (highest for LH, lowest for RH).
                target = (
                    max(hand_new_notes, key=lambda n: n["midi"])
                    if hand == "LH"
                    else min(hand_new_notes, key=lambda n: n["midi"])
                )
                target["hand"] = other
            elif choice == "roll":
                for note_item in hand_new_notes:
                    if "rolled" not in note_item["articulation"]:
                        note_item["articulation"] = f"{note_item['articulation']}+rolled"

        return planned

    def _handle_pedals(self) -> None:
        sustain_criteria = {
            "up": "Sustain pedal up (dry, clean finger release)",
            "down": "Sustain pedal down (full damper resonance)",
            "re_pedal": "Re-pedal (briefly lift to clear harmony, then press)",
        }
        soft_criteria = {
            "up": "Soft pedal up (normal tone)",
            "down": "Soft pedal down (una corda muted tone)",
        }
        questions = [
            DecisionQuestion(
                key="sustain_pedal",
                qtype="choice",
                instructions="Sub-Flow D1: Right foot damper (sustain) pedal?",
                criteria=sustain_criteria,
            ),
            DecisionQuestion(
                key="soft_pedal",
                qtype="choice",
                instructions="Sub-Flow D1: Left foot soft (una corda) pedal?",
                criteria=soft_criteria,
            ),
        ]
        answers = self._ask("Pedals", questions)
        sustain_choice = self._pick_choice(answers, "sustain_pedal", sustain_criteria, "up")
        soft_choice = self._pick_choice(answers, "soft_pedal", soft_criteria, "up")

        if sustain_choice == "up":
            self._pedals.sustain = False
            self._clear_pedal_sustained_notes()
        elif sustain_choice == "re_pedal":
            self._clear_pedal_sustained_notes()
            self._pedals.sustain = True
        else:
            self._pedals.sustain = True

        self._pedals.soft = soft_choice == "down"

    def _clear_pedal_sustained_notes(self) -> None:
        self._active_notes = [
            n for n in self._active_notes if not n.sustained_by_pedal
        ]

    def _strike_planned_notes(self, planned: list[dict[str, Any]]) -> list[ActiveNote]:
        # Remove any pedal-sustained ghost or re-struck note on the exact same MIDI key.
        new_midis = {n["midi"] for n in planned}
        self._active_notes = [
            n for n in self._active_notes if n.midi not in new_midis
        ]

        newly_struck: list[ActiveNote] = []
        for hand in ("LH", "RH"):
            hand_items = sorted(
                (n for n in planned if n["hand"] == hand),
                key=lambda item: item["midi"],
            )
            if not hand_items:
                continue

            used_fingers = {
                n.finger
                for n in self._active_notes
                if n.hand == hand and not n.sustained_by_pedal
            }
            available = [f for f in (1, 2, 3, 4, 5) if f not in used_fingers]
            # LH ascending pitch maps pinky->thumb (5..1); RH maps thumb->pinky (1..5).
            ordered_fingers = (
                sorted(available, reverse=True) if hand == "LH" else sorted(available)
            )

            for item, finger in zip(hand_items, ordered_fingers):
                active = ActiveNote(
                    midi=item["midi"],
                    note_name=item["note_name"],
                    hand=hand,
                    finger=finger,
                    duration_beats=item["duration_beats"],
                    remaining_beats=item["duration_beats"],
                    velocity=item["velocity"],
                    articulation=item["articulation"],
                    tied=False,
                    sustained_by_pedal=False,
                )
                self._active_notes.append(active)
                newly_struck.append(active)
                self._recent_notes.append(active.note_name)

        self._recent_notes = self._recent_notes[-16:]
        return newly_struck

    def _next_step_beats(self, newly_struck: list[ActiveNote]) -> float:
        held_finger_notes = [n for n in self._active_notes if not n.sustained_by_pedal]
        if held_finger_notes:
            return max(0.125, min(n.remaining_beats for n in held_finger_notes))
        if newly_struck:
            return max(0.125, min(n.duration_beats for n in newly_struck))
        return 1.0

    def _advance_and_release_polyphony(self, elapsed_beats: float) -> None:
        self._current_stage = "Polyphonic Release"
        beats_per_measure = _TIME_SIG_BEATS.get(self._time_signature, 4.0)
        beat_zero = (self._beat - 1.0) + elapsed_beats
        self._measure += int(beat_zero // beats_per_measure)
        self._beat = (beat_zero % beats_per_measure) + 1.0

        next_active: list[ActiveNote] = []
        for note in self._active_notes:
            if note.sustained_by_pedal:
                if self._pedals.sustain:
                    next_active.append(note)
                continue

            note.remaining_beats = max(0.0, note.remaining_beats - elapsed_beats)
            if note.remaining_beats <= 1e-6 and not note.tied:
                if self._pedals.sustain:
                    note.sustained_by_pedal = True
                    next_active.append(note)
                # Otherwise finger lifts and key damps cleanly.
            else:
                next_active.append(note)

        self._active_notes = next_active
        self._status = "playing"
        self._emit_state()

    def _run_completion_and_navigation(self) -> bool:
        done_q = DecisionQuestion(
            key="is_song_done",
            qtype="noul",
            instructions=(
                f"SEED: Is this song done? (Measure {self._measure}/{self._max_measures}, "
                f"beat {self._beat:.1f}; minimum 4 measures recommended unless cadencing)"
            ),
            criteria={
                "true": "The piece has reached a natural cadence or ending",
                "false": "Continue playing more measures",
            },
        )
        done_ans = self._ask("Completion Check", [done_q])
        ans = done_ans.get("is_song_done")
        noul_val = float(ans.noul) if ans is not None and ans.noul is not None else 0.0

        # Allow ending after measure >= 4 on >=0.5, or earlier only on very high >=0.9.
        should_finish = (self._measure >= 4 and noul_val >= 0.5) or (noul_val >= 0.9)
        if should_finish:
            return True

        nav_criteria = {
            "next_beat": "Continue sequentially to next beat/phrase",
            "repeat_motif": "Echo or vary the recent motif",
            "cadence_approach": "Move toward a phrase cadence",
            "contrast_register": "Shift register or dynamic contrast",
        }
        nav_q = DecisionQuestion(
            key="navigation_direction",
            qtype="choice",
            instructions="Sub-Flow E: What form/phrase direction next?",
            criteria=nav_criteria,
        )
        self._ask("Form Navigation", [nav_q])
        return False

    def _run_ending_sequence(self) -> None:
        self._current_stage = "Ending"
        self._release_all_resources()
        self._status = "done"
        self._emit_state()
