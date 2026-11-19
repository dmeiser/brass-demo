"""Human Pianist Decision Tree engine with batched System One calls and producer-consumer playback queue."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import queue
import threading
import time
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
    ScheduledEvent,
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

_BASS_PITCH_CRITERIA: dict[str, str] = {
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

_TREBLE_PITCH_CRITERIA: dict[str, str] = {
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

# Backward-compatible aliases
_LH_PITCH_CRITERIA = _BASS_PITCH_CRITERIA
_RH_PITCH_CRITERIA = _TREBLE_PITCH_CRITERIA

_NAV_CRITERIA: dict[str, str] = {
    "next_beat": "Continue sequentially to next beat/phrase",
    "repeat_motif": "Echo or vary the recent motif",
    "cadence_approach": "Move toward a phrase cadence",
    "contrast_register": "Shift register or dynamic contrast",
}

_DONE_CRITERIA: dict[str, str] = {
    "true": "The piece has reached a natural cadence or ending",
    "false": "Continue playing more measures",
}

_NOTE_COUNT_LABELS: dict[int, str] = {
    1: "Single melody or bass note",
    2: "Dyad / two-note interval",
    3: "Triad / three-note chord",
    4: "Four-note chord voicing",
    5: "Full two-hand five-note chord",
    6: "Six-note two-hand chord",
    7: "Seven-note two-hand chord",
    8: "Eight-note two-hand chord",
    9: "Nine-note two-hand chord",
    10: "Full ten-finger chord",
}


class _StoppedSignal(Exception):
    """Internal cooperative cancellation signal."""


class PianoDecisionEngine:
    """Executes the Human Pianist Decision Tree via producer-consumer queueing."""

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
        self._live_lock = threading.Lock()
        self._queue_cond = threading.Condition()

        self._producer_thread: threading.Thread | None = None
        self._player_thread: threading.Thread | None = None
        self._running = False

        self._max_measures = max(1, int(getattr(self._config, "max_measures", 16)))
        self._default_bpm = max(20, int(getattr(self._config, "default_bpm", 100)))
        raw_prebuffer = getattr(self._config, "prebuffer_events", 3)
        self._prebuffer_events = max(1, int(3 if raw_prebuffer is None else raw_prebuffer))
        raw_maxsize = getattr(self._config, "queue_maxsize", 8)
        self._queue_maxsize = max(
            self._prebuffer_events,
            int(8 if raw_maxsize is None else raw_maxsize),
        )
        self._effective_prebuffer_target = self._prebuffer_events

        self._event_queue: queue.Queue[ScheduledEvent] = queue.Queue(
            maxsize=self._queue_maxsize
        )
        self._producer_done = threading.Event()
        self._producer_error: str | None = None
        self._setup_synced = False

        # Planned state (mutated exclusively by the producer thread)
        self._planned_key_signature = "C major"
        self._planned_time_signature = "4/4"
        self._planned_bpm = self._default_bpm
        self._planned_musical_style = "classical_lyrical"
        self._planned_lh_clef = "Bass"
        self._planned_rh_clef = "Treble"
        self._planned_opening_dynamic = "mp"
        self._planned_pickup_measure = False
        self._planned_measure = 1
        self._planned_beat = 1.0
        self._planned_active_notes: list[ActiveNote] = []
        self._planned_pedals = PedalState()
        self._planned_recent_notes: list[str] = []
        self._planned_navigation = "next_beat"
        self._planned_last_was_rest = False
        self._step_id = 0
        self._event_index = 0

        # Live playback state (protected by _live_lock, emitted by consumer / lifecycle)
        self._live_status = "idle"
        self._live_key_signature = "C major"
        self._live_time_signature = "4/4"
        self._live_bpm = self._default_bpm
        self._live_lh_clef = "Bass"
        self._live_rh_clef = "Treble"
        self._live_opening_dynamic = "mp"
        self._live_pickup_measure = False
        self._live_measure = 1
        self._live_beat = 1.0
        self._live_active_notes: list[ActiveNote] = []
        self._live_pedals = PedalState()
        self._live_lh_free_fingers = 5
        self._live_rh_free_fingers = 5
        self._live_current_stage = "Idle"
        self._live_last_decision: DecisionTraceEntry | None = None
        self._live_error_message: str | None = None

    def _is_alive_locked(self) -> bool:
        prod_alive = self._producer_thread is not None and self._producer_thread.is_alive()
        play_alive = self._player_thread is not None and self._player_thread.is_alive()
        return self._running or prod_alive or play_alive

    def _prepare_run_locked(self, max_steps: int | None) -> None:
        self._stop_event.clear()
        self._producer_done.clear()
        self._producer_error = None
        self._setup_synced = False
        self._running = True
        self._event_queue = queue.Queue(maxsize=self._queue_maxsize)
        if max_steps is not None:
            self._effective_prebuffer_target = max(
                1, min(self._prebuffer_events, max(1, int(max_steps)))
            )
        else:
            self._effective_prebuffer_target = self._prebuffer_events
        self._reset_musical_state()
        with self._live_lock:
            self._live_status = "starting"
            self._live_current_stage = "Starting"

    def start(self) -> None:
        """Start the decision producer and playback consumer background threads."""
        with self._run_lock:
            if self._is_alive_locked():
                return
            self._prepare_run_locked(max_steps=None)
            self._emit_state()
            self._producer_thread = threading.Thread(
                target=self._producer_entry,
                args=(None,),
                name="piano-decision-producer",
                daemon=True,
            )
            self._player_thread = threading.Thread(
                target=self._player_entry,
                name="piano-playback-consumer",
                daemon=True,
            )
            self._producer_thread.start()
            self._player_thread.start()

    def stop(self) -> None:
        """Cooperatively stop producer and consumer threads, drain queue, and halt audio."""
        self._stop_event.set()
        with self._queue_cond:
            self._queue_cond.notify_all()
        if self._audio is not None:
            self._audio.stop_all()

        with self._run_lock:
            producer = self._producer_thread
            player = self._player_thread
            self._drain_queue_locked()

        cur = threading.current_thread()
        if producer is not None and producer.is_alive() and cur is not producer:
            producer.join(timeout=3.0)
        if player is not None and player.is_alive() and cur is not player:
            player.join(timeout=3.0)

        with self._run_lock:
            self._running = False
            self._producer_thread = None
            self._player_thread = None
            self._drain_queue_locked()
            self._release_live_resources()
            with self._live_lock:
                self._live_status = "idle"
                self._live_current_stage = "Idle"
                self._live_error_message = None
            self._emit_state()

    def is_running(self) -> bool:
        """Return True while either producer or playback consumer is active."""
        with self._run_lock:
            return self._is_alive_locked()

    def run_sync(self, max_steps: int | None = None) -> PianoStateSnapshot:
        """Run the threaded producer-consumer pipeline synchronously until completion."""
        with self._run_lock:
            if self._is_alive_locked():
                raise RuntimeError("PianoDecisionEngine is already running")
            self._prepare_run_locked(max_steps=max_steps)
            self._emit_state()
            producer = threading.Thread(
                target=self._producer_entry,
                args=(max_steps,),
                name="piano-decision-producer",
                daemon=True,
            )
            self._producer_thread = producer
            producer.start()

        try:
            return self._consumer_loop()
        finally:
            self._stop_event.set()
            with self._queue_cond:
                self._queue_cond.notify_all()
            if producer.is_alive() and threading.current_thread() is not producer:
                producer.join(timeout=3.0)
            with self._run_lock:
                self._running = False
                self._producer_thread = None
                self._player_thread = None

    def _drain_queue_locked(self) -> None:
        while True:
            try:
                self._event_queue.get_nowait()
            except queue.Empty:
                break

    def _reset_musical_state(self) -> None:
        self._planned_key_signature = "C major"
        self._planned_time_signature = "4/4"
        self._planned_bpm = self._default_bpm
        self._planned_musical_style = "classical_lyrical"
        self._planned_lh_clef = "Bass"
        self._planned_rh_clef = "Treble"
        self._planned_opening_dynamic = "mp"
        self._planned_pickup_measure = False
        self._planned_measure = 1
        self._planned_beat = 1.0
        self._planned_active_notes = []
        self._planned_pedals = PedalState(sustain=False, soft=False)
        self._planned_recent_notes = []
        self._planned_navigation = "next_beat"
        self._planned_last_was_rest = False
        self._step_id = 0
        self._event_index = 0

        with self._live_lock:
            self._live_key_signature = "C major"
            self._live_time_signature = "4/4"
            self._live_bpm = self._default_bpm
            self._live_lh_clef = "Bass"
            self._live_rh_clef = "Treble"
            self._live_opening_dynamic = "mp"
            self._live_pickup_measure = False
            self._live_measure = 1
            self._live_beat = 1.0
            self._live_active_notes = []
            self._live_pedals = PedalState(sustain=False, soft=False)
            self._live_lh_free_fingers = 5
            self._live_rh_free_fingers = 5
            self._live_last_decision = None
            self._live_error_message = None

    def _release_live_resources(self) -> None:
        with self._live_lock:
            self._live_active_notes.clear()
            self._live_pedals = PedalState(sustain=False, soft=False)
            self._live_lh_free_fingers = 5
            self._live_rh_free_fingers = 5
        if self._audio is not None:
            self._audio.stop_all()

    def _planned_free_fingers(self, hand: str) -> int:
        held = sum(
            1
            for n in self._planned_active_notes
            if n.hand == hand and not n.sustained_by_pedal
        )
        return max(0, 5 - held)

    def _snapshot(self) -> PianoStateSnapshot:
        with self._live_lock:
            queued = (
                0
                if self._live_status in ("idle", "done", "error")
                else self._event_queue.qsize()
            )
            return PianoStateSnapshot(
                status=self._live_status,
                key_signature=self._live_key_signature,
                time_signature=self._live_time_signature,
                bpm=self._live_bpm,
                measure=self._live_measure,
                beat=round(self._live_beat, 3),
                active_notes=[replace(n) for n in self._live_active_notes],
                pedals=PedalState(
                    sustain=self._live_pedals.sustain,
                    soft=self._live_pedals.soft,
                ),
                lh_free_fingers=self._live_lh_free_fingers,
                rh_free_fingers=self._live_rh_free_fingers,
                current_stage=self._live_current_stage,
                last_decision=(
                    replace(self._live_last_decision)
                    if self._live_last_decision
                    else None
                ),
                error_message=self._live_error_message,
                lh_clef=self._live_lh_clef,
                rh_clef=self._live_rh_clef,
                opening_dynamic=self._live_opening_dynamic,
                pickup_measure=self._live_pickup_measure,
                queued_events=queued,
                prebuffer_target=self._effective_prebuffer_target,
            )

    def _emit_state(self) -> PianoStateSnapshot:
        snap = self._snapshot()
        if self._on_state is not None:
            self._on_state(snap)
        return snap

    def _emit_decision(self, entry: DecisionTraceEntry) -> None:
        with self._live_lock:
            self._live_last_decision = entry
        if self._on_decision is not None:
            self._on_decision(entry)

    def _check_stopped(self) -> None:
        if self._stop_event.is_set():
            raise _StoppedSignal()

    def _sync_setup_to_live(self) -> None:
        with self._live_lock:
            self._live_key_signature = self._planned_key_signature
            self._live_time_signature = self._planned_time_signature
            self._live_bpm = self._planned_bpm
            self._live_lh_clef = self._planned_lh_clef
            self._live_rh_clef = self._planned_rh_clef
            self._live_opening_dynamic = self._planned_opening_dynamic
            self._live_pickup_measure = self._planned_pickup_measure
            self._live_measure = self._planned_measure
            self._live_beat = self._planned_beat
            self._setup_synced = True
        with self._queue_cond:
            self._queue_cond.notify_all()

    def _state_context(self) -> dict[str, Any]:
        return {
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "musical_style": self._planned_musical_style,
            "lh_clef": self._planned_lh_clef,
            "rh_clef": self._planned_rh_clef,
            "opening_dynamic": self._planned_opening_dynamic,
            "pickup_measure": self._planned_pickup_measure,
            "measure": self._planned_measure,
            "max_measures": self._max_measures,
            "beat": round(self._planned_beat, 2),
            "lh_free_fingers": self._planned_free_fingers("LH"),
            "rh_free_fingers": self._planned_free_fingers("RH"),
            "held_notes": [
                {
                    "note": n.note_name,
                    "hand": n.hand,
                    "finger": n.finger,
                    "remaining_beats": round(n.remaining_beats, 2),
                }
                for n in self._planned_active_notes
                if not n.sustained_by_pedal
            ],
            "pedals": {
                "sustain": self._planned_pedals.sustain,
                "soft": self._planned_pedals.soft,
            },
            "recent_notes": list(self._planned_recent_notes[-6:]),
            "navigation_direction": self._planned_navigation,
        }

    def _ask(
        self,
        stage: str,
        questions: list[DecisionQuestion],
        detail_fn: Callable[[str, DecisionAnswer | None], str] | None = None,
    ) -> dict[str, DecisionAnswer]:
        self._check_stopped()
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
            return (
                f"{label} ({val:.2f})",
                max(0.0, min(1.0, conf)),
                dict(ans.probabilities),
                "",
            )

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

    def _sleep_beats(self, beats: float, bpm: int) -> None:
        beat_sec = 60.0 / max(20, bpm)
        total_sec = max(0.0, float(beats)) * beat_sec
        if total_sec <= 0.0:
            return
        # Sleep in <=20ms slices on _stop_event so Stop aborts nearly instantaneously.
        end_time = time.monotonic() + total_sec
        while True:
            self._check_stopped()
            remaining = end_time - time.monotonic()
            if remaining <= 0.0:
                break
            if self._stop_event.wait(timeout=min(0.02, remaining)):
                raise _StoppedSignal()

    # ------------------------------------------------------------------
    # Producer thread (planning & batching)
    # ------------------------------------------------------------------

    def _producer_entry(self, max_steps: int | None) -> None:
        try:
            self._run_setup_stage()
            self._sync_setup_to_live()

            steps_done = 0
            while self._planned_measure <= self._max_measures:
                self._check_stopped()
                if max_steps is not None and steps_done >= max_steps:
                    break

                event, should_finish = self._plan_one_musical_event(
                    steps_done=steps_done,
                    max_steps=max_steps,
                )
                self._enqueue_event(event)
                steps_done += 1

                if should_finish:
                    break
                if max_steps is not None and steps_done >= max_steps:
                    break

            self._enqueue_event(
                ScheduledEvent(
                    event_index=self._event_index,
                    key_signature=self._planned_key_signature,
                    time_signature=self._planned_time_signature,
                    bpm=self._planned_bpm,
                    lh_clef=self._planned_lh_clef,
                    rh_clef=self._planned_rh_clef,
                    opening_dynamic=self._planned_opening_dynamic,
                    pickup_measure=self._planned_pickup_measure,
                    measure=self._planned_measure,
                    beat=self._planned_beat,
                    next_measure=self._planned_measure,
                    next_beat=self._planned_beat,
                    is_ending=True,
                )
            )
        except _StoppedSignal:
            return
        except Exception as exc:  # noqa: BLE001 - forwarded to consumer
            with self._live_lock:
                self._producer_error = str(exc)
        finally:
            self._producer_done.set()
            with self._queue_cond:
                self._queue_cond.notify_all()

    def _enqueue_event(self, event: ScheduledEvent) -> None:
        while True:
            self._check_stopped()
            try:
                self._event_queue.put(event, timeout=0.05)
                with self._queue_cond:
                    self._queue_cond.notify_all()
                return
            except queue.Full:
                continue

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
            DecisionQuestion(
                key="rh_clef",
                qtype="choice",
                instructions="Sub-Flow A: Choose the Right Hand clef and register.",
                criteria={
                    "Treble": "Treble clef (G clef, C4–C6)",
                    "Bass": "Bass clef (F clef, C2–C4)",
                },
            ),
            DecisionQuestion(
                key="lh_clef",
                qtype="choice",
                instructions="Sub-Flow A: Choose the Left Hand clef and register.",
                criteria={
                    "Bass": "Bass clef (F clef, C2–C4)",
                    "Treble": "Treble clef (G clef, C4–C6)",
                },
            ),
            DecisionQuestion(
                key="pickup_measure",
                qtype="choice",
                instructions="Sub-Flow A: Start squarely on beat 1 or with a pickup anacrusis?",
                criteria={
                    "beat_1": "Start squarely on Measure 1, Beat 1",
                    "pickup_anacrusis": "Start on a pickup measure (anacrusis) leading into Measure 1",
                },
            ),
            DecisionQuestion(
                key="opening_dynamic",
                qtype="choice",
                instructions="Sub-Flow A: Choose the opening dynamic marking.",
                criteria={
                    "p": "Piano (soft)",
                    "mp": "Mezzo-piano (moderately soft)",
                    "mf": "Mezzo-forte (moderately loud)",
                    "f": "Forte (loud)",
                },
            ),
        ]
        answers = self._ask("Setup", questions)
        self._planned_key_signature = self._pick_choice(
            answers, "key_signature", questions[0].criteria, "C major"
        )
        self._planned_time_signature = self._pick_choice(
            answers, "time_signature", questions[1].criteria, "4/4"
        )
        tempo_choice = self._pick_choice(
            answers, "tempo_bpm", questions[2].criteria, None
        )
        try:
            self._planned_bpm = max(20, int(tempo_choice))
        except ValueError:
            self._planned_bpm = self._default_bpm
        self._planned_musical_style = self._pick_choice(
            answers, "musical_style", questions[3].criteria, "classical_lyrical"
        )
        self._planned_rh_clef = self._pick_choice(
            answers, "rh_clef", questions[4].criteria, "Treble"
        )
        self._planned_lh_clef = self._pick_choice(
            answers, "lh_clef", questions[5].criteria, "Bass"
        )
        pickup_choice = self._pick_choice(
            answers, "pickup_measure", questions[6].criteria, "beat_1"
        )
        self._planned_pickup_measure = pickup_choice == "pickup_anacrusis"
        self._planned_opening_dynamic = self._pick_choice(
            answers, "opening_dynamic", questions[7].criteria, "mp"
        )

        if self._planned_pickup_measure:
            beats_per_measure = _TIME_SIG_BEATS.get(self._planned_time_signature, 4.0)
            self._planned_measure = 0
            self._planned_beat = float(beats_per_measure)
        else:
            self._planned_measure = 1
            self._planned_beat = 1.0

    def _pitch_criteria_for_hand(self, hand: str) -> dict[str, str]:
        clef = self._planned_lh_clef if hand == "LH" else self._planned_rh_clef
        return _TREBLE_PITCH_CRITERIA if clef == "Treble" else _BASS_PITCH_CRITERIA

    @staticmethod
    def _valid_hand_balance_criteria(lh_free: int, rh_free: int) -> dict[str, str]:
        criteria: dict[str, str] = {}
        if lh_free >= 1 and rh_free >= 1:
            criteria["balanced_both_hands"] = "Balanced voicing across both hands"
        if rh_free >= 1:
            criteria["right_hand_lead"] = "Right Hand melody lead with Left Hand support"
        if lh_free >= 1:
            criteria["left_hand_accompaniment"] = (
                "Left Hand chordal/bass emphasis with Right Hand touch"
            )
        if rh_free >= 1:
            criteria["melody_only_rh"] = "Right Hand only (solo melody / chord)"
        if lh_free >= 1:
            criteria["bass_only_lh"] = "Left Hand only (bass / solo accompaniment)"
        if not criteria:
            criteria["balanced_both_hands"] = "Balanced voicing across both hands"
        return criteria

    @staticmethod
    def _resolve_hand_balance(
        note_count: int,
        balance_choice: str,
        lh_free: int,
        rh_free: int,
    ) -> tuple[int, int]:
        if note_count <= 0:
            return 0, 0
        if balance_choice == "melody_only_rh":
            desired_lh = 0
        elif balance_choice == "bass_only_lh":
            desired_lh = note_count
        elif balance_choice == "right_hand_lead":
            desired_lh = note_count // 3
        elif balance_choice == "left_hand_accompaniment":
            desired_lh = 1 if note_count == 1 else max(1, (2 * note_count) // 3)
        else:  # balanced_both_hands
            desired_lh = note_count // 2

        min_lh = max(0, note_count - rh_free)
        max_lh = min(lh_free, note_count)
        lh_count = max(min_lh, min(max_lh, desired_lh))
        rh_count = note_count - lh_count
        return lh_count, rh_count

    def _plan_one_musical_event(
        self,
        steps_done: int,
        max_steps: int | None,
    ) -> tuple[ScheduledEvent, bool]:
        lh_free = self._planned_free_fingers("LH")
        rh_free = self._planned_free_fingers("RH")
        total_free = min(10, lh_free + rh_free)

        count_criteria: dict[str, str] = {
            str(k): _NOTE_COUNT_LABELS.get(k, f"Play {k} notes")
            for k in range(1, total_free + 1)
        }
        allow_rest = total_free == 0 or (
            self._event_index > 0 and not self._planned_last_was_rest
        )
        if allow_rest:
            count_criteria["0"] = "Brief musical rest between phrases (use sparingly)"

        balance_criteria = self._valid_hand_balance_criteria(lh_free, rh_free)
        sustain_criteria = {
            "up": "Sustain pedal up (dry, clean finger release)",
            "down": "Sustain pedal down (full damper resonance)",
            "re_pedal": "Re-pedal (briefly lift to clear harmony, then press)",
        }
        soft_criteria = {
            "up": "Soft pedal up (normal tone)",
            "down": "Soft pedal down (una corda muted tone)",
        }

        call1_questions = [
            DecisionQuestion(
                key="note_count",
                qtype="choice",
                instructions=(
                    f"SEED (Event & Pedals): How many new piano notes should strike on "
                    f"M{self._planned_measure} B{self._planned_beat:.1f}? "
                    f"(Free fingers: LH={lh_free}, RH={rh_free}, total={total_free})"
                ),
                criteria=count_criteria,
            ),
            DecisionQuestion(
                key="hand_balance",
                qtype="choice",
                instructions=(
                    "Sub-Flow B (Hand Balance): How should the notes be distributed "
                    f"between LH ({self._planned_lh_clef}) and RH ({self._planned_rh_clef})?"
                ),
                criteria=balance_criteria,
            ),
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

        c1_ans = self._ask("Event & Pedals", call1_questions)
        default_count = "2" if "2" in count_criteria else ("1" if "1" in count_criteria else "0")
        note_count = int(self._pick_choice(c1_ans, "note_count", count_criteria, default_count))
        balance_choice = self._pick_choice(c1_ans, "hand_balance", balance_criteria)
        sustain_choice = self._pick_choice(c1_ans, "sustain_pedal", sustain_criteria, "up")
        soft_choice = self._pick_choice(c1_ans, "soft_pedal", soft_criteria, "up")

        self._apply_planned_pedals(sustain_choice, soft_choice)

        strike_measure = self._planned_measure
        strike_beat = self._planned_beat

        if note_count == 0:
            is_rest = True
            (
                step_beats,
                active_on_strike,
                pedals_on_strike,
                lh_free_on_strike,
                rh_free_on_strike,
                should_finish,
            ) = self._plan_rest_event(steps_done=steps_done, max_steps=max_steps)
            newly_struck: list[ActiveNote] = []
        else:
            is_rest = False
            lh_count, rh_count = self._resolve_hand_balance(
                note_count, balance_choice, lh_free, rh_free
            )
            planned_notes, c2_ans = self._ask_per_note_and_next(lh_count, rh_count)
            planned_notes = self._handle_hand_span_gate(planned_notes)
            newly_struck = self._strike_planned_notes(planned_notes)
            step_beats = self._planned_next_step_beats(newly_struck)

            active_on_strike = [replace(n) for n in self._planned_active_notes]
            pedals_on_strike = PedalState(
                sustain=self._planned_pedals.sustain,
                soft=self._planned_pedals.soft,
            )
            lh_free_on_strike = self._planned_free_fingers("LH")
            rh_free_on_strike = self._planned_free_fingers("RH")

            self._advance_planned_polyphony(step_beats)

            done_ans = c2_ans.get("is_song_done")
            noul_val = (
                float(done_ans.noul)
                if done_ans is not None and done_ans.noul is not None
                else 0.0
            )
            should_finish = (
                self._planned_measure >= 4 and noul_val >= 0.5
            ) or (noul_val >= 0.9)
            self._planned_navigation = self._pick_choice(
                c2_ans, "navigation_direction", _NAV_CRITERIA, "next_beat"
            )

        self._planned_last_was_rest = is_rest
        self._event_index += 1
        event = ScheduledEvent(
            event_index=self._event_index,
            key_signature=self._planned_key_signature,
            time_signature=self._planned_time_signature,
            bpm=self._planned_bpm,
            lh_clef=self._planned_lh_clef,
            rh_clef=self._planned_rh_clef,
            opening_dynamic=self._planned_opening_dynamic,
            pickup_measure=self._planned_pickup_measure,
            measure=strike_measure,
            beat=round(strike_beat, 3),
            next_measure=self._planned_measure,
            next_beat=round(self._planned_beat, 3),
            is_rest=is_rest,
            step_beats=step_beats,
            newly_struck=[replace(n) for n in newly_struck],
            active_notes_on_strike=active_on_strike,
            active_notes_after_release=[replace(n) for n in self._planned_active_notes],
            pedals=pedals_on_strike,
            lh_free_on_strike=lh_free_on_strike,
            rh_free_on_strike=rh_free_on_strike,
            lh_free_after_release=self._planned_free_fingers("LH"),
            rh_free_after_release=self._planned_free_fingers("RH"),
            is_ending=False,
        )
        return event, should_finish

    def _plan_rest_event(
        self,
        steps_done: int,
        max_steps: int | None,
    ) -> tuple[float, list[ActiveNote], PedalState, int, int, bool]:
        rest_dur_criteria = {
            "eighth": "Eighth rest (0.5 beats)",
            "quarter": "Quarter rest (1.0 beat)",
            "half": "Half rest (2.0 beats)",
            "whole": "Whole rest (4.0 beats)",
        }
        rest_behavior_criteria = {
            "hold_ringing": "Keep currently held fingers / sustain pedal ringing",
            "damp_all": "Lift sustain pedal to damp sustained strings",
        }
        questions = [
            DecisionQuestion(
                key="rest_duration",
                qtype="choice",
                instructions="Sub-Flow B (Rest): Choose rest duration.",
                criteria=rest_dur_criteria,
            ),
            DecisionQuestion(
                key="rest_behavior",
                qtype="choice",
                instructions="Sub-Flow B (Rest): Hold ringing notes or damp pedal?",
                criteria=rest_behavior_criteria,
            ),
        ]
        include_next = (
            max_steps is None or (steps_done + 1) < max_steps
        ) and self._planned_measure <= self._max_measures
        if include_next:
            questions.extend(
                [
                    DecisionQuestion(
                        key="is_song_done",
                        qtype="noul",
                        instructions=(
                            f"SEED: Is this song done? (Measure {self._planned_measure}/{self._max_measures}, "
                            f"beat {self._planned_beat:.1f}; minimum 4 measures recommended unless cadencing)"
                        ),
                        criteria=_DONE_CRITERIA,
                    ),
                    DecisionQuestion(
                        key="navigation_direction",
                        qtype="choice",
                        instructions="Sub-Flow E: What form/phrase direction next?",
                        criteria=_NAV_CRITERIA,
                    ),
                ]
            )

        answers = self._ask("Rest & Next" if include_next else "Rest", questions)
        rest_dur_name = self._pick_choice(answers, "rest_duration", rest_dur_criteria, "quarter")
        rest_behavior = self._pick_choice(
            answers, "rest_behavior", rest_behavior_criteria, "hold_ringing"
        )

        if rest_behavior == "damp_all":
            self._planned_pedals.sustain = False
            self._clear_planned_pedal_sustained_notes()

        rest_beats = _DURATION_BEATS[rest_dur_name]
        held_finger_notes = [
            n for n in self._planned_active_notes if not n.sustained_by_pedal
        ]
        if held_finger_notes:
            earliest_held = min(n.remaining_beats for n in held_finger_notes)
            step_beats = max(0.25, min(rest_beats, earliest_held))
        else:
            step_beats = rest_beats

        active_on_strike = [replace(n) for n in self._planned_active_notes]
        pedals_on_strike = PedalState(
            sustain=self._planned_pedals.sustain,
            soft=self._planned_pedals.soft,
        )
        lh_free_on_strike = self._planned_free_fingers("LH")
        rh_free_on_strike = self._planned_free_fingers("RH")

        self._advance_planned_polyphony(step_beats)

        should_finish = False
        if include_next:
            ans = answers.get("is_song_done")
            noul_val = float(ans.noul) if ans is not None and ans.noul is not None else 0.0
            self._planned_navigation = self._pick_choice(
                answers, "navigation_direction", _NAV_CRITERIA, "next_beat"
            )
            should_finish = (
                self._planned_measure >= 4 and noul_val >= 0.5
            ) or (noul_val >= 0.9)

        return (
            step_beats,
            active_on_strike,
            pedals_on_strike,
            lh_free_on_strike,
            rh_free_on_strike,
            should_finish,
        )

    def _ask_per_note_and_next(
        self, lh_count: int, rh_count: int
    ) -> tuple[list[dict[str, Any]], dict[str, DecisionAnswer]]:
        hands_plan = [("LH", pos, lh_count) for pos in range(lh_count)] + [
            ("RH", pos, rh_count) for pos in range(rh_count)
        ]
        recent_str = (
            ", ".join(self._planned_recent_notes[-4:])
            if self._planned_recent_notes
            else "start of piece"
        )

        questions: list[DecisionQuestion] = []
        for idx, (hand, hand_pos, hand_total) in enumerate(hands_plan, start=1):
            clef = self._planned_lh_clef if hand == "LH" else self._planned_rh_clef
            pitch_criteria = self._pitch_criteria_for_hand(hand)
            voice_role = self._voice_role_hint(hand, hand_pos, hand_total, clef)
            questions.extend(
                [
                    DecisionQuestion(
                        key=f"note_{idx}_pitch",
                        qtype="choice",
                        instructions=(
                            f"SEED: Which note is note {idx} ({hand}, {clef} clef, role: {voice_role}) "
                            f"in {self._planned_key_signature} (M{self._planned_measure} "
                            f"B{self._planned_beat:.1f}; recent: {recent_str})? "
                            "Progress harmonically/melodically and choose a distinct pitch."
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
                        instructions=(
                            f"Sub-Flow C: Dynamic level for note {idx} "
                            f"(opening dynamic: {self._planned_opening_dynamic})?"
                        ),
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

        questions.extend(
            [
                DecisionQuestion(
                    key="is_song_done",
                    qtype="noul",
                    instructions=(
                        f"SEED: Is this song done after this event? "
                        f"(Measure {self._planned_measure}/{self._max_measures}, "
                        f"beat {self._planned_beat:.1f}; minimum 4 measures recommended unless cadencing)"
                    ),
                    criteria=_DONE_CRITERIA,
                ),
                DecisionQuestion(
                    key="navigation_direction",
                    qtype="choice",
                    instructions="Sub-Flow E: What form/phrase direction next?",
                    criteria=_NAV_CRITERIA,
                ),
            ]
        )

        answers = self._ask("Per-Note Config & Next", questions)

        planned: list[dict[str, Any]] = []
        used_midis: set[int] = set()
        for idx, (hand, _hand_pos, _hand_total) in enumerate(hands_plan, start=1):
            pitch_criteria = self._pitch_criteria_for_hand(hand)
            pitch_name = self._pick_choice(answers, f"note_{idx}_pitch", pitch_criteria)
            midi = note_name_to_midi(pitch_name)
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
                answers,
                f"note_{idx}_dynamic",
                _DYNAMIC_VELOCITY,
                self._planned_opening_dynamic,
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
        return planned, answers

    @staticmethod
    def _voice_role_hint(
        hand: str, pos: int, total: int, clef: str | None = None
    ) -> str:
        effective_clef = clef or ("Bass" if hand == "LH" else "Treble")
        if hand == "LH":
            if effective_clef == "Treble":
                if total <= 1:
                    return "treble-clef left-hand accompaniment (C4-C6)"
                if pos == 0:
                    return "lower treble accompaniment (C4-G4)"
                return "upper treble accompaniment (A4-C6)"
            if total <= 1:
                return "bass root / foundation"
            if pos == 0:
                return "lowest bass root (C2-B2)"
            if pos == total - 1:
                return "upper bass fifth or tenor voice (C3-C4)"
            return "middle bass harmonic fifth/third (G2-G3)"

        if effective_clef == "Bass":
            if total <= 1:
                return "bass-clef right-hand baritone melody (C2-C4)"
            if pos == 0:
                return "lower bass-clef harmony (C2-G2)"
            return "upper bass-clef melody (A2-C4)"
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
            for n in self._planned_active_notes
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
            other_free_after = self._planned_free_fingers(other) - other_planned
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

    def _apply_planned_pedals(self, sustain_choice: str, soft_choice: str) -> None:
        if sustain_choice == "up":
            self._planned_pedals.sustain = False
            self._clear_planned_pedal_sustained_notes()
        elif sustain_choice == "re_pedal":
            self._clear_planned_pedal_sustained_notes()
            self._planned_pedals.sustain = True
        else:
            self._planned_pedals.sustain = True

        self._planned_pedals.soft = soft_choice == "down"

    def _clear_planned_pedal_sustained_notes(self) -> None:
        self._planned_active_notes = [
            n for n in self._planned_active_notes if not n.sustained_by_pedal
        ]

    def _strike_planned_notes(self, planned: list[dict[str, Any]]) -> list[ActiveNote]:
        new_midis = {n["midi"] for n in planned}
        self._planned_active_notes = [
            n for n in self._planned_active_notes if n.midi not in new_midis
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
                for n in self._planned_active_notes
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
                self._planned_active_notes.append(active)
                newly_struck.append(active)
                self._planned_recent_notes.append(active.note_name)

        self._planned_recent_notes = self._planned_recent_notes[-16:]
        return newly_struck

    def _planned_next_step_beats(self, newly_struck: list[ActiveNote]) -> float:
        held_finger_notes = [
            n for n in self._planned_active_notes if not n.sustained_by_pedal
        ]
        if held_finger_notes:
            return max(0.125, min(n.remaining_beats for n in held_finger_notes))
        if newly_struck:
            return max(0.125, min(n.duration_beats for n in newly_struck))
        return 1.0

    def _advance_planned_polyphony(self, elapsed_beats: float) -> None:
        beats_per_measure = _TIME_SIG_BEATS.get(self._planned_time_signature, 4.0)
        beat_zero = (self._planned_beat - 1.0) + elapsed_beats
        self._planned_measure += int(beat_zero // beats_per_measure)
        self._planned_beat = (beat_zero % beats_per_measure) + 1.0

        next_active: list[ActiveNote] = []
        for note in self._planned_active_notes:
            if note.sustained_by_pedal:
                if self._planned_pedals.sustain:
                    next_active.append(note)
                continue

            note.remaining_beats = max(0.0, note.remaining_beats - elapsed_beats)
            if note.remaining_beats <= 1e-6 and not note.tied:
                if self._planned_pedals.sustain:
                    note.sustained_by_pedal = True
                    next_active.append(note)
            else:
                next_active.append(note)

        self._planned_active_notes = next_active

    # ------------------------------------------------------------------
    # Consumer thread (buffering & real-time playback)
    # ------------------------------------------------------------------

    def _player_entry(self) -> None:
        try:
            self._consumer_loop()
        finally:
            with self._run_lock:
                self._running = False
                self._player_thread = None

    def _wait_for_prebuffer(self) -> None:
        target = self._effective_prebuffer_target
        last_key: tuple[int, bool] | None = None
        while not self._stop_event.is_set():
            qsize = self._event_queue.qsize()
            if qsize >= target or self._producer_done.is_set():
                break

            with self._live_lock:
                synced = self._setup_synced
                cur_key = (qsize, synced)
                if cur_key != last_key:
                    self._live_status = "buffering"
                    self._live_current_stage = f"Buffering ({qsize}/{target})"
                    emit_now = True
                else:
                    emit_now = False

            if emit_now:
                self._emit_state()
                last_key = cur_key

            with self._queue_cond:
                if (
                    self._event_queue.qsize() < target
                    and not self._producer_done.is_set()
                    and not self._stop_event.is_set()
                ):
                    self._queue_cond.wait(timeout=0.05)

    def _consumer_loop(self) -> PianoStateSnapshot:
        try:
            self._wait_for_prebuffer()

            while not self._stop_event.is_set():
                if self._producer_done.is_set():
                    try:
                        event = self._event_queue.get_nowait()
                    except queue.Empty:
                        if self._producer_error is not None:
                            return self._emit_error_state(self._producer_error)
                        return self._emit_done_state()
                else:
                    try:
                        event = self._event_queue.get(timeout=0.05)
                    except queue.Empty:
                        if self._producer_done.is_set():
                            continue
                        qsize = self._event_queue.qsize()
                        with self._live_lock:
                            should_emit = self._live_status != "buffering"
                            if should_emit:
                                self._live_status = "buffering"
                                self._live_current_stage = (
                                    f"Buffering ({qsize}/{self._effective_prebuffer_target})"
                                )
                        if should_emit:
                            self._emit_state()
                        continue

                if event.is_ending:
                    return self._emit_done_state()

                with self._live_lock:
                    self._live_status = "playing"
                    self._live_current_stage = "Playing"
                    self._live_key_signature = event.key_signature
                    self._live_time_signature = event.time_signature
                    self._live_bpm = event.bpm
                    self._live_lh_clef = event.lh_clef
                    self._live_rh_clef = event.rh_clef
                    self._live_opening_dynamic = event.opening_dynamic
                    self._live_pickup_measure = event.pickup_measure
                    self._live_measure = event.measure
                    self._live_beat = event.beat
                    self._live_active_notes = [
                        replace(n) for n in event.active_notes_on_strike
                    ]
                    self._live_pedals = PedalState(
                        sustain=event.pedals.sustain,
                        soft=event.pedals.soft,
                    )
                    self._live_lh_free_fingers = event.lh_free_on_strike
                    self._live_rh_free_fingers = event.rh_free_on_strike

                if self._audio is not None and event.newly_struck:
                    self._audio.play_notes(event.newly_struck, event.bpm, event.pedals)

                self._emit_state()

                self._sleep_beats(event.step_beats, bpm=event.bpm)

                with self._live_lock:
                    self._live_status = "playing"
                    self._live_current_stage = "Polyphonic Release"
                    self._live_measure = event.next_measure
                    self._live_beat = event.next_beat
                    self._live_active_notes = [
                        replace(n) for n in event.active_notes_after_release
                    ]
                    self._live_lh_free_fingers = event.lh_free_after_release
                    self._live_rh_free_fingers = event.rh_free_after_release

                self._emit_state()

            raise _StoppedSignal()
        except _StoppedSignal:
            self._release_live_resources()
            with self._live_lock:
                self._live_status = "idle"
                self._live_current_stage = "Idle"
                self._live_error_message = None
            return self._emit_state()
        except Exception as exc:  # noqa: BLE001
            return self._emit_error_state(str(exc))

    def _emit_done_state(self) -> PianoStateSnapshot:
        self._release_live_resources()
        with self._live_lock:
            self._live_status = "done"
            self._live_current_stage = "Ending"
        return self._emit_state()

    def _emit_error_state(self, message: str) -> PianoStateSnapshot:
        self._release_live_resources()
        with self._live_lock:
            self._live_status = "error"
            self._live_current_stage = "Error"
            self._live_error_message = message
        return self._emit_state()
