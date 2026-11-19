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
    format_beat_subdivision,
    midi_to_note_name,
    note_name_to_midi,
)

_SIXTEENTH_STEP_BEATS = 0.25
_SUBDIVISION_NAMES = ("", "e", "&", "a")

_RHYTHM_PATTERN_SLOTS: dict[str, tuple[int, ...]] = {
    "two_eighths": (0, 2),
    "dotted_eighth_sixteenth": (0, 3),
    "eighth_two_sixteenths": (0, 2, 3),
    "two_sixteenths_eighth": (0, 1, 2),
    "four_sixteenths": (0, 1, 2, 3),
    "quarter_on_1": (0,),
    "syncopated_offbeat": (1, 3),
    "hold_or_rest": (),
}

_RHYTHM_PATTERN_LABELS: dict[str, str] = {
    "two_eighths": "Two 8th notes on downbeat & upbeat (1 and &)",
    "dotted_eighth_sixteenth": "Dotted-8th + 16th pickup (1 and a)",
    "eighth_two_sixteenths": "8th + two 16th notes (1, &, a)",
    "two_sixteenths_eighth": "Two 16ths + 8th note (1, e, &)",
    "four_sixteenths": "Four 16th-note run / arpeggio (1, e, &, a)",
    "quarter_on_1": "Quarter chord / sustained note on downbeat (1)",
    "syncopated_offbeat": "Syncopated off-beat strikes (e and a)",
    "hold_or_rest": "Hold existing notes or rest this beat",
}

_DURATION_BEATS: dict[str, float] = {
    "sixteenth": 0.25,
    "eighth": 0.5,
    "dotted_eighth": 0.75,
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

_ROLL_STAGGER_SEC = 0.035

_HAND_FINGER_ORDER: dict[str, tuple[int, ...]] = {
    "LH": (5, 4, 3, 2, 1),
    "RH": (1, 2, 3, 4, 5),
}

_LH_FINGER_PRESETS: list[tuple[str, tuple[int, ...], str]] = [
    ("f5_f3_f1", (5, 3, 1), "Pinky + middle + thumb (5-3-1 triad)"),
    ("f5_f1", (5, 1), "Pinky + thumb (5-1 fifth/octave shell)"),
    ("f5_f3_f2_f1", (5, 3, 2, 1), "Four-finger chord (5-3-2-1 voicing)"),
    ("f5_f2_f1", (5, 2, 1), "Pinky + index + thumb (5-2-1 open voicing)"),
    ("f4_f2", (4, 2), "Ring + index (4-2 third/interval)"),
    ("f3_f1", (3, 1), "Middle + thumb (3-1 inner interval)"),
    ("f5", (5,), "Pinky (5) bass root"),
    ("f4", (4,), "Ring (4) lower-middle bass/tenor note"),
    ("f3", (3,), "Middle (3) tenor/bass note"),
    ("f2", (2,), "Index (2) upper-inner tenor note"),
    ("f1", (1,), "Thumb (1) upper bass/tenor note"),
]

_RH_FINGER_PRESETS: list[tuple[str, tuple[int, ...], str]] = [
    ("f1_f3_f5", (1, 3, 5), "Thumb + middle + pinky (1-3-5 triad)"),
    ("f1_f5", (1, 5), "Thumb + pinky (1-5 fifth/octave)"),
    ("f1_f2_f3_f5", (1, 2, 3, 5), "Four-finger chord (1-2-3-5 voicing)"),
    ("f1_f2_f4", (1, 2, 4), "Thumb + index + ring (1-2-4 triad)"),
    ("f2_f4", (2, 4), "Index + ring (2-4 third/interval)"),
    ("f1_f3", (1, 3), "Thumb + middle (1-3 inner interval)"),
    ("f1", (1,), "Thumb (1) lower treble/inner note"),
    ("f2", (2,), "Index (2) melodic/inner note"),
    ("f3", (3,), "Middle (3) melodic note"),
    ("f4", (4,), "Ring (4) upper melodic note"),
    ("f5", (5,), "Pinky (5) top soprano note"),
]

_DURATION_CRITERIA: dict[str, str] = {
    "sixteenth": "0.25 beats (one 16th note)",
    "eighth": "0.5 beats (two 16th notes)",
    "dotted_eighth": "0.75 beats (three 16th notes)",
    "quarter": "1.0 beat (four 16th notes)",
    "half": "2.0 beats (eight 16th notes)",
    "whole": "4.0 beats (sixteen 16th notes)",
}

_ARTICULATION_CRITERIA: dict[str, str] = {
    "legato": "Smooth connected release",
    "non_legato": "Natural detached touch",
    "staccato": "Short crisp release",
    "tenuto": "Full sustained weight",
    "accent": "Emphasized strike",
}

_DYNAMIC_CRITERIA: dict[str, str] = {
    "pp": "Pianissimo (very soft)",
    "p": "Piano (soft)",
    "mp": "Mezzo-piano (moderately soft)",
    "mf": "Mezzo-forte (moderately loud)",
    "f": "Forte (loud)",
    "ff": "Fortissimo (very loud)",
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
        raw_prebuffer = getattr(self._config, "prebuffer_events", 8)
        self._prebuffer_events = max(1, int(8 if raw_prebuffer is None else raw_prebuffer))
        raw_maxsize = getattr(self._config, "queue_maxsize", 32)
        self._queue_maxsize = max(
            self._prebuffer_events,
            int(32 if raw_maxsize is None else raw_maxsize),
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
        self._planned_last_lh_action = "idle"
        self._planned_last_rh_action = "idle"
        self._planned_last_lh_rhythm = "idle"
        self._planned_last_rh_rhythm = "idle"
        self._planned_last_single_finger: dict[str, int | None] = {"LH": None, "RH": None}
        self._planned_consecutive_f1: dict[str, int] = {"LH": 0, "RH": 0}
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
        self._live_subdivision_index = 0
        self._live_subdivision_label = "1"
        self._live_active_notes: list[ActiveNote] = []
        self._live_pedals = PedalState()
        self._live_lh_free_fingers = 5
        self._live_rh_free_fingers = 5
        self._live_lh_technique = "idle"
        self._live_rh_technique = "idle"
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
                self._live_lh_technique = "idle"
                self._live_rh_technique = "idle"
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
        self._planned_last_lh_action = "idle"
        self._planned_last_rh_action = "idle"
        self._planned_last_lh_rhythm = "idle"
        self._planned_last_rh_rhythm = "idle"
        self._planned_last_single_finger = {"LH": None, "RH": None}
        self._planned_consecutive_f1 = {"LH": 0, "RH": 0}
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
            self._live_subdivision_index = 0
            self._live_subdivision_label = "1"
            self._live_active_notes = []
            self._live_pedals = PedalState(sustain=False, soft=False)
            self._live_lh_free_fingers = 5
            self._live_rh_free_fingers = 5
            self._live_lh_technique = "idle"
            self._live_rh_technique = "idle"
            self._live_last_decision = None
            self._live_error_message = None

    def _release_live_resources(self) -> None:
        with self._live_lock:
            self._live_active_notes.clear()
            self._live_pedals = PedalState(sustain=False, soft=False)
            self._live_lh_free_fingers = 5
            self._live_rh_free_fingers = 5
            self._live_lh_technique = "idle"
            self._live_rh_technique = "idle"
        if self._audio is not None:
            self._audio.stop_all()

    def _planned_free_finger_list(self, hand: str) -> list[int]:
        held_fingers = {
            n.finger
            for n in self._planned_active_notes
            if n.hand == hand and not n.sustained_by_pedal
        }
        return [f for f in _HAND_FINGER_ORDER[hand] if f not in held_fingers]

    def _planned_free_fingers(self, hand: str) -> int:
        return len(self._planned_free_finger_list(hand))

    def _planned_hand_fingers_state(self, hand: str) -> dict[str, str]:
        held_by_finger = {
            n.finger: n
            for n in self._planned_active_notes
            if n.hand == hand and not n.sustained_by_pedal
        }
        state: dict[str, str] = {}
        for finger in _HAND_FINGER_ORDER[hand]:
            note = held_by_finger.get(finger)
            if note is not None:
                state[f"f{finger}"] = f"holding {note.note_name} ({round(note.remaining_beats, 2)}b)"
            else:
                state[f"f{finger}"] = "free"
        return state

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
                subdivision_index=self._live_subdivision_index,
                subdivision_label=self._live_subdivision_label,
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
                lh_technique=self._live_lh_technique,
                rh_technique=self._live_rh_technique,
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
            sub_idx, sub_label = format_beat_subdivision(self._planned_beat)
            self._live_subdivision_index = sub_idx
            self._live_subdivision_label = sub_label
            self._setup_synced = True
        with self._queue_cond:
            self._queue_cond.notify_all()

    def _planned_state_context(self) -> dict[str, Any]:
        sub_idx, sub_label = format_beat_subdivision(self._planned_beat)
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
            "subdivision_index": sub_idx,
            "subdivision_label": sub_label,
            "lh_free_fingers": self._planned_free_fingers("LH"),
            "rh_free_fingers": self._planned_free_fingers("RH"),
            "lh_fingers_state": self._planned_hand_fingers_state("LH"),
            "rh_fingers_state": self._planned_hand_fingers_state("RH"),
            "last_lh_action": self._planned_last_lh_action,
            "last_rh_action": self._planned_last_rh_action,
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

    def _state_context(self) -> dict[str, Any]:
        return self._planned_state_context()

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

    def _sleep_until(self, end_time: float) -> None:
        # Sleep in <=20ms slices on _stop_event so Stop aborts nearly instantaneously.
        while True:
            self._check_stopped()
            remaining = end_time - time.monotonic()
            if remaining <= 0.0:
                break
            if self._stop_event.wait(timeout=min(0.02, remaining)):
                raise _StoppedSignal()

    def _sleep_beats(self, beats: float, bpm: int) -> None:
        beat_sec = 60.0 / max(20, bpm)
        total_sec = max(0.0, float(beats)) * beat_sec
        if total_sec <= 0.0:
            return
        self._sleep_until(time.monotonic() + total_sec)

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

                events_emitted, should_finish = self._plan_beat_16th_slots(
                    steps_done=steps_done,
                    max_steps=max_steps,
                )
                steps_done += events_emitted

                if should_finish:
                    break
                if max_steps is not None and steps_done >= max_steps:
                    break

            end_sub_idx, end_sub_label = format_beat_subdivision(self._planned_beat)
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
                    subdivision_index=end_sub_idx,
                    subdivision_label=end_sub_label,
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
    def _valid_multi_finger_style_criteria() -> dict[str, str]:
        return {
            "chord_block": "Simultaneous block chord (all chosen fingers strike together)",
            "chord_roll": "Staggered arpeggiated roll (bottom-to-top sweep)",
            "independent_fingers": (
                "Independent polyphony (anchor finger holds while others move)"
            ),
        }

    @staticmethod
    def _parse_finger_combo(combo: str) -> tuple[int, ...]:
        if not combo or combo in ("none", "hold_or_rest"):
            return ()
        fingers: list[int] = []
        for token in combo.split("_"):
            if token.startswith("f") and token[1:].isdigit():
                val = int(token[1:])
                if 1 <= val <= 5 and val not in fingers:
                    fingers.append(val)
        return tuple(fingers)

    def _valid_finger_combo_criteria(
        self,
        hand: str,
        free_fingers: list[int],
    ) -> dict[str, str]:
        if not free_fingers:
            return {
                "all_held": f"All 5 {hand} fingers currently holding"
            }

        free_set = set(free_fingers)
        presets = _LH_FINGER_PRESETS if hand == "LH" else _RH_FINGER_PRESETS

        multi_items: list[tuple[str, str]] = []
        single_items: list[tuple[str, str]] = []
        for key, fingers, desc in presets:
            if set(fingers).issubset(free_set):
                if len(fingers) >= 2:
                    multi_items.append((key, desc))
                else:
                    single_items.append((key, desc))

        # Ensure at least one 3+ and one 2-finger preset remain reachable when free fingers allow.
        if len(free_fingers) >= 3 and not any(
            len(self._parse_finger_combo(k)) >= 3 for k, _ in multi_items
        ):
            f_triad = (free_fingers[0], free_fingers[len(free_fingers) // 2], free_fingers[-1])
            triad_key = "_".join(f"f{f}" for f in f_triad)
            multi_items.insert(
                0, (triad_key, f"Three-finger voicing ({'-'.join(map(str, f_triad))})")
            )

        if len(free_fingers) >= 2 and not any(
            len(self._parse_finger_combo(k)) >= 2 for k, _ in multi_items
        ):
            f_dyad = (free_fingers[0], free_fingers[-1])
            dyad_key = "_".join(f"f{f}" for f in f_dyad)
            multi_items.append(
                (dyad_key, f"Two-finger interval ({'-'.join(map(str, f_dyad))})")
            )

        criteria: dict[str, str] = {}
        for key, desc in multi_items + single_items:
            criteria[key] = desc
        return criteria

    def _valid_rhythm_pattern_criteria(
        self,
        hand: str,
        free_fingers: list[int],
        other_free_count: int,
        slot_indices: list[int],
        allow_silent_beat: bool,
    ) -> dict[str, str]:
        if not free_fingers:
            return {
                "hold_or_rest": f"Hold existing {hand} notes (all 5 fingers currently holding)"
            }

        criteria: dict[str, str] = {}
        slot_set = set(slot_indices)
        for key, raw_slots in _RHYTHM_PATTERN_SLOTS.items():
            if key == "hold_or_rest":
                continue
            if any(s in slot_set for s in raw_slots) or len(slot_indices) < 4:
                criteria[key] = _RHYTHM_PATTERN_LABELS[key]

        if len(free_fingers) < 5 or other_free_count >= 1 or allow_silent_beat:
            criteria["hold_or_rest"] = _RHYTHM_PATTERN_LABELS["hold_or_rest"]
        return criteria

    @staticmethod
    def _pick_best_active_pattern(
        ans: DecisionAnswer | None,
        pattern_criteria: dict[str, str],
    ) -> str:
        active_options = [k for k in pattern_criteria if k != "hold_or_rest"]
        if not active_options:
            return "hold_or_rest"
        probs = ans.probabilities if ans is not None else {}
        if any(probs.get(k, 0.0) > 0.0 for k in active_options):
            return max(active_options, key=lambda k: probs.get(k, 0.0))
        return active_options[0]

    def _expand_pattern_to_slots(
        self,
        hand: str,
        pattern: str,
        fingers: list[int],
        action: str,
        slot_indices: list[int],
    ) -> tuple[dict[int, list[int]], tuple[int, int] | None]:
        by_slot: dict[int, list[int]] = {s: [] for s in slot_indices}
        if pattern == "hold_or_rest" or not fingers:
            return by_slot, None

        raw_slots = _RHYTHM_PATTERN_SLOTS.get(pattern, ())
        active_slots = [s for s in raw_slots if s in slot_indices]
        if raw_slots and not active_slots:
            active_slots = [slot_indices[0]]
        if not active_slots:
            return by_slot, None

        if len(active_slots) == 1:
            s0 = active_slots[0]
            by_slot[s0] = list(fingers)
            anchor_sf = (
                (s0, self._anchor_finger_for_independent(hand, fingers))
                if action == "independent_fingers" and len(fingers) >= 2
                else None
            )
            return by_slot, anchor_sf

        if len(fingers) == 1:
            for s in active_slots:
                by_slot[s] = list(fingers)
            return by_slot, None

        if action == "independent_fingers":
            anchor_f = self._anchor_finger_for_independent(hand, fingers)
            moving = [f for f in fingers if f != anchor_f]
            s0 = active_slots[0]
            by_slot[s0] = [anchor_f]
            rest_slots = active_slots[1:]
            if len(moving) <= len(rest_slots):
                for idx, s in enumerate(rest_slots):
                    by_slot[s] = [moving[idx % len(moving)]]
            else:
                for idx, f in enumerate(moving):
                    by_slot[rest_slots[idx % len(rest_slots)]].append(f)
            return by_slot, (s0, anchor_f)

        if action == "chord_roll":
            for idx, s in enumerate(active_slots):
                by_slot[s] = [fingers[idx % len(fingers)]]
            return by_slot, None

        # chord_block across multiple slots: full grip on first active slot, step fingers across follow-ups
        by_slot[active_slots[0]] = list(fingers)
        for idx, s in enumerate(active_slots[1:], start=1):
            by_slot[s] = [fingers[idx % len(fingers)]]
        return by_slot, None

    def _pick_best_active_fingers(
        self,
        ans: DecisionAnswer | None,
        finger_criteria: dict[str, str],
    ) -> str:
        active_options = [
            k for k in finger_criteria if k not in ("hold_or_rest", "all_held", "none")
        ]
        if not active_options:
            return next(iter(finger_criteria), "all_held")
        probs = ans.probabilities if ans is not None else {}
        if any(probs.get(k, 0.0) > 0.0 for k in active_options):
            return max(active_options, key=lambda k: probs.get(k, 0.0))
        return active_options[0]

    def _resolve_primary_fingers(
        self,
        hand: str,
        raw_finger_choice: str,
        finger_ans: DecisionAnswer | None,
        finger_criteria: dict[str, str],
        free_fingers: list[int],
    ) -> list[int]:
        if raw_finger_choice in ("hold_or_rest", "all_held", "none") or not free_fingers:
            return []

        probs = finger_ans.probabilities if finger_ans is not None else {}
        free_set = set(free_fingers)
        parsed = self._parse_finger_combo(raw_finger_choice)
        if not parsed or not set(parsed).issubset(free_set):
            fallback_key = self._pick_best_active_fingers(finger_ans, finger_criteria)
            parsed = self._parse_finger_combo(fallback_key)
            if not parsed:
                return []

        if len(parsed) == 1:
            chosen_key = f"f{parsed[0]}"
            single_keys = [
                k for k in finger_criteria if len(self._parse_finger_combo(k)) == 1
            ]
            # Vary away from repeating thumb f1 constantly when alternatives are close or repeated.
            if chosen_key == "f1":
                alt_keys = [k for k in single_keys if k != "f1"]
                if alt_keys:
                    p_f1 = probs.get("f1", 0.0)
                    best_alt = max(alt_keys, key=lambda k: probs.get(k, 0.0))
                    p_alt = probs.get(best_alt, 0.0)
                    if (
                        self._planned_last_single_finger[hand] == 1
                        and p_alt > 0.0
                        and p_alt >= (p_f1 - 0.15)
                    ):
                        chosen_key = best_alt
                    elif self._planned_consecutive_f1[hand] >= 2:
                        if p_alt > 0.0:
                            chosen_key = best_alt
                        else:
                            preferred_alts = [
                                f"f{f}" for f in (3, 2, 4, 5) if f"f{f}" in alt_keys
                            ]
                            chosen_key = preferred_alts[0] if preferred_alts else alt_keys[0]
            parsed = self._parse_finger_combo(chosen_key)

        order_rank = {f: idx for idx, f in enumerate(_HAND_FINGER_ORDER[hand])}
        return sorted(parsed, key=lambda f: order_rank.get(f, 99))

    def _hand_has_held_notes(self, hand: str) -> bool:
        return any(
            n.hand == hand and not n.sustained_by_pedal
            for n in self._planned_active_notes
        )

    def _plan_beat_16th_slots(
        self,
        steps_done: int,
        max_steps: int | None,
    ) -> tuple[int, bool]:
        start_sub, _ = format_beat_subdivision(self._planned_beat)
        beat_num = max(0, int(round(self._planned_beat - (start_sub * _SIXTEENTH_STEP_BEATS))))
        slot_indices = list(range(start_sub, 4))

        free_lh_initial = self._planned_free_finger_list("LH")
        free_rh_initial = self._planned_free_finger_list("RH")
        lh_free_str = ",".join(f"f{f}" for f in free_lh_initial) if free_lh_initial else "none"
        rh_free_str = ",".join(f"f{f}" for f in free_rh_initial) if free_rh_initial else "none"

        allow_silent_beat = self._event_index > 0 and not self._planned_last_was_rest
        lh_rhythm_criteria = self._valid_rhythm_pattern_criteria(
            "LH", free_lh_initial, len(free_rh_initial), slot_indices, allow_silent_beat
        )
        rh_rhythm_criteria = self._valid_rhythm_pattern_criteria(
            "RH", free_rh_initial, len(free_lh_initial), slot_indices, allow_silent_beat
        )
        lh_finger_criteria = self._valid_finger_combo_criteria("LH", free_lh_initial)
        rh_finger_criteria = self._valid_finger_combo_criteria("RH", free_rh_initial)
        style_criteria = self._valid_multi_finger_style_criteria()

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
                key="lh_rhythm_pattern",
                qtype="choice",
                instructions=(
                    f"16th Beat Grid (M{self._planned_measure} B{beat_num}): Choose LH rhythm pattern "
                    f"(prev LH rhythm: {self._planned_last_lh_rhythm}; style: {self._planned_musical_style}). "
                    "Contrast sustained bass/chords (quarter_on_1 / two_eighths) with moving off-beats or arpeggios."
                ),
                criteria=lh_rhythm_criteria,
            ),
            DecisionQuestion(
                key="rh_rhythm_pattern",
                qtype="choice",
                instructions=(
                    f"16th Beat Grid (M{self._planned_measure} B{beat_num}): Choose RH rhythm pattern "
                    f"(prev RH rhythm: {self._planned_last_rh_rhythm}; style: {self._planned_musical_style}). "
                    "Create genuine 16th-note rhythmic variety (two_eighths, dotted_eighth_sixteenth, "
                    "eighth_two_sixteenths, four_sixteenths, or syncopated_offbeat)."
                ),
                criteria=rh_rhythm_criteria,
            ),
            DecisionQuestion(
                key="lh_fingers",
                qtype="choice",
                instructions=(
                    f"SEED (Primary Fingering): Choose which FREE LH ({self._planned_lh_clef} clef) "
                    f"finger grip plays on M{self._planned_measure} B{beat_num} "
                    f"(available: {lh_free_str}; prev: {self._planned_last_lh_action}). "
                    "Prefer rich multi-finger piano chords/voicings when free fingers allow."
                ),
                criteria=lh_finger_criteria,
            ),
            DecisionQuestion(
                key="rh_fingers",
                qtype="choice",
                instructions=(
                    f"SEED (Primary Fingering): Choose which FREE RH ({self._planned_rh_clef} clef) "
                    f"finger grip plays on M{self._planned_measure} B{beat_num} "
                    f"(available: {rh_free_str}; prev: {self._planned_last_rh_action}). "
                    "Prefer rich multi-finger piano chords/rolls/polyphony alongside melody."
                ),
                criteria=rh_finger_criteria,
            ),
            DecisionQuestion(
                key="lh_action",
                qtype="choice",
                instructions=(
                    "Sub-Flow B (LH Multi-Finger Style): If LH plays 2+ fingers, how should they execute "
                    "(simultaneous chord_block, arpeggiated chord_roll, or anchor+moving independent_fingers)?"
                ),
                criteria=style_criteria,
            ),
            DecisionQuestion(
                key="rh_action",
                qtype="choice",
                instructions=(
                    "Sub-Flow B (RH Multi-Finger Style): If RH plays 2+ fingers, how should they execute "
                    "(simultaneous chord_block, arpeggiated chord_roll, or anchor+moving independent_fingers)?"
                ),
                criteria=style_criteria,
            ),
            DecisionQuestion(
                key="sustain_pedal",
                qtype="choice",
                instructions="Sub-Flow D1: Right foot damper (sustain) pedal for this beat?",
                criteria=sustain_criteria,
            ),
            DecisionQuestion(
                key="soft_pedal",
                qtype="choice",
                instructions="Sub-Flow D1: Left foot soft (una corda) pedal for this beat?",
                criteria=soft_criteria,
            ),
        ]

        c1_ans = self._ask("16th-Note Beat Grid & Pedals", call1_questions)

        lh_default_pat = self._pick_best_active_pattern(None, lh_rhythm_criteria)
        rh_default_pat = self._pick_best_active_pattern(None, rh_rhythm_criteria)
        lh_pattern = self._pick_choice(
            c1_ans, "lh_rhythm_pattern", lh_rhythm_criteria, lh_default_pat
        )
        rh_pattern = self._pick_choice(
            c1_ans, "rh_rhythm_pattern", rh_rhythm_criteria, rh_default_pat
        )

        # Guard: Beat 1 (and after a completely silent beat) must play >= 1 note.
        if (
            not allow_silent_beat
            and lh_pattern == "hold_or_rest"
            and rh_pattern == "hold_or_rest"
            and (free_lh_initial or free_rh_initial)
        ):
            lh_best_pat = self._pick_best_active_pattern(
                c1_ans.get("lh_rhythm_pattern"), lh_rhythm_criteria
            )
            rh_best_pat = self._pick_best_active_pattern(
                c1_ans.get("rh_rhythm_pattern"), rh_rhythm_criteria
            )
            lh_prob = (
                c1_ans["lh_rhythm_pattern"].probabilities.get(lh_best_pat, 0.0)
                if "lh_rhythm_pattern" in c1_ans
                else 0.0
            )
            rh_prob = (
                c1_ans["rh_rhythm_pattern"].probabilities.get(rh_best_pat, 0.0)
                if "rh_rhythm_pattern" in c1_ans
                else 0.0
            )
            if free_rh_initial and (not free_lh_initial or rh_prob >= lh_prob):
                rh_pattern = rh_best_pat
            else:
                lh_pattern = lh_best_pat

        lh_default_f = self._pick_best_active_fingers(None, lh_finger_criteria)
        rh_default_f = self._pick_best_active_fingers(None, rh_finger_criteria)
        raw_lh_fingers = self._pick_choice(c1_ans, "lh_fingers", lh_finger_criteria, lh_default_f)
        raw_rh_fingers = self._pick_choice(c1_ans, "rh_fingers", rh_finger_criteria, rh_default_f)

        chosen_lh_grip = (
            []
            if lh_pattern == "hold_or_rest"
            else self._resolve_primary_fingers(
                "LH",
                raw_lh_fingers,
                c1_ans.get("lh_fingers"),
                lh_finger_criteria,
                free_lh_initial,
            )
        )
        chosen_rh_grip = (
            []
            if rh_pattern == "hold_or_rest"
            else self._resolve_primary_fingers(
                "RH",
                raw_rh_fingers,
                c1_ans.get("rh_fingers"),
                rh_finger_criteria,
                free_rh_initial,
            )
        )

        lh_style = self._pick_choice(c1_ans, "lh_action", style_criteria, "chord_block")
        rh_style = self._pick_choice(c1_ans, "rh_action", style_criteria, "chord_block")
        sustain_choice = self._pick_choice(c1_ans, "sustain_pedal", sustain_criteria, "up")
        soft_choice = self._pick_choice(c1_ans, "soft_pedal", soft_criteria, "up")
        self._apply_planned_pedals(sustain_choice, soft_choice)

        chosen_lh_by_slot, lh_anchor_sf = self._expand_pattern_to_slots(
            "LH", lh_pattern, chosen_lh_grip, lh_style, slot_indices
        )
        chosen_rh_by_slot, rh_anchor_sf = self._expand_pattern_to_slots(
            "RH", rh_pattern, chosen_rh_grip, rh_style, slot_indices
        )

        for hand, grip in (("LH", chosen_lh_grip), ("RH", chosen_rh_grip)):
            if len(grip) == 1:
                f = grip[0]
                self._planned_consecutive_f1[hand] = (
                    self._planned_consecutive_f1[hand] + 1 if f == 1 else 0
                )
                self._planned_last_single_finger[hand] = f
            elif len(grip) >= 2:
                self._planned_consecutive_f1[hand] = 0
                self._planned_last_single_finger[hand] = None

        self._planned_last_lh_rhythm = lh_pattern if chosen_lh_grip else "hold_or_rest"
        self._planned_last_rh_rhythm = rh_pattern if chosen_rh_grip else "hold_or_rest"

        any_active = any(
            chosen_lh_by_slot[s] or chosen_rh_by_slot[s] for s in slot_indices
        )
        if not any_active:
            return self._plan_rest_beat(
                slot_indices=slot_indices,
                steps_done=steps_done,
                max_steps=max_steps,
            )

        planned_by_slot, c2_ans = self._ask_beat_16th_pitches_and_next(
            slot_indices=slot_indices,
            chosen_lh_by_slot=chosen_lh_by_slot,
            chosen_rh_by_slot=chosen_rh_by_slot,
            lh_action=lh_style,
            rh_action=rh_style,
            start_sub=start_sub,
            beat_num=beat_num,
            lh_anchor_sf=lh_anchor_sf,
            rh_anchor_sf=rh_anchor_sf,
        )

        done_ans = c2_ans.get("is_song_done")
        noul_val = (
            float(done_ans.noul)
            if done_ans is not None and done_ans.noul is not None
            else 0.0
        )
        self._planned_navigation = self._pick_choice(
            c2_ans, "navigation_direction", _NAV_CRITERIA, "next_beat"
        )

        events_emitted = 0
        for s in slot_indices:
            if max_steps is not None and (steps_done + events_emitted) >= max_steps:
                break

            strike_measure = self._planned_measure
            strike_beat = self._planned_beat
            sub_idx, sub_label = format_beat_subdivision(strike_beat)

            slot_notes = [dict(item) for item in planned_by_slot.get(s, [])]
            if slot_notes:
                slot_notes = self._resolve_slot_finger_conflicts(slot_notes)
                self._align_pitches_anatomically(slot_notes)
                slot_notes, lh_span_rolled, rh_span_rolled = self._handle_hand_span_gate(
                    slot_notes, lh_style, rh_style
                )
            else:
                lh_span_rolled = False
                rh_span_rolled = False

            lh_final_count = sum(1 for n in slot_notes if n["hand"] == "LH")
            rh_final_count = sum(1 for n in slot_notes if n["hand"] == "RH")
            lh_rolled = (lh_style == "chord_roll" and lh_final_count >= 2) or lh_span_rolled
            rh_rolled = (rh_style == "chord_roll" and rh_final_count >= 2) or rh_span_rolled

            if lh_final_count == 0:
                lh_technique = "holding" if self._hand_has_held_notes("LH") else "rest"
            elif lh_rolled and lh_final_count >= 2:
                lh_technique = "chord_roll"
                self._planned_last_lh_action = "chord_roll"
            elif lh_final_count == 1:
                lh_technique = "single_note"
                self._planned_last_lh_action = "single_note"
            else:
                lh_technique = lh_style
                self._planned_last_lh_action = lh_style

            if rh_final_count == 0:
                rh_technique = "holding" if self._hand_has_held_notes("RH") else "rest"
            elif rh_rolled and rh_final_count >= 2:
                rh_technique = "chord_roll"
                self._planned_last_rh_action = "chord_roll"
            elif rh_final_count == 1:
                rh_technique = "single_note"
                self._planned_last_rh_action = "single_note"
            else:
                rh_technique = rh_style
                self._planned_last_rh_action = rh_style

            pre_existing = [replace(n) for n in self._planned_active_notes]
            newly_struck = self._strike_planned_notes(slot_notes) if slot_notes else []

            roll_frames = (
                self._apply_roll_stagger_and_build_frames(
                    newly_struck=newly_struck,
                    pre_existing=[
                        n
                        for n in pre_existing
                        if n.midi not in {st.midi for st in newly_struck}
                    ],
                    lh_rolled=lh_rolled,
                    rh_rolled=rh_rolled,
                    step_beats=_SIXTEENTH_STEP_BEATS,
                    bpm=self._planned_bpm,
                )
                if newly_struck
                else []
            )

            active_on_strike = [replace(n) for n in self._planned_active_notes]
            pedals_on_strike = PedalState(
                sustain=self._planned_pedals.sustain,
                soft=self._planned_pedals.soft,
            )
            lh_free_on_strike = self._planned_free_fingers("LH")
            rh_free_on_strike = self._planned_free_fingers("RH")

            self._advance_planned_polyphony(_SIXTEENTH_STEP_BEATS)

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
                subdivision_index=sub_idx,
                subdivision_label=sub_label,
                next_measure=self._planned_measure,
                next_beat=round(self._planned_beat, 3),
                is_rest=not bool(newly_struck),
                step_beats=_SIXTEENTH_STEP_BEATS,
                newly_struck=[replace(n) for n in newly_struck],
                active_notes_on_strike=active_on_strike,
                active_notes_after_release=[replace(n) for n in self._planned_active_notes],
                pedals=pedals_on_strike,
                lh_free_on_strike=lh_free_on_strike,
                rh_free_on_strike=rh_free_on_strike,
                lh_free_after_release=self._planned_free_fingers("LH"),
                rh_free_after_release=self._planned_free_fingers("RH"),
                is_ending=False,
                lh_technique=lh_technique,
                rh_technique=rh_technique,
                roll_frames=roll_frames,
            )
            self._enqueue_event(event)
            events_emitted += 1

        self._planned_last_was_rest = False
        should_finish = (
            self._planned_measure >= 4 and noul_val >= 0.5
        ) or (noul_val >= 0.9)
        return events_emitted, should_finish

    def _plan_rest_beat(
        self,
        slot_indices: list[int],
        steps_done: int,
        max_steps: int | None,
    ) -> tuple[int, bool]:
        rest_behavior_criteria = {
            "hold_ringing": "Keep currently held fingers / sustain pedal ringing",
            "damp_all": "Lift sustain pedal to damp sustained strings",
        }
        questions = [
            DecisionQuestion(
                key="rest_behavior",
                qtype="choice",
                instructions="Sub-Flow B (Rest Beat): Hold ringing notes or damp pedal?",
                criteria=rest_behavior_criteria,
            ),
            DecisionQuestion(
                key="is_song_done",
                qtype="noul",
                instructions=(
                    f"SEED: Is this song done? (Measure {self._planned_measure}/{self._max_measures}, "
                    f"beat {self._planned_beat:.2f}; minimum 4 measures recommended unless cadencing)"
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

        answers = self._ask("Rest Beat & Next", questions)
        rest_behavior = self._pick_choice(
            answers, "rest_behavior", rest_behavior_criteria, "hold_ringing"
        )
        if rest_behavior == "damp_all":
            self._planned_pedals.sustain = False
            self._clear_planned_pedal_sustained_notes()

        self._planned_last_lh_action = "hold_or_rest"
        self._planned_last_rh_action = "hold_or_rest"

        events_emitted = 0
        for _s in slot_indices:
            if max_steps is not None and (steps_done + events_emitted) >= max_steps:
                break

            strike_measure = self._planned_measure
            strike_beat = self._planned_beat
            sub_idx, sub_label = format_beat_subdivision(strike_beat)

            active_on_strike = [replace(n) for n in self._planned_active_notes]
            pedals_on_strike = PedalState(
                sustain=self._planned_pedals.sustain,
                soft=self._planned_pedals.soft,
            )
            lh_free_on_strike = self._planned_free_fingers("LH")
            rh_free_on_strike = self._planned_free_fingers("RH")
            lh_technique = "holding" if self._hand_has_held_notes("LH") else "rest"
            rh_technique = "holding" if self._hand_has_held_notes("RH") else "rest"

            self._advance_planned_polyphony(_SIXTEENTH_STEP_BEATS)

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
                subdivision_index=sub_idx,
                subdivision_label=sub_label,
                next_measure=self._planned_measure,
                next_beat=round(self._planned_beat, 3),
                is_rest=True,
                step_beats=_SIXTEENTH_STEP_BEATS,
                newly_struck=[],
                active_notes_on_strike=active_on_strike,
                active_notes_after_release=[replace(n) for n in self._planned_active_notes],
                pedals=pedals_on_strike,
                lh_free_on_strike=lh_free_on_strike,
                rh_free_on_strike=rh_free_on_strike,
                lh_free_after_release=self._planned_free_fingers("LH"),
                rh_free_after_release=self._planned_free_fingers("RH"),
                is_ending=False,
                lh_technique=lh_technique,
                rh_technique=rh_technique,
                roll_frames=[],
            )
            self._enqueue_event(event)
            events_emitted += 1

        self._planned_last_was_rest = True
        ans = answers.get("is_song_done")
        noul_val = float(ans.noul) if ans is not None and ans.noul is not None else 0.0
        self._planned_navigation = self._pick_choice(
            answers, "navigation_direction", _NAV_CRITERIA, "next_beat"
        )
        should_finish = (
            self._planned_measure >= 4 and noul_val >= 0.5
        ) or (noul_val >= 0.9)
        return events_emitted, should_finish

    @staticmethod
    def _anchor_finger_for_independent(hand: str, fingers: list[int]) -> int:
        if hand == "LH":
            return fingers[0]  # lowest bass finger (e.g. f5)
        return 5 if 5 in fingers else fingers[0]

    def _resolve_slot_finger_conflicts(
        self, slot_notes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Shift colliding fingers to free fingers when pitch differs so held notes keep ringing."""
        for hand in ("LH", "RH"):
            held_by_finger = {
                n.finger: n
                for n in self._planned_active_notes
                if n.hand == hand and not n.sustained_by_pedal
            }
            if not held_by_finger:
                continue

            hand_items = [item for item in slot_notes if item["hand"] == hand]
            if not hand_items:
                continue

            assigned_fingers: set[int] = set()
            conflicting: list[dict[str, Any]] = []
            for item in hand_items:
                f = int(item["finger"])
                if f not in held_by_finger and f not in assigned_fingers:
                    assigned_fingers.add(f)
                else:
                    conflicting.append(item)

            order = _HAND_FINGER_ORDER[hand]
            order_idx = {f: idx for idx, f in enumerate(order)}
            for item in conflicting:
                orig_f = int(item["finger"])
                held_note = held_by_finger.get(orig_f)
                if held_note is not None and int(item["midi"]) != held_note.midi:
                    free_candidates = [
                        f
                        for f in order
                        if f not in held_by_finger and f not in assigned_fingers
                    ]
                    if free_candidates:
                        best_f = min(
                            free_candidates,
                            key=lambda f: (abs(f - orig_f), order_idx.get(f, 99)),
                        )
                        item["finger"] = best_f
                        assigned_fingers.add(best_f)
                        continue
                assigned_fingers.add(orig_f)
        return slot_notes

    @staticmethod
    def _next_strike_gap_beats(
        slot_idx: int,
        slot_indices: list[int],
        chosen_by_slot: dict[int, list[int]],
    ) -> float | None:
        for later_s in slot_indices:
            if later_s > slot_idx and chosen_by_slot.get(later_s):
                return (later_s - slot_idx) * _SIXTEENTH_STEP_BEATS
        return None

    def _ask_beat_16th_pitches_and_next(
        self,
        slot_indices: list[int],
        chosen_lh_by_slot: dict[int, list[int]],
        chosen_rh_by_slot: dict[int, list[int]],
        lh_action: str,
        rh_action: str,
        start_sub: int,
        beat_num: int,
        lh_anchor_sf: tuple[int, int] | None = None,
        rh_anchor_sf: tuple[int, int] | None = None,
    ) -> tuple[dict[int, list[dict[str, Any]]], dict[str, DecisionAnswer]]:
        recent_str = (
            ", ".join(self._planned_recent_notes[-4:])
            if self._planned_recent_notes
            else "start of piece"
        )

        # (slot_idx, hand, finger, pos, total, action, is_anchor)
        finger_plan: list[tuple[int, str, int, int, int, str, bool]] = []
        any_lh = False
        any_rh = False
        for s in slot_indices:
            lh_fingers = chosen_lh_by_slot.get(s, [])
            rh_fingers = chosen_rh_by_slot.get(s, [])
            if lh_fingers:
                any_lh = True
                lh_anchor = (
                    lh_anchor_sf[1]
                    if lh_anchor_sf is not None and lh_anchor_sf[0] == s
                    else (
                        self._anchor_finger_for_independent("LH", lh_fingers)
                        if lh_action == "independent_fingers" and len(lh_fingers) >= 2
                        else None
                    )
                )
                for pos, finger in enumerate(lh_fingers):
                    finger_plan.append(
                        (s, "LH", finger, pos, len(lh_fingers), lh_action, lh_anchor == finger)
                    )
            if rh_fingers:
                any_rh = True
                rh_anchor = (
                    rh_anchor_sf[1]
                    if rh_anchor_sf is not None and rh_anchor_sf[0] == s
                    else (
                        self._anchor_finger_for_independent("RH", rh_fingers)
                        if rh_action == "independent_fingers" and len(rh_fingers) >= 2
                        else None
                    )
                )
                for pos, finger in enumerate(rh_fingers):
                    finger_plan.append(
                        (s, "RH", finger, pos, len(rh_fingers), rh_action, rh_anchor == finger)
                    )

        questions: list[DecisionQuestion] = []
        for s, hand, finger, pos, total, action, is_anchor in finger_plan:
            clef = self._planned_lh_clef if hand == "LH" else self._planned_rh_clef
            pitch_criteria = self._pitch_criteria_for_hand(hand)
            role_hint = self._finger_role_hint(hand, finger, pos, total, clef)
            slot_label = f"{beat_num}{_SUBDIVISION_NAMES[s]}"
            h_low = hand.lower()
            prefix = f"s{s}_{h_low}_f{finger}"

            chosen_map = chosen_lh_by_slot if hand == "LH" else chosen_rh_by_slot
            gap_beats = self._next_strike_gap_beats(s, slot_indices, chosen_map)

            has_anchor_for_hand = (
                (hand == "LH" and (lh_anchor_sf is not None or (action == "independent_fingers" and total >= 2)))
                or (hand == "RH" and (rh_anchor_sf is not None or (action == "independent_fingers" and total >= 2)))
            )
            if action == "independent_fingers" and has_anchor_for_hand:
                if is_anchor:
                    dur_instruction = (
                        f"16th Slot {slot_label} Duration for {hand} f{finger} (ANCHOR finger): "
                        "choose half or whole to hold while other fingers move."
                    )
                else:
                    dur_instruction = (
                        f"16th Slot {slot_label} Duration for {hand} f{finger} (MOVING finger): "
                        "choose sixteenth, eighth, or dotted_eighth while anchor finger holds."
                    )
            else:
                if gap_beats is not None:
                    gap_hint = (
                        f"Next {hand} strike in {gap_beats:.2f}b; match length cleanly "
                        "(e.g. sixteenth=0.25b, eighth=0.5b, dotted_eighth=0.75b) or hold longer to overlap."
                    )
                else:
                    gap_hint = (
                        "Vary note lengths naturally (sixteenth, eighth, dotted_eighth, quarter, half, whole)."
                    )
                dur_instruction = (
                    f"16th Slot {slot_label} Duration for {hand} f{finger}: {gap_hint}"
                )

            questions.extend(
                [
                    DecisionQuestion(
                        key=f"{prefix}_pitch",
                        qtype="choice",
                        instructions=(
                            f"16th Slot {slot_label} Pitch: Choose {hand} f{finger} ({clef} clef, {role_hint}) "
                            f"in {self._planned_key_signature} (M{self._planned_measure} {slot_label}; "
                            f"recent: {recent_str}). Create melodic/harmonic progression across 1 -> 1e -> 1& -> 1a."
                        ),
                        criteria=pitch_criteria,
                    ),
                    DecisionQuestion(
                        key=f"{prefix}_duration",
                        qtype="choice",
                        instructions=dur_instruction,
                        criteria=_DURATION_CRITERIA,
                    ),
                ]
            )

        if any_lh:
            questions.extend(
                [
                    DecisionQuestion(
                        key="lh_articulation",
                        qtype="choice",
                        instructions=f"Sub-Flow C: Articulation for LH on beat {beat_num}?",
                        criteria=_ARTICULATION_CRITERIA,
                    ),
                    DecisionQuestion(
                        key="lh_dynamic",
                        qtype="choice",
                        instructions=(
                            f"Sub-Flow C: Dynamic level for LH on beat {beat_num} "
                            f"(opening dynamic: {self._planned_opening_dynamic})?"
                        ),
                        criteria=_DYNAMIC_CRITERIA,
                    ),
                ]
            )
        if any_rh:
            questions.extend(
                [
                    DecisionQuestion(
                        key="rh_articulation",
                        qtype="choice",
                        instructions=f"Sub-Flow C: Articulation for RH on beat {beat_num}?",
                        criteria=_ARTICULATION_CRITERIA,
                    ),
                    DecisionQuestion(
                        key="rh_dynamic",
                        qtype="choice",
                        instructions=(
                            f"Sub-Flow C: Dynamic level for RH on beat {beat_num} "
                            f"(opening dynamic: {self._planned_opening_dynamic})?"
                        ),
                        criteria=_DYNAMIC_CRITERIA,
                    ),
                ]
            )

        questions.extend(
            [
                DecisionQuestion(
                    key="is_song_done",
                    qtype="noul",
                    instructions=(
                        f"SEED: Is this song done after beat {beat_num}? "
                        f"(Measure {self._planned_measure}/{self._max_measures}, "
                        f"beat {beat_num}; minimum 4 measures recommended unless cadencing)"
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

        answers = self._ask("16th-Note Pitches, Lengths & Next", questions)

        artic_by_hand: dict[str, str] = {}
        vel_by_hand: dict[str, int] = {}
        for hand, active_flag in (("LH", any_lh), ("RH", any_rh)):
            if not active_flag:
                continue
            h_low = hand.lower()
            artic_by_hand[hand] = self._pick_choice(
                answers, f"{h_low}_articulation", _ARTICULATION_CRITERIA, "legato"
            )
            dyn_key = self._pick_choice(
                answers,
                f"{h_low}_dynamic",
                _DYNAMIC_VELOCITY,
                self._planned_opening_dynamic,
            )
            vel_by_hand[hand] = _DYNAMIC_VELOCITY[dyn_key]

        planned_by_slot: dict[int, list[dict[str, Any]]] = {s: [] for s in slot_indices}
        used_in_slot: dict[int, set[int]] = {
            s: {
                n.midi
                for n in self._planned_active_notes
                if not n.sustained_by_pedal
                and n.remaining_beats > ((s - start_sub) * _SIXTEENTH_STEP_BEATS + 1e-6)
            }
            for s in slot_indices
        }

        for s, hand, finger, pos, _total, _action, _is_anchor in finger_plan:
            h_low = hand.lower()
            prefix = f"s{s}_{h_low}_f{finger}"
            pitch_criteria = self._pitch_criteria_for_hand(hand)
            pitch_name = self._pick_choice(answers, f"{prefix}_pitch", pitch_criteria)
            midi = note_name_to_midi(pitch_name)
            if midi in used_in_slot[s]:
                midi = self._pick_harmonious_fallback(
                    midi, pitch_criteria, used_in_slot[s], prefer_up=(pos > 0)
                )
            used_in_slot[s].add(midi)

            dur_key = self._pick_choice(
                answers, f"{prefix}_duration", _DURATION_BEATS, "quarter"
            )
            planned_by_slot[s].append(
                {
                    "midi": midi,
                    "note_name": midi_to_note_name(midi),
                    "hand": hand,
                    "finger": finger,
                    "duration_beats": _DURATION_BEATS[dur_key],
                    "velocity": vel_by_hand[hand],
                    "articulation": artic_by_hand[hand],
                }
            )

        # Ensure independent_fingers differentiates anchor vs moving finger durations across the beat.
        for hand, action, anchor_sf in (
            ("LH", lh_action, lh_anchor_sf),
            ("RH", rh_action, rh_anchor_sf),
        ):
            if action != "independent_fingers":
                continue
            if anchor_sf is not None:
                beat_hand_items = [
                    (s, item)
                    for s in slot_indices
                    for item in planned_by_slot[s]
                    if item["hand"] == hand
                ]
                if (
                    len(beat_hand_items) >= 2
                    and len({item["duration_beats"] for _s, item in beat_hand_items}) == 1
                ):
                    for s, item in beat_hand_items:
                        if (s, int(item["finger"])) == anchor_sf:
                            item["duration_beats"] = max(2.0, item["duration_beats"])
                        else:
                            item["duration_beats"] = min(0.5, item["duration_beats"])
                continue
            for s in slot_indices:
                hand_items = [item for item in planned_by_slot[s] if item["hand"] == hand]
                if len(hand_items) >= 2 and len({item["duration_beats"] for item in hand_items}) == 1:
                    anchor_f = self._anchor_finger_for_independent(
                        hand, [int(item["finger"]) for item in hand_items]
                    )
                    for item in hand_items:
                        if int(item["finger"]) == anchor_f:
                            item["duration_beats"] = max(2.0, item["duration_beats"])
                        else:
                            item["duration_beats"] = min(0.5, item["duration_beats"])

        return planned_by_slot, answers

    @staticmethod
    def _align_pitches_anatomically(planned: list[dict[str, Any]]) -> None:
        """Sort each hand's newly chosen pitches ascending and pair with natural finger order (LH 5->1, RH 1->5)."""
        for hand in ("LH", "RH"):
            rank = {f: idx for idx, f in enumerate(_HAND_FINGER_ORDER[hand])}
            hand_items = sorted(
                (item for item in planned if item["hand"] == hand),
                key=lambda item: rank.get(int(item["finger"]), 99),
            )
            if len(hand_items) < 2:
                continue
            sorted_pitches = sorted(
                (int(item["midi"]), str(item["note_name"])) for item in hand_items
            )
            for item, (midi, note_name) in zip(hand_items, sorted_pitches):
                item["midi"] = midi
                item["note_name"] = note_name

    @staticmethod
    def _finger_role_hint(
        hand: str, finger: int, pos: int, total: int, clef: str | None = None
    ) -> str:
        effective_clef = clef or ("Bass" if hand == "LH" else "Treble")
        if hand == "LH":
            if effective_clef == "Treble":
                if total <= 1:
                    return f"treble-clef LH f{finger} accompaniment (C4-C6)"
                if pos == 0:
                    return f"lower treble LH f{finger} accompaniment (C4-G4)"
                return f"upper treble LH f{finger} accompaniment (A4-C6)"
            finger_roles = {
                5: "lowest bass root / foundation (C2-B2)",
                4: "lower-middle bass voice (E2-D3)",
                3: "middle bass fifth/third (G2-G3)",
                2: "upper-inner tenor voice (C3-A3)",
                1: "upper bass/tenor voice (C3-C4)",
            }
            if total <= 1:
                return f"bass root / foundation (f{finger})"
            return finger_roles.get(finger, f"LH bass f{finger} voice")

        if effective_clef == "Bass":
            if total <= 1:
                return f"bass-clef RH f{finger} baritone melody (C2-C4)"
            if pos == 0:
                return f"lower bass-clef RH f{finger} harmony (C2-G2)"
            return f"upper bass-clef RH f{finger} melody (A2-C4)"
        if total <= 1:
            return f"top melody line (f{finger})"
        rh_roles = {
            1: "RH thumb (1) lower harmony / pedal anchor (C4-B4)",
            2: "RH index (2) lower-middle harmony/melody (D4-C5)",
            3: "RH middle (3) inner chord/melody voice (E4-E5)",
            4: "RH ring (4) upper-middle harmony/melody (F4-G5)",
            5: "RH pinky (5) top soprano melody (G4-C6)",
        }
        return rh_roles.get(finger, f"RH f{finger} treble voice")

    @staticmethod
    def _voice_role_hint(
        hand: str, pos: int, total: int, clef: str | None = None
    ) -> str:
        default_f = _HAND_FINGER_ORDER[hand][min(pos, 4)]
        return PianoDecisionEngine._finger_role_hint(hand, default_f, pos, total, clef)

    @staticmethod
    def _pick_harmonious_fallback(
        base_midi: int,
        pitch_criteria: dict[str, str],
        used_midis: set[int],
        prefer_up: bool = True,
    ) -> int:
        """Choose the nearest consonant interval (fifth, third, octave) not yet used."""
        available = [note_name_to_midi(name) for name in pitch_criteria]
        avail_set = set(available)
        offsets = (
            (7, 4, 3, 12, 5, 9, 2, -5, -4, -3, -7)
            if prefer_up
            else (-7, -4, -3, -12, -5, 4, 3, 7, 5, 9, 2)
        )
        for offset in offsets:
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
        self,
        planned: list[dict[str, Any]],
        lh_action: str,
        rh_action: str,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        lh_rolled = False
        rh_rolled = False

        lh_has_new = any(n["hand"] == "LH" for n in planned)
        rh_has_new = any(n["hand"] == "RH" for n in planned)
        over_hands: list[str] = []
        if lh_has_new and lh_action != "chord_roll" and self._hand_span_semitones("LH", planned) > 12:
            over_hands.append("LH")
        if rh_has_new and rh_action != "chord_roll" and self._hand_span_semitones("RH", planned) > 12:
            over_hands.append("RH")
        if not over_hands:
            return planned, lh_rolled, rh_rolled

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
                used_other = {n["finger"] for n in planned if n["hand"] == other} | {
                    n.finger
                    for n in self._planned_active_notes
                    if n.hand == other and not n.sustained_by_pedal
                }
                avail_other = [f for f in (1, 2, 3, 4, 5) if f not in used_other]
                if avail_other:
                    target["hand"] = other
                    target["finger"] = min(avail_other)
            elif choice == "roll":
                if hand == "LH":
                    lh_rolled = True
                else:
                    rh_rolled = True
                for note_item in hand_new_notes:
                    if "rolled" not in note_item["articulation"]:
                        note_item["articulation"] = f"{note_item['articulation']}+rolled"

        self._align_pitches_anatomically(planned)
        return planned, lh_rolled, rh_rolled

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
        new_hand_fingers = {(n["hand"], n["finger"]) for n in planned}
        self._planned_active_notes = [
            n
            for n in self._planned_active_notes
            if n.midi not in new_midis
            and (n.sustained_by_pedal or (n.hand, n.finger) not in new_hand_fingers)
        ]

        newly_struck: list[ActiveNote] = []
        for hand in ("LH", "RH"):
            hand_items = sorted(
                (n for n in planned if n["hand"] == hand),
                key=lambda item: item["midi"],
            )
            if not hand_items:
                continue

            for item in hand_items:
                active = ActiveNote(
                    midi=item["midi"],
                    note_name=item["note_name"],
                    hand=hand,
                    finger=int(item["finger"]),
                    duration_beats=item["duration_beats"],
                    remaining_beats=item["duration_beats"],
                    velocity=item["velocity"],
                    articulation=item["articulation"],
                    tied=False,
                    sustained_by_pedal=False,
                    onset_offset_sec=0.0,
                )
                self._planned_active_notes.append(active)
                newly_struck.append(active)
                self._planned_recent_notes.append(active.note_name)

        self._planned_recent_notes = self._planned_recent_notes[-16:]
        return newly_struck

    @staticmethod
    def _apply_roll_stagger_and_build_frames(
        newly_struck: list[ActiveNote],
        pre_existing: list[ActiveNote],
        lh_rolled: bool,
        rh_rolled: bool,
        step_beats: float,
        bpm: int,
    ) -> list[tuple[float, list[ActiveNote]]]:
        beat_sec = 60.0 / max(20, bpm)
        step_sec = max(0.05, float(step_beats) * beat_sec)
        cap_max = step_sec * 0.75

        for hand, is_rolled in (("LH", lh_rolled), ("RH", rh_rolled)):
            if not is_rolled:
                continue
            hand_notes = sorted(
                (n for n in newly_struck if n.hand == hand),
                key=lambda n: n.midi,
            )
            if len(hand_notes) < 2:
                continue
            raw_max = (len(hand_notes) - 1) * _ROLL_STAGGER_SEC
            dt = (
                _ROLL_STAGGER_SEC
                if raw_max <= cap_max
                else (cap_max / max(1, len(hand_notes) - 1))
            )
            for idx, note in enumerate(hand_notes):
                note.onset_offset_sec = round(idx * dt, 4)
                if "rolled" not in note.articulation:
                    note.articulation = f"{note.articulation}+rolled"

        if not any(n.onset_offset_sec > 0.0 for n in newly_struck):
            return []

        offsets = sorted({round(n.onset_offset_sec, 4) for n in newly_struck})
        frames: list[tuple[float, list[ActiveNote]]] = []
        for t in offsets:
            frame_notes = [replace(n) for n in pre_existing]
            frame_notes.extend(
                replace(n)
                for n in newly_struck
                if round(n.onset_offset_sec, 4) <= t
            )
            frames.append((t, frame_notes))
        return frames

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
        beat_zero = round((self._planned_beat - 1.0) + elapsed_beats, 6)
        self._planned_measure += int(beat_zero // beats_per_measure)
        self._planned_beat = round((beat_zero % beats_per_measure) + 1.0, 4)

        next_active: list[ActiveNote] = []
        for note in self._planned_active_notes:
            if note.sustained_by_pedal:
                if self._planned_pedals.sustain:
                    next_active.append(note)
                continue

            note.remaining_beats = round(max(0.0, note.remaining_beats - elapsed_beats), 6)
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
                    sub_idx, sub_label = format_beat_subdivision(event.beat)
                    self._live_subdivision_index = getattr(event, "subdivision_index", sub_idx)
                    self._live_subdivision_label = getattr(event, "subdivision_label", sub_label)
                    self._live_lh_technique = event.lh_technique
                    self._live_rh_technique = event.rh_technique
                    initial_notes = (
                        event.roll_frames[0][1]
                        if event.roll_frames
                        else event.active_notes_on_strike
                    )
                    self._live_active_notes = [replace(n) for n in initial_notes]
                    self._live_pedals = PedalState(
                        sustain=event.pedals.sustain,
                        soft=event.pedals.soft,
                    )
                    self._live_lh_free_fingers = event.lh_free_on_strike
                    self._live_rh_free_fingers = event.rh_free_on_strike

                beat_sec = 60.0 / max(20, event.bpm)
                step_sec = max(0.0, float(event.step_beats)) * beat_sec
                event_start = time.monotonic()

                if self._audio is not None and event.newly_struck:
                    self._audio.play_notes(event.newly_struck, event.bpm, event.pedals)

                if event.roll_frames:
                    for frame_idx, (delay_sec, frame_notes) in enumerate(event.roll_frames):
                        if frame_idx > 0:
                            target_time = event_start + min(step_sec, max(0.0, delay_sec))
                            self._sleep_until(target_time)
                            with self._live_lock:
                                self._live_active_notes = [replace(n) for n in frame_notes]
                        self._emit_state()
                    self._sleep_until(event_start + step_sec)
                else:
                    self._emit_state()
                    self._sleep_until(event_start + step_sec)

                with self._live_lock:
                    self._live_status = "playing"
                    self._live_current_stage = "Polyphonic Release"
                    self._live_measure = event.next_measure
                    self._live_beat = event.next_beat
                    next_sub_idx, next_sub_label = format_beat_subdivision(event.next_beat)
                    self._live_subdivision_index = next_sub_idx
                    self._live_subdivision_label = next_sub_label
                    self._live_active_notes = [
                        replace(n) for n in event.active_notes_after_release
                    ]
                    self._live_lh_free_fingers = event.lh_free_after_release
                    self._live_rh_free_fingers = event.rh_free_after_release
                    self._live_lh_technique = (
                        "holding"
                        if any(
                            n.hand == "LH" and not n.sustained_by_pedal
                            for n in event.active_notes_after_release
                        )
                        else "idle"
                    )
                    self._live_rh_technique = (
                        "holding"
                        if any(
                            n.hand == "RH" and not n.sustained_by_pedal
                            for n in event.active_notes_after_release
                        )
                        else "idle"
                    )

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
