"""Human Pianist Decision Tree engine with true top-down sequential descent and producer-consumer playback queue."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
import queue
import random
import threading
import time
from typing import Any

from piano_demo.abc_notation import (
    duration_beats_to_abc_units,
    format_candidate_abc_snippet,
    note_name_to_abc,
    render_abc_score,
)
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
    "two_eighths": "Two eighth notes (1 and &)",
    "dotted_eighth_sixteenth": "Dotted eighth and sixteenth note (1 and a)",
    "eighth_two_sixteenths": "Eighth and two sixteenth notes (1, &, a)",
    "two_sixteenths_eighth": "Two sixteenth notes and eighth note (1, e, &)",
    "four_sixteenths": "Four sixteenth notes (1, e, &, a)",
    "quarter_on_1": "Single strike on the beat (1)",
    "syncopated_offbeat": "Off-beat sixteenth notes (e and a)",
    "hold_or_rest": "Hold existing notes or rest on this beat",
}

_DURATION_BEATS: dict[str, float] = {
    "sixteenth": 0.25,
    "eighth": 0.5,
    "dotted_eighth": 0.75,
    "quarter": 1.0,
    "half": 2.0,
    "whole": 4.0,
}

_DURATION_NAME_BY_BEATS: dict[float, str] = {
    val: key for key, val in _DURATION_BEATS.items()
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

_HAND_NAMES: dict[str, str] = {
    "LH": "left",
    "RH": "right",
}

_FINGER_NAMES: dict[int, str] = {
    1: "thumb",
    2: "index finger",
    3: "middle finger",
    4: "ring finger",
    5: "pinky finger",
}

_KEY_SIGNATURE_CRITERIA: dict[str, str] = {
    "C major": "C major",
    "G major": "G major",
    "D major": "D major",
    "A major": "A major",
    "E major": "E major",
    "B major": "B major",
    "F# major": "F# major",
    "Db major": "Db major",
    "Ab major": "Ab major",
    "Eb major": "Eb major",
    "Bb major": "Bb major",
    "F major": "F major",
    "A minor": "A minor",
    "E minor": "E minor",
    "B minor": "B minor",
    "F# minor": "F# minor",
    "C# minor": "C# minor",
    "G# minor": "G# minor",
    "Eb minor": "Eb minor",
    "Bb minor": "Bb minor",
    "F minor": "F minor",
    "C minor": "C minor",
    "G minor": "G minor",
    "D minor": "D minor",
}

_LH_FINGER_PRESETS: list[tuple[str, tuple[int, ...], str]] = [
    ("f5_f3_f1", (5, 3, 1), "Left pinky finger, middle finger, and thumb (5-3-1)"),
    ("f5_f1", (5, 1), "Left pinky finger and thumb (5-1)"),
    ("f5_f3_f2_f1", (5, 3, 2, 1), "Left pinky, middle, index finger, and thumb (5-3-2-1)"),
    ("f5_f2_f1", (5, 2, 1), "Left pinky finger, index finger, and thumb (5-2-1)"),
    ("f4_f2", (4, 2), "Left ring finger and index finger (4-2)"),
    ("f3_f1", (3, 1), "Left middle finger and thumb (3-1)"),
    ("f5", (5,), "Left pinky finger (5)"),
    ("f4", (4,), "Left ring finger (4)"),
    ("f3", (3,), "Left middle finger (3)"),
    ("f2", (2,), "Left index finger (2)"),
    ("f1", (1,), "Left thumb (1)"),
]

_RH_FINGER_PRESETS: list[tuple[str, tuple[int, ...], str]] = [
    ("f1_f3_f5", (1, 3, 5), "Right thumb, middle finger, and pinky finger (1-3-5)"),
    ("f1_f5", (1, 5), "Right thumb and pinky finger (1-5)"),
    ("f1_f2_f3_f5", (1, 2, 3, 5), "Right thumb, index, middle, and pinky finger (1-2-3-5)"),
    ("f1_f2_f4", (1, 2, 4), "Right thumb, index finger, and ring finger (1-2-4)"),
    ("f2_f4", (2, 4), "Right index finger and ring finger (2-4)"),
    ("f1_f3", (1, 3), "Right thumb and middle finger (1-3)"),
    ("f1", (1,), "Right thumb (1)"),
    ("f2", (2,), "Right index finger (2)"),
    ("f3", (3,), "Right middle finger (3)"),
    ("f4", (4,), "Right ring finger (4)"),
    ("f5", (5,), "Right pinky finger (5)"),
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
    "legato": "Legato",
    "non_legato": "Non-legato",
    "staccato": "Staccato",
    "tenuto": "Tenuto",
    "accent": "Accent",
}

_DYNAMIC_CRITERIA: dict[str, str] = {
    "pp": "Pianissimo (pp)",
    "p": "Piano (p)",
    "mp": "Mezzo-piano (mp)",
    "mf": "Mezzo-forte (mf)",
    "f": "Forte (f)",
    "ff": "Fortissimo (ff)",
}

_BASS_PITCH_CRITERIA: dict[str, str] = {
    "C2": "Note C2",
    "D2": "Note D2",
    "E2": "Note E2",
    "F2": "Note F2",
    "G2": "Note G2",
    "A2": "Note A2",
    "Bb2": "Note Bb2",
    "B2": "Note B2",
    "C3": "Note C3",
    "D3": "Note D3",
    "Eb3": "Note Eb3",
    "E3": "Note E3",
    "F3": "Note F3",
    "F#3": "Note F#3",
    "G3": "Note G3",
    "Ab3": "Note Ab3",
    "A3": "Note A3",
    "Bb3": "Note Bb3",
    "B3": "Note B3",
    "C4": "Note C4",
}

_TREBLE_PITCH_CRITERIA: dict[str, str] = {
    "C4": "Note C4",
    "D4": "Note D4",
    "Eb4": "Note Eb4",
    "E4": "Note E4",
    "F4": "Note F4",
    "F#4": "Note F#4",
    "G4": "Note G4",
    "Ab4": "Note Ab4",
    "A4": "Note A4",
    "Bb4": "Note Bb4",
    "B4": "Note B4",
    "C5": "Note C5",
    "D5": "Note D5",
    "Eb5": "Note Eb5",
    "E5": "Note E5",
    "F5": "Note F5",
    "F#5": "Note F#5",
    "G5": "Note G5",
    "A5": "Note A5",
    "C6": "Note C6",
}

# Backward-compatible aliases
_LH_PITCH_CRITERIA = _BASS_PITCH_CRITERIA
_RH_PITCH_CRITERIA = _TREBLE_PITCH_CRITERIA

_NAV_CRITERIA: dict[str, str] = {
    "next_beat": "Continue to the next beat",
    "repeat_motif": "Repeat or vary the motif",
    "cadence_approach": "Move toward a cadence",
    "contrast_register": "Change register or dynamic",
}

_DONE_CRITERIA: dict[str, str] = {
    "true": "Yes, the composition is complete.",
    "false": "No, the composition should continue.",
}

_SUPERPOSITION_GOOD_CRITERIA: dict[str, str] = {
    "true": "Yes, it sounds good and makes sense for this composition.",
    "false": "No, it does not fit this composition.",
}

_SUPERPOSITION_SOUND_GOOD_CRITERIA: dict[str, str] = {
    "yes": "Yes",
    "yes_with_resolution": "Yes, with resolution",
    "no": "No",
}

_SUPERPOSITION_MAKES_SENSE_CRITERIA: dict[str, str] = {
    "true": "Yes",
    "false": "No",
}

_SUPERPOSITION_TOO_REPETITIVE_CRITERIA: dict[str, str] = {
    "true": "Yes, it is too repetitive.",
    "false": "No, it is not too repetitive.",
}

_FINGER_PLAY_CRITERIA: dict[str, str] = {
    "true": "Yes",
    "false": "No",
}

_HAND_ACTION_CRITERIA: dict[str, str] = {
    "chord_block": "Play fingers simultaneously as a block chord",
    "chord_roll": "Play fingers as a staggered roll or arpeggio",
}

_NOTE_COUNT_LABELS: dict[int, str] = {
    1: "One note",
    2: "Two notes",
    3: "Three notes",
    4: "Four notes",
    5: "Five notes",
    6: "Six notes",
    7: "Seven notes",
    8: "Eight notes",
    9: "Nine notes",
    10: "Ten notes",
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

        raw_prebuffer = getattr(self._config, "prebuffer_events", 8)
        self._prebuffer_events = max(1, int(8 if raw_prebuffer is None else raw_prebuffer))
        raw_maxsize = getattr(self._config, "queue_maxsize", 32)
        self._queue_maxsize = max(
            self._prebuffer_events,
            int(32 if raw_maxsize is None else raw_maxsize),
        )
        self._effective_prebuffer_target = self._prebuffer_events

        raw_max_beats = getattr(self._config, "composition_context_max_beats", 64)
        self._composition_context_max_beats = max(
            4, int(64 if raw_max_beats is None else raw_max_beats)
        )
        raw_max_chars = getattr(self._config, "composition_context_max_chars", 12000)
        self._composition_context_max_chars = max(
            512, int(12000 if raw_max_chars is None else raw_max_chars)
        )
        raw_candidates = getattr(self._config, "superposition_candidates", 3)
        self._superposition_candidates = max(
            1, min(5, int(3 if raw_candidates is None else raw_candidates))
        )
        raw_max_retries = getattr(self._config, "superposition_max_retries", 2)
        self._superposition_max_retries = max(
            0, min(5, int(2 if raw_max_retries is None else raw_max_retries))
        )
        raw_max_tension = getattr(self._config, "max_tension_beats", 2)
        self._max_tension_beats = max(
            1, min(8, int(2 if raw_max_tension is None else raw_max_tension))
        )
        raw_temp = getattr(self._config, "sampling_temperature", 0.0)
        self._sampling_temperature = max(
            0.0, min(2.0, float(0.0 if raw_temp is None else raw_temp))
        )
        raw_top_p = getattr(self._config, "sampling_top_p", 0.92)
        self._sampling_top_p = max(
            0.1, min(1.0, float(0.92 if raw_top_p is None else raw_top_p))
        )
        self._rng = random.Random()

        self._event_queue: queue.Queue[ScheduledEvent] = queue.Queue(
            maxsize=self._queue_maxsize
        )
        self._producer_done = threading.Event()
        self._producer_error: str | None = None
        self._setup_synced = False

        # Planned state (mutated exclusively by the producer thread)
        self._planned_key_signature = "C major"
        self._planned_time_signature = "4/4"
        self._planned_bpm = 0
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
        self._planned_composition_history: list[dict[str, Any]] = []
        self._planned_abc_ticks: list[dict[str, Any]] = []
        self._planned_superposition_score: float = 0.0
        self._planned_unresolved_tension_beats: int = 0
        self._planned_tension_origin: str = ""
        self._planned_superposition_retries: int = 0
        self._planned_sound_good_verdict: str = ""
        self._planned_navigation = "next_beat"
        self._planned_last_was_rest = False
        self._planned_last_lh_action = "idle"
        self._planned_last_rh_action = "idle"
        self._planned_last_lh_rhythm = "idle"
        self._planned_last_rh_rhythm = "idle"
        self._step_id = 0
        self._event_index = 0

        # Live playback state (protected by _live_lock, emitted by consumer / lifecycle)
        self._live_status = "idle"
        self._live_key_signature = "C major"
        self._live_time_signature = "4/4"
        self._live_bpm = 0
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
        self._live_superposition_score = 0.0
        self._live_composition_beats_count = 0
        self._live_unresolved_tension_beats = 0
        self._live_superposition_retries = 0
        self._live_sound_good_verdict = ""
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
        self._planned_bpm = 0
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
        self._planned_composition_history = []
        with self._live_lock:
            self._planned_abc_ticks = []
        self._planned_superposition_score = 0.0
        self._planned_unresolved_tension_beats = 0
        self._planned_tension_origin = ""
        self._planned_superposition_retries = 0
        self._planned_sound_good_verdict = ""
        self._planned_navigation = "next_beat"
        self._planned_last_was_rest = False
        self._planned_last_lh_action = "idle"
        self._planned_last_rh_action = "idle"
        self._planned_last_lh_rhythm = "idle"
        self._planned_last_rh_rhythm = "idle"
        self._step_id = 0
        self._event_index = 0

        with self._live_lock:
            self._live_key_signature = "C major"
            self._live_time_signature = "4/4"
            self._live_bpm = 0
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
            self._live_superposition_score = 0.0
            self._live_composition_beats_count = 0
            self._live_unresolved_tension_beats = 0
            self._live_superposition_retries = 0
            self._live_sound_good_verdict = ""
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
                superposition_score=self._live_superposition_score,
                composition_beats_count=self._live_composition_beats_count,
                unresolved_tension_beats=self._live_unresolved_tension_beats,
                superposition_retries=self._live_superposition_retries,
                sound_good_verdict=self._live_sound_good_verdict,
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

    @staticmethod
    def _format_slot_events_summary(
        beat_num: int,
        slot_indices: list[int],
        planned_by_slot: dict[int, list[dict[str, Any]]],
    ) -> list[str]:
        events: list[str] = []
        for s in slot_indices:
            slot_label = f"{beat_num}{_SUBDIVISION_NAMES[s]}"
            slot_notes = planned_by_slot.get(s, [])
            if not slot_notes:
                continue
            parts: list[str] = []
            for hand in ("LH", "RH"):
                hand_notes = [n for n in slot_notes if n["hand"] == hand]
                if not hand_notes:
                    continue
                tokens = []
                for n in hand_notes:
                    dur_val = float(n.get("duration_beats", 0.25))
                    dur_name = _DURATION_NAME_BY_BEATS.get(dur_val, f"{dur_val:g}b")
                    tokens.append(f"{n['note_name']}/f{n['finger']}:{dur_name}")
                parts.append(f"{hand}({','.join(tokens)})")
            if parts:
                events.append(f"{slot_label}: {' '.join(parts)}")
        if not events:
            events.append(f"{beat_num}: hold_or_rest")
        return events

    def _append_composition_history_beat(
        self,
        measure: int,
        beat_num: int,
        slot_indices: list[int],
        planned_by_slot: dict[int, list[dict[str, Any]]],
        lh_rhythm: str,
        rh_rhythm: str,
    ) -> dict[str, Any]:
        events = self._format_slot_events_summary(beat_num, slot_indices, planned_by_slot)
        summary = (
            f"M{measure}B{beat_num} [LH:{lh_rhythm}, RH:{rh_rhythm}]: "
            + "; ".join(events)
        )
        entry: dict[str, Any] = {
            "measure": measure,
            "beat": beat_num,
            "lh_rhythm": lh_rhythm,
            "rh_rhythm": rh_rhythm,
            "events": events,
            "summary": summary,
            "superposition_retries": self._planned_superposition_retries,
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "sound_good_verdict": self._planned_sound_good_verdict,
        }
        self._planned_composition_history.append(entry)
        return entry

    def _append_composition_history_tick(
        self,
        measure: int,
        beat_num: int,
        sub_label: str,
        newly_struck: list[ActiveNote],
        lh_technique: str,
        rh_technique: str,
    ) -> dict[str, Any]:
        """Record a committed 16th-note tick, aggregating into beat buckets for context capping."""
        parts: list[str] = []
        for hand in ("LH", "RH"):
            hand_notes = [n for n in newly_struck if n.hand == hand]
            if not hand_notes:
                continue
            tokens = []
            for n in hand_notes:
                dur_val = float(n.duration_beats)
                dur_name = _DURATION_NAME_BY_BEATS.get(dur_val, f"{dur_val:g}b")
                tokens.append(f"{n.note_name}/f{n.finger}:{dur_name}")
            parts.append(f"{hand}({','.join(tokens)})")

        tick_event = f"{sub_label}: {' '.join(parts)}" if parts else ""
        placeholder_rest = f"{beat_num}: hold_or_rest"

        existing: dict[str, Any] | None = None
        if self._planned_composition_history:
            last = self._planned_composition_history[-1]
            if last.get("measure") == measure and last.get("beat") == beat_num:
                existing = last

        if existing is not None:
            if tick_event:
                events = [e for e in existing["events"] if e != placeholder_rest]
                events.append(tick_event)
                existing["events"] = events
                if lh_technique not in ("rest", "holding"):
                    existing["lh_rhythm"] = lh_technique
                if rh_technique not in ("rest", "holding"):
                    existing["rh_rhythm"] = rh_technique
                existing["summary"] = (
                    f"M{measure}B{beat_num} "
                    f"[LH:{existing['lh_rhythm']}, RH:{existing['rh_rhythm']}]: "
                    + "; ".join(events)
                )
                existing["superposition_retries"] = self._planned_superposition_retries
                existing["unresolved_tension_beats"] = self._planned_unresolved_tension_beats
                existing["sound_good_verdict"] = self._planned_sound_good_verdict
            return existing

        events_new = [tick_event] if tick_event else [placeholder_rest]
        entry: dict[str, Any] = {
            "measure": measure,
            "beat": beat_num,
            "lh_rhythm": lh_technique,
            "rh_rhythm": rh_technique,
            "events": events_new,
            "summary": (
                f"M{measure}B{beat_num} [LH:{lh_technique}, RH:{rh_technique}]: "
                + "; ".join(events_new)
            ),
            "superposition_retries": self._planned_superposition_retries,
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "sound_good_verdict": self._planned_sound_good_verdict,
        }
        self._planned_composition_history.append(entry)
        return entry

    def _make_tick_state(
        self,
        tick_decisions: list[dict[str, Any]],
        rejected_attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build state dict for a sequential decision with snapshots of tick & retry history."""
        state = self._planned_state_context()
        state["current_tick_decisions"] = [dict(d) for d in tick_decisions]
        if rejected_attempts is not None:
            state["rejected_attempts"] = list(rejected_attempts)
        return state

    def _abc_header_dict(self) -> dict[str, Any]:
        return {
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "rh_clef": self._planned_rh_clef,
            "lh_clef": self._planned_lh_clef,
            "musical_style": self._planned_musical_style,
        }

    def get_abc_score(self) -> str:
        """Return the full standard ABC 2.1 score of all committed ticks so far."""
        with self._live_lock:
            ticks = [dict(t) for t in self._planned_abc_ticks]
            header = self._abc_header_dict()
        total_ticks = len(ticks)
        result = render_abc_score(
            header,
            ticks,
            max_beats=max(64, (total_ticks + 3) // 4 + 4),
            max_chars=max(12000, total_ticks * 128 + 2048),
        )
        return str(result["abc"])

    def _get_capped_composition_context(self) -> dict[str, Any]:
        max_beats = max(4, int(self._composition_context_max_beats))
        max_chars = max(512, int(self._composition_context_max_chars))

        if self._planned_abc_ticks or not self._planned_composition_history:
            abc_res = render_abc_score(
                self._abc_header_dict(),
                self._planned_abc_ticks,
                max_beats=max_beats,
                max_chars=max_chars,
            )
            return {
                "abc": abc_res["abc"],
                "total_ticks": abc_res["total_ticks"],
                "included_ticks": abc_res["included_ticks"],
                "total_beats": abc_res["total_beats"],
                "truncated": abc_res["truncated"],
                "max_beats": max_beats,
                "max_chars": max_chars,
            }

        history = list(self._planned_composition_history)
        total_beats = len(history)
        truncated = False

        if total_beats > max_beats:
            anchor_count = 4 if max_beats > 4 else 2
            recent_count = max_beats - anchor_count
            selected = history[:anchor_count] + history[-recent_count:]
            truncated = True
        else:
            selected = history

        def _build_payload(
            items: list[dict[str, Any]], is_trunc: bool
        ) -> dict[str, Any]:
            return {
                "total_beats_recorded": total_beats,
                "included_beats_count": len(items),
                "truncated": is_trunc,
                "max_beats": max_beats,
                "max_chars": max_chars,
                "beats": [
                    {
                        "measure": b["measure"],
                        "beat": b["beat"],
                        "lh_rhythm": b["lh_rhythm"],
                        "rh_rhythm": b["rh_rhythm"],
                        "events": list(b["events"]),
                    }
                    for b in items
                ],
                "timeline": " | ".join(
                    b.get(
                        "summary",
                        f"M{b['measure']}B{b['beat']} [LH:{b['lh_rhythm']}, RH:{b['rh_rhythm']}]: "
                        + "; ".join(b.get("events", [])),
                    )
                    for b in items
                ),
            }

        payload = _build_payload(selected, truncated)
        anchor_keep = min(4 if max_beats > 4 else 2, len(selected))
        while len(json.dumps(payload)) > max_chars and len(selected) > 1:
            truncated = True
            if len(selected) > anchor_keep + 1:
                selected.pop(anchor_keep)
            else:
                selected.pop(0)
                anchor_keep = max(0, anchor_keep - 1)
            payload = _build_payload(selected, truncated)

        if len(json.dumps(payload)) > max_chars:
            payload["truncated"] = True
            payload["beats"] = []
            payload["included_beats_count"] = 0
            overhead = len(json.dumps({**payload, "timeline": ""}))
            avail = max(0, max_chars - overhead - 4)
            payload["timeline"] = payload["timeline"][:avail]

        return payload

    def _planned_state_context(self) -> dict[str, Any]:
        sub_idx, sub_label = format_beat_subdivision(self._planned_beat)
        comp_ctx = self._get_capped_composition_context()
        abc_score = str(comp_ctx.get("abc") or "").strip()
        timeline = str(comp_ctx.get("timeline") or "").strip()
        comp_played_so_far = abc_score or timeline or "Start of composition (no notes played yet)."
        ctx: dict[str, Any] = {
            "composition_played_so_far": comp_played_so_far,
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "musical_style": self._planned_musical_style,
            "lh_clef": self._planned_lh_clef,
            "rh_clef": self._planned_rh_clef,
            "opening_dynamic": self._planned_opening_dynamic,
            "pickup_measure": self._planned_pickup_measure,
            "measure": self._planned_measure,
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
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "composition_so_far": comp_ctx,
        }
        if self._planned_unresolved_tension_beats > 0:
            ctx["tension_origin"] = self._planned_tension_origin
        return ctx

    def _state_context(self) -> dict[str, Any]:
        return self._planned_state_context()

    def _ask(
        self,
        stage: str,
        questions: list[DecisionQuestion],
        detail_fn: Callable[[str, DecisionAnswer | None], str] | None = None,
        state_override: dict[str, Any] | None = None,
    ) -> dict[str, DecisionAnswer]:
        self._check_stopped()
        state_payload = (
            state_override if state_override is not None else self._state_context()
        )
        try:
            response = self._client.decide(
                state_payload,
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

    def _select_choice(
        self,
        answers: dict[str, DecisionAnswer],
        key: str,
        valid_options: dict[str, Any] | list[str] | tuple[str, ...],
        default: str | None = None,
    ) -> str:
        if self._sampling_temperature <= 0.0:
            return self._pick_choice(answers, key, valid_options, default)

        ans = answers.get(key)
        if ans is None or ans.refusal:
            return self._pick_choice(answers, key, valid_options, default)

        probs = ans.probabilities or {}
        valid_items = [
            (opt, float(probs.get(opt, 0.0)))
            for opt in valid_options
            if float(probs.get(opt, 0.0)) > 0.0
        ]
        if len(valid_items) <= 1:
            return self._pick_choice(answers, key, valid_options, default)

        valid_items.sort(key=lambda item: item[1], reverse=True)
        total_raw = sum(p for _, p in valid_items)
        if total_raw <= 0.0:
            return self._pick_choice(answers, key, valid_options, default)

        norm_items = [(opt, p / total_raw) for opt, p in valid_items]
        nucleus: list[tuple[str, float]] = []
        cum_p = 0.0
        for opt, p in norm_items:
            nucleus.append((opt, p))
            cum_p += p
            if cum_p >= self._sampling_top_p:
                break

        if len(nucleus) == 1:
            return nucleus[0][0]

        inv_temp = 1.0 / max(1e-6, self._sampling_temperature)
        scaled = [(opt, p ** inv_temp) for opt, p in nucleus]
        total_scaled = sum(w for _, w in scaled)
        if total_scaled <= 0.0:
            return nucleus[0][0]

        r = self._rng.random() * total_scaled
        acc = 0.0
        for opt, w in scaled:
            acc += w
            if r <= acc:
                return opt
        return scaled[-1][0]

    def _select_finger_play(
        self,
        ans: DecisionAnswer | None,
    ) -> tuple[bool, float]:
        if ans is None or ans.refusal or ans.noul is None:
            return False, 0.0
        prob = max(0.0, min(1.0, float(ans.noul)))
        if self._sampling_temperature <= 0.0:
            return prob >= 0.5, prob
        return (prob > 0.0 and self._rng.random() < prob), prob

    def _select_hand_fingers(
        self,
        hand: str,
        free_fingers: list[int],
        hand_rhythm: str,
        finger_plays: dict[int, bool],
        finger_probs: dict[int, float],
    ) -> list[int]:
        if hand_rhythm == "hold_or_rest" or not free_fingers:
            return []

        direct = [f for f in free_fingers if finger_plays.get(f, False)]
        if direct:
            return direct

        total_expected = sum(finger_probs.get(f, 0.0) for f in free_fingers)
        expected = max(1, min(len(free_fingers), int(round(total_expected))))
        order_rank = {f: idx for idx, f in enumerate(_HAND_FINGER_ORDER[hand])}

        if self._sampling_temperature <= 0.0:
            ranked = sorted(
                free_fingers,
                key=lambda f: (-finger_probs.get(f, 0.0), order_rank.get(f, 99)),
            )
            picked = ranked[:expected]
            return sorted(picked, key=lambda f: order_rank.get(f, 99))

        inv_temp = 1.0 / max(1e-6, self._sampling_temperature)
        pool = list(free_fingers)
        picked = []
        for _ in range(expected):
            if not pool:
                break
            weights = [max(0.0, finger_probs.get(f, 0.0)) ** inv_temp for f in pool]
            total_w = sum(weights)
            if total_w <= 0.0:
                chosen_f = pool.pop(0)
            else:
                r = self._rng.random() * total_w
                acc = 0.0
                chosen_idx = len(pool) - 1
                for idx, w in enumerate(weights):
                    acc += w
                    if r <= acc:
                        chosen_idx = idx
                        break
                chosen_f = pool.pop(chosen_idx)
            picked.append(chosen_f)
        return sorted(picked, key=lambda f: order_rank.get(f, 99))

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
            while not self._stop_event.is_set():
                self._check_stopped()
                if max_steps is not None and steps_done >= max_steps:
                    break

                events_emitted, should_finish = self._plan_single_16th_tick()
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
                    superposition_score=self._planned_superposition_score,
                    composition_beats_count=len(self._planned_composition_history),
                    unresolved_tension_beats=self._planned_unresolved_tension_beats,
                    superposition_retries=self._planned_superposition_retries,
                    sound_good_verdict=self._planned_sound_good_verdict,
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
        setup_questions = [
            DecisionQuestion(
                key="key_signature",
                qtype="choice",
                instructions="What key should this musical composition use?",
                criteria=dict(_KEY_SIGNATURE_CRITERIA),
            ),
            DecisionQuestion(
                key="musical_style",
                qtype="choice",
                instructions="What musical style should this musical composition use?",
                criteria={
                    "classical_lyrical": "Classical lyrical",
                    "romantic_expressive": "Romantic expressive",
                    "jazz_voicing": "Jazz voicing",
                    "minimalist_pulse": "Minimalist pulse",
                },
            ),
            DecisionQuestion(
                key="time_signature",
                qtype="choice",
                instructions="What time signature should this musical composition use?",
                criteria={
                    "4/4": "4/4 time",
                    "3/4": "3/4 time",
                    "6/8": "6/8 time",
                    "2/4": "2/4 time",
                },
            ),
            DecisionQuestion(
                key="tempo_bpm",
                qtype="choice",
                instructions="What tempo in BPM should this musical composition use?",
                criteria={
                    "72": "72 BPM",
                    "96": "96 BPM",
                    "108": "108 BPM",
                    "124": "124 BPM",
                },
            ),
            DecisionQuestion(
                key="rh_clef",
                qtype="choice",
                instructions="What clef should the right hand use?",
                criteria={
                    "Treble": "Treble clef (C4-C6)",
                    "Bass": "Bass clef (C2-C4)",
                },
            ),
            DecisionQuestion(
                key="lh_clef",
                qtype="choice",
                instructions="What clef should the left hand use?",
                criteria={
                    "Bass": "Bass clef (C2-C4)",
                    "Treble": "Treble clef (C4-C6)",
                },
            ),
            DecisionQuestion(
                key="pickup_measure",
                qtype="choice",
                instructions="Should this musical composition start on beat 1 or a pickup measure?",
                criteria={
                    "beat_1": "Start on beat 1",
                    "pickup_anacrusis": "Start on a pickup measure",
                },
            ),
            DecisionQuestion(
                key="opening_dynamic",
                qtype="choice",
                instructions="What opening dynamic should this musical composition use?",
                criteria={
                    "p": "Piano (p)",
                    "mp": "Mezzo-piano (mp)",
                    "mf": "Mezzo-forte (mf)",
                    "f": "Forte (f)",
                },
            ),
        ]
        defaults = {
            "key_signature": "C major",
            "musical_style": "classical_lyrical",
            "time_signature": "4/4",
            "tempo_bpm": "96",
            "rh_clef": "Treble",
            "lh_clef": "Bass",
            "pickup_measure": "beat_1",
            "opening_dynamic": "mp",
        }
        setup_decisions_so_far: dict[str, Any] = {}

        for question in setup_questions:
            setup_state = self._planned_state_context()
            setup_state["setup_decisions_so_far"] = dict(setup_decisions_so_far)
            answers = self._ask("Setup", [question], state_override=setup_state)
            chosen = self._select_choice(
                answers, question.key, question.criteria, defaults[question.key]
            )
            setup_decisions_so_far[question.key] = chosen

            if question.key == "key_signature":
                self._planned_key_signature = chosen
            elif question.key == "musical_style":
                self._planned_musical_style = chosen
            elif question.key == "time_signature":
                self._planned_time_signature = chosen
            elif question.key == "tempo_bpm":
                try:
                    self._planned_bpm = max(20, int(chosen))
                except ValueError:
                    self._planned_bpm = 96
                setup_decisions_so_far[question.key] = self._planned_bpm
            elif question.key == "rh_clef":
                self._planned_rh_clef = chosen
            elif question.key == "lh_clef":
                self._planned_lh_clef = chosen
            elif question.key == "pickup_measure":
                self._planned_pickup_measure = chosen == "pickup_anacrusis"
                if self._planned_pickup_measure:
                    beats_per_measure = _TIME_SIG_BEATS.get(
                        self._planned_time_signature, 4.0
                    )
                    self._planned_measure = 0
                    self._planned_beat = float(beats_per_measure)
                else:
                    self._planned_measure = 1
                    self._planned_beat = 1.0
            elif question.key == "opening_dynamic":
                self._planned_opening_dynamic = chosen

    def _pitch_criteria_for_hand(self, hand: str) -> dict[str, str]:
        clef = self._planned_lh_clef if hand == "LH" else self._planned_rh_clef
        return _TREBLE_PITCH_CRITERIA if clef == "Treble" else _BASS_PITCH_CRITERIA

    @staticmethod
    def _valid_multi_finger_style_criteria() -> dict[str, str]:
        return {
            "chord_block": "Play fingers simultaneously as a block chord",
            "chord_roll": "Play fingers as a staggered roll or arpeggio",
            "independent_fingers": "Play fingers with independent durations",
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
                0, (triad_key, f"Three fingers ({'-'.join(map(str, f_triad))})")
            )

        if len(free_fingers) >= 2 and not any(
            len(self._parse_finger_combo(k)) >= 2 for k, _ in multi_items
        ):
            f_dyad = (free_fingers[0], free_fingers[-1])
            dyad_key = "_".join(f"f{f}" for f in f_dyad)
            multi_items.append(
                (dyad_key, f"Two fingers ({'-'.join(map(str, f_dyad))})")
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

        free_set = set(free_fingers)
        parsed = self._parse_finger_combo(raw_finger_choice)
        if not parsed or not set(parsed).issubset(free_set):
            fallback_key = self._pick_best_active_fingers(finger_ans, finger_criteria)
            parsed = self._parse_finger_combo(fallback_key)
            if not parsed:
                return []

        order_rank = {f: idx for idx, f in enumerate(_HAND_FINGER_ORDER[hand])}
        return sorted(parsed, key=lambda f: order_rank.get(f, 99))

    def _hand_has_held_notes(self, hand: str) -> bool:
        return any(
            n.hand == hand and not n.sustained_by_pedal
            for n in self._planned_active_notes
        )

    def _select_fallback_fingers(
        self,
        hand: str,
        free_fingers: list[int],
        finger_probs: dict[int, float],
    ) -> list[int]:
        """Select fingers via linearity-of-expectation when hand play=yes but all fingers fell below 0.5."""
        if not free_fingers:
            return []
        total_expected = sum(finger_probs.get(f, 0.0) for f in free_fingers)
        expected = max(1, min(len(free_fingers), int(round(total_expected))))
        order_rank = {f: idx for idx, f in enumerate(_HAND_FINGER_ORDER[hand])}

        if self._sampling_temperature <= 0.0:
            ranked = sorted(
                free_fingers,
                key=lambda f: (-finger_probs.get(f, 0.0), order_rank.get(f, 99)),
            )
            return sorted(ranked[:expected], key=lambda f: order_rank.get(f, 99))

        inv_temp = 1.0 / max(1e-6, self._sampling_temperature)
        pool = list(free_fingers)
        picked: list[int] = []
        for _ in range(expected):
            if not pool:
                break
            weights = [max(0.0, finger_probs.get(f, 0.0)) ** inv_temp for f in pool]
            total_w = sum(weights)
            if total_w <= 0.0:
                chosen_f = pool.pop(0)
            else:
                r = self._rng.random() * total_w
                acc = 0.0
                chosen_idx = len(pool) - 1
                for idx, w in enumerate(weights):
                    acc += w
                    if r <= acc:
                        chosen_idx = idx
                        break
                chosen_f = pool.pop(chosen_idx)
            picked.append(chosen_f)
        return sorted(picked, key=lambda f: order_rank.get(f, 99))

    def _ask_finger_pitch_and_duration(
        self,
        hand: str,
        finger: int,
        stage: str,
        tick_decisions: list[dict[str, Any]],
        used_midis: set[int],
        prefer_up: bool,
        rejected_attempts: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], DecisionAnswer | None, DecisionAnswer | None]:
        """Sequentially ask one finger's pitch then duration, updating tick_decisions after each."""
        h_low = hand.lower()
        human_finger = self._human_finger_name(hand, finger)
        pitch_criteria = self._pitch_criteria_for_hand(hand)

        pitch_q = DecisionQuestion(
            key=f"{h_low}_f{finger}_pitch",
            qtype="choice",
            instructions=(
                f"Given what has been played so far in this composition, "
                f"what note should the {human_finger} play next?"
            ),
            criteria=pitch_criteria,
        )
        pitch_answers = self._ask(
            stage,
            [pitch_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        pitch_ans = pitch_answers.get(pitch_q.key)
        pitch_name = self._select_choice(pitch_answers, pitch_q.key, pitch_criteria)
        midi = note_name_to_midi(pitch_name)
        if midi in used_midis:
            midi = self._pick_harmonious_fallback(
                midi, pitch_criteria, used_midis, prefer_up=prefer_up
            )
        pitch_name = midi_to_note_name(midi)
        used_midis.add(midi)

        abc_pitch = note_name_to_abc(pitch_name, self._planned_key_signature)

        tick_decisions.append(
            {
                "decision": pitch_q.key,
                "hand": hand,
                "finger": finger,
                "answer": pitch_name,
                "abc": abc_pitch,
                "midi": midi,
            }
        )

        dur_q = DecisionQuestion(
            key=f"{h_low}_f{finger}_duration",
            qtype="choice",
            instructions=(
                f"Given what has been played so far in this composition, "
                f"what duration should the {human_finger} hold?"
            ),
            criteria=dict(_DURATION_CRITERIA),
        )
        dur_answers = self._ask(
            stage,
            [dur_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        dur_ans = dur_answers.get(dur_q.key)
        dur_key = self._select_choice(dur_answers, dur_q.key, _DURATION_BEATS, "quarter")
        dur_beats = _DURATION_BEATS[dur_key]
        abc_units = duration_beats_to_abc_units(dur_beats)
        abc_event = abc_pitch if abc_units == 1 else f"{abc_pitch}{abc_units}"

        tick_decisions.append(
            {
                "decision": dur_q.key,
                "hand": hand,
                "finger": finger,
                "answer": dur_key,
                "duration_beats": dur_beats,
                "abc_units": abc_units,
                "abc": abc_event,
            }
        )

        note_item: dict[str, Any] = {
            "midi": midi,
            "note_name": pitch_name,
            "hand": hand,
            "finger": finger,
            "orig_hand": hand,
            "orig_finger": finger,
            "duration_beats": dur_beats,
            "velocity": _DYNAMIC_VELOCITY.get(self._planned_opening_dynamic, 72),
            "articulation": "legato",
        }
        return note_item, pitch_ans, dur_ans

    def _descend_hand_tick(
        self,
        hand: str,
        free_fingers: list[int],
        tick_measure: int,
        sub_label: str,
        tick_decisions: list[dict[str, Any]],
        used_midis: set[int],
        already_planned_notes: list[dict[str, Any]],
        finger_play_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        pitch_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        dur_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        action_ans_by_hand: dict[str, DecisionAnswer | None],
        rejected_attempts: list[dict[str, Any]],
        force_play: bool = False,
    ) -> dict[str, Any]:
        """Execute true top-down sequential descent for one hand on a single 16th-note tick."""
        stage = "Left Hand" if hand == "LH" else "Right Hand"
        hand_word = _HAND_NAMES.get(hand, hand.lower())
        h_low = hand.lower()

        if not free_fingers:
            if not force_play:
                tick_decisions.append(
                    {"decision": f"{h_low}_play", "hand": hand, "answer": "holding"}
                )
            return {
                "notes": [],
                "style": "holding",
                "span_rolled": False,
                "play_prob": -1.0,
            }

        if not force_play:
            play_q = DecisionQuestion(
                key=f"{h_low}_play",
                qtype="noul",
                instructions=(
                    f"Given what has been played so far in this composition, "
                    f"should the {hand_word} hand play any new notes on M{tick_measure} {sub_label}?"
                ),
                criteria=dict(_FINGER_PLAY_CRITERIA),
            )
            play_answers = self._ask(
                stage,
                [play_q],
                state_override=self._make_tick_state(tick_decisions, rejected_attempts),
            )
            wants_play, play_prob = self._select_finger_play(play_answers.get(play_q.key))
            tick_decisions.append(
                {
                    "decision": play_q.key,
                    "hand": hand,
                    "answer": "yes" if wants_play else "no",
                    "probability": round(play_prob, 4),
                }
            )
            if not wants_play:
                return {
                    "notes": [],
                    "style": "rest",
                    "span_rolled": False,
                    "play_prob": play_prob,
                }
        else:
            play_prob = 1.0

        hand_notes: list[dict[str, Any]] = []
        finger_probs: dict[int, float] = {}

        for finger in free_fingers:
            human_finger = self._human_finger_name(hand, finger)
            f_play_q = DecisionQuestion(
                key=f"{h_low}_f{finger}_play",
                qtype="noul",
                instructions=(
                    f"Given what has been played so far in this composition, "
                    f"should the {human_finger} play?"
                ),
                criteria=dict(_FINGER_PLAY_CRITERIA),
            )
            f_play_answers = self._ask(
                stage,
                [f_play_q],
                state_override=self._make_tick_state(tick_decisions, rejected_attempts),
            )
            f_ans = f_play_answers.get(f_play_q.key)
            finger_play_ans_by_hf[(hand, finger)] = f_ans
            f_plays, f_prob = self._select_finger_play(f_ans)
            finger_probs[finger] = f_prob
            tick_decisions.append(
                {
                    "decision": f_play_q.key,
                    "hand": hand,
                    "finger": finger,
                    "answer": "yes" if f_plays else "no",
                    "probability": round(f_prob, 4),
                }
            )
            if f_plays:
                note_item, p_ans, d_ans = self._ask_finger_pitch_and_duration(
                    hand=hand,
                    finger=finger,
                    stage=stage,
                    tick_decisions=tick_decisions,
                    used_midis=used_midis,
                    prefer_up=bool(hand_notes),
                    rejected_attempts=rejected_attempts,
                )
                pitch_ans_by_hf[(hand, finger)] = p_ans
                dur_ans_by_hf[(hand, finger)] = d_ans
                hand_notes.append(note_item)

        if not hand_notes:
            fallback_fingers = self._select_fallback_fingers(
                hand, free_fingers, finger_probs
            )
            for finger in fallback_fingers:
                note_item, p_ans, d_ans = self._ask_finger_pitch_and_duration(
                    hand=hand,
                    finger=finger,
                    stage=stage,
                    tick_decisions=tick_decisions,
                    used_midis=used_midis,
                    prefer_up=bool(hand_notes),
                    rejected_attempts=rejected_attempts,
                )
                pitch_ans_by_hf[(hand, finger)] = p_ans
                dur_ans_by_hf[(hand, finger)] = d_ans
                hand_notes.append(note_item)

        self._align_pitches_anatomically(hand_notes)

        hand_style = "single_note" if len(hand_notes) == 1 else "chord_block"
        span_rolled = False

        if len(hand_notes) >= 2:
            action_q = DecisionQuestion(
                key=f"{h_low}_action",
                qtype="choice",
                instructions=f"How should the {hand_word} hand play these notes?",
                criteria=dict(_HAND_ACTION_CRITERIA),
            )
            action_answers = self._ask(
                stage,
                [action_q],
                state_override=self._make_tick_state(tick_decisions, rejected_attempts),
            )
            action_ans_by_hand[hand] = action_answers.get(action_q.key)
            hand_style = self._select_choice(
                action_answers, action_q.key, _HAND_ACTION_CRITERIA, "chord_block"
            )
            tick_decisions.append(
                {"decision": action_q.key, "hand": hand, "answer": hand_style}
            )

            if hand_style == "chord_block" and self._hand_span_semitones(hand, hand_notes) > 12:
                other = "RH" if hand == "LH" else "LH"
                other_used = {
                    int(n["finger"]) for n in already_planned_notes if n["hand"] == other
                } | {
                    n.finger
                    for n in self._planned_active_notes
                    if n.hand == other and not n.sustained_by_pedal
                }
                avail_other = [f for f in (1, 2, 3, 4, 5) if f not in other_used]
                span_criteria: dict[str, str] = {
                    "roll": f"Roll the {hand_word}-hand chord",
                }
                if avail_other:
                    span_criteria["borrow_other_hand"] = (
                        "Play the inner note with the other hand"
                    )
                span_q = DecisionQuestion(
                    key="hand_span_adaptation",
                    qtype="choice",
                    instructions=f"How should the {hand_word} hand play this wide chord?",
                    criteria=span_criteria,
                )
                span_answers = self._ask(
                    "Hand-Span Check",
                    [span_q],
                    state_override=self._make_tick_state(
                        tick_decisions, rejected_attempts
                    ),
                )
                span_choice = self._pick_choice(
                    span_answers, "hand_span_adaptation", span_criteria, "roll"
                )
                if span_choice == "borrow_other_hand" and avail_other:
                    target = (
                        max(hand_notes, key=lambda n: n["midi"])
                        if hand == "LH"
                        else min(hand_notes, key=lambda n: n["midi"])
                    )
                    target["hand"] = other
                    target["finger"] = min(avail_other)
                    tick_decisions.append(
                        {
                            "decision": f"{h_low}_hand_span_adaptation",
                            "hand": hand,
                            "answer": "borrow_other_hand",
                            "borrowed_note": target["note_name"],
                            "borrowed_to_hand": other,
                            "borrowed_to_finger": target["finger"],
                        }
                    )
                else:
                    span_rolled = True
                    tick_decisions.append(
                        {
                            "decision": f"{h_low}_hand_span_adaptation",
                            "hand": hand,
                            "answer": "roll",
                        }
                    )
                self._align_pitches_anatomically(hand_notes)

        artic_q = DecisionQuestion(
            key=f"{h_low}_articulation",
            qtype="choice",
            instructions=(
                f"Given what has been played so far in this composition, "
                f"what articulation should the {hand_word} hand use?"
            ),
            criteria=dict(_ARTICULATION_CRITERIA),
        )
        artic_answers = self._ask(
            stage,
            [artic_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        artic = self._select_choice(
            artic_answers, artic_q.key, _ARTICULATION_CRITERIA, "legato"
        )
        tick_decisions.append(
            {"decision": artic_q.key, "hand": hand, "answer": artic}
        )

        dyn_q = DecisionQuestion(
            key=f"{h_low}_dynamic",
            qtype="choice",
            instructions=(
                f"Given what has been played so far in this composition, "
                f"what dynamic should the {hand_word} hand use?"
            ),
            criteria=dict(_DYNAMIC_CRITERIA),
        )
        dyn_answers = self._ask(
            stage,
            [dyn_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        dyn_key = self._select_choice(
            dyn_answers,
            dyn_q.key,
            _DYNAMIC_VELOCITY,
            self._planned_opening_dynamic,
        )
        tick_decisions.append(
            {"decision": dyn_q.key, "hand": hand, "answer": dyn_key}
        )

        vel = _DYNAMIC_VELOCITY[dyn_key]
        final_artic = f"{artic}+rolled" if span_rolled and "rolled" not in artic else artic
        for item in hand_notes:
            item["velocity"] = vel
            item["articulation"] = final_artic

        return {
            "notes": hand_notes,
            "style": hand_style,
            "span_rolled": span_rolled,
            "play_prob": play_prob,
        }

    def _ask_pedals_tick(
        self,
        tick_decisions: list[dict[str, Any]],
        rejected_attempts: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Sequentially ask sustain_pedal then soft_pedal, seeing all hand decisions."""
        sustain_criteria = {
            "up": "Sustain pedal up",
            "down": "Sustain pedal down",
            "re_pedal": "Re-pedal (lift and press sustain pedal)",
        }
        soft_criteria = {
            "up": "Soft pedal up",
            "down": "Soft pedal down",
        }
        sustain_q = DecisionQuestion(
            key="sustain_pedal",
            qtype="choice",
            instructions=(
                "Given what has been played so far in this composition, "
                "what should the right foot do with the sustain pedal?"
            ),
            criteria=sustain_criteria,
        )
        sustain_answers = self._ask(
            "Pedals",
            [sustain_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        sustain_choice = self._select_choice(
            sustain_answers, "sustain_pedal", sustain_criteria, "up"
        )
        tick_decisions.append(
            {"decision": "sustain_pedal", "answer": sustain_choice}
        )

        soft_q = DecisionQuestion(
            key="soft_pedal",
            qtype="choice",
            instructions=(
                "Given what has been played so far in this composition, "
                "what should the left foot do with the soft pedal?"
            ),
            criteria=soft_criteria,
        )
        soft_answers = self._ask(
            "Pedals",
            [soft_q],
            state_override=self._make_tick_state(tick_decisions, rejected_attempts),
        )
        soft_choice = self._select_choice(
            soft_answers, "soft_pedal", soft_criteria, "up"
        )
        tick_decisions.append(
            {"decision": "soft_pedal", "answer": soft_choice}
        )
        return sustain_choice, soft_choice

    @staticmethod
    def _format_tick_notes_summary(
        measure: int,
        sub_label: str,
        notes: list[dict[str, Any]],
        lh_style: str,
        rh_style: str,
        sustain_choice: str,
        soft_choice: str,
    ) -> str:
        parts: list[str] = []
        for hand in ("LH", "RH"):
            hand_notes = [n for n in notes if n["hand"] == hand]
            if not hand_notes:
                continue
            tokens = []
            for n in hand_notes:
                dur_val = float(n.get("duration_beats", 0.25))
                dur_name = _DURATION_NAME_BY_BEATS.get(dur_val, f"{dur_val:g}b")
                tokens.append(f"{n['note_name']}/f{n['finger']}:{dur_name}")
            parts.append(f"{hand}({','.join(tokens)})")
        notes_part = " ".join(parts) if parts else "hold_or_rest"
        return (
            f"M{measure} {sub_label} [LH:{lh_style}, RH:{rh_style}, "
            f"sustain:{sustain_choice}, soft:{soft_choice}]: {notes_part}"
        )

    def _evaluate_tick_superposition(
        self,
        tick_measure: int,
        beat_num: int,
        sub_label: str,
        primary_notes: list[dict[str, Any]],
        lh_style: str,
        rh_style: str,
        lh_span_rolled: bool,
        rh_span_rolled: bool,
        sustain_choice: str,
        soft_choice: str,
        tick_decisions: list[dict[str, Any]],
        finger_play_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        pitch_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        dur_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None],
        action_ans_by_hand: dict[str, DecisionAnswer | None],
        rejected_attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate proposed 16th-note tick (and optional runner-ups) in Super-Positioning."""
        k = max(1, min(5, int(self._superposition_candidates)))

        def _ranked_options(
            ans: DecisionAnswer | None,
            valid_map: dict[str, Any],
            primary_key: str,
        ) -> list[str]:
            probs = ans.probabilities if ans is not None else {}
            others = [
                opt
                for opt in valid_map
                if opt != primary_key and probs.get(opt, 0.0) > 0.0
            ]
            others.sort(key=lambda opt: probs.get(opt, 0.0), reverse=True)
            return [primary_key] + others

        ranked_lh_styles = _ranked_options(
            action_ans_by_hand.get("LH"), _HAND_ACTION_CRITERIA, lh_style
        )
        ranked_rh_styles = _ranked_options(
            action_ans_by_hand.get("RH"), _HAND_ACTION_CRITERIA, rh_style
        )

        candidates: list[dict[str, Any]] = []
        for cand_idx in range(1, k + 1):
            rank_idx = cand_idx - 1
            cand_key = f"candidate_{cand_idx}"

            if rank_idx == 0:
                cand_notes = [dict(item) for item in primary_notes]
                lh_style_i = lh_style
                rh_style_i = rh_style
                lh_span_rolled_i = lh_span_rolled
                rh_span_rolled_i = rh_span_rolled
            else:
                lh_style_i = ranked_lh_styles[min(rank_idx, len(ranked_lh_styles) - 1)]
                rh_style_i = ranked_rh_styles[min(rank_idx, len(ranked_rh_styles) - 1)]
                lh_span_rolled_i = False
                rh_span_rolled_i = False
                cand_notes = []
                used_in_cand: set[int] = {
                    n.midi
                    for n in self._planned_active_notes
                    if not n.sustained_by_pedal
                }

                for pos, primary_item in enumerate(primary_notes):
                    hand = str(primary_item["hand"])
                    finger = int(primary_item["finger"])
                    orig_hand = str(primary_item.get("orig_hand", hand))
                    orig_finger = int(primary_item.get("orig_finger", finger))
                    pitch_criteria = self._pitch_criteria_for_hand(orig_hand)
                    primary_pitch = str(primary_item["note_name"])
                    ranked_pitches = _ranked_options(
                        pitch_ans_by_hf.get((orig_hand, orig_finger)),
                        pitch_criteria,
                        primary_pitch,
                    )
                    if rank_idx < len(ranked_pitches):
                        pitch_name = ranked_pitches[rank_idx]
                        midi = note_name_to_midi(pitch_name)
                    else:
                        base_midi = note_name_to_midi(primary_pitch)
                        exclude = {
                            note_name_to_midi(p) for p in ranked_pitches if p in pitch_criteria
                        } | used_in_cand
                        midi = self._pick_harmonious_fallback(
                            base_midi,
                            pitch_criteria,
                            exclude,
                            prefer_up=(rank_idx % 2 == 1),
                        )

                    if midi in used_in_cand:
                        midi = self._pick_harmonious_fallback(
                            midi,
                            pitch_criteria,
                            used_in_cand,
                            prefer_up=(pos > 0),
                        )
                    used_in_cand.add(midi)

                    primary_dur = _DURATION_NAME_BY_BEATS.get(
                        float(primary_item["duration_beats"]), "quarter"
                    )
                    ranked_durs = _ranked_options(
                        dur_ans_by_hf.get((orig_hand, orig_finger)),
                        _DURATION_BEATS,
                        primary_dur,
                    )
                    dur_key = ranked_durs[min(rank_idx, len(ranked_durs) - 1)]
                    cand_notes.append(
                        {
                            "midi": midi,
                            "note_name": midi_to_note_name(midi),
                            "hand": hand,
                            "finger": finger,
                            "orig_hand": orig_hand,
                            "orig_finger": orig_finger,
                            "duration_beats": _DURATION_BEATS[dur_key],
                            "velocity": int(primary_item["velocity"]),
                            "articulation": str(primary_item["articulation"]).replace("+rolled", ""),
                        }
                    )

                if rank_idx >= 2:
                    for hand in ("LH", "RH"):
                        hand_cand_notes = [n for n in cand_notes if n["hand"] == hand]
                        if len(hand_cand_notes) != 1:
                            continue
                        free_for_hand = self._planned_free_finger_list(hand)
                        used_hand_fingers = {int(n["finger"]) for n in hand_cand_notes}
                        runner_ups: list[tuple[float, int]] = []
                        for f in free_for_hand:
                            if f in used_hand_fingers:
                                continue
                            f_ans = finger_play_ans_by_hf.get((hand, f))
                            f_noul = (
                                float(f_ans.noul)
                                if f_ans is not None
                                and not f_ans.refusal
                                and f_ans.noul is not None
                                else 0.0
                            )
                            if 0.35 <= f_noul < 0.5:
                                runner_ups.append((f_noul, f))
                        if not runner_ups:
                            continue
                        runner_ups.sort(reverse=True)
                        ru_finger = runner_ups[0][1]
                        base_item = hand_cand_notes[0]
                        pitch_criteria = self._pitch_criteria_for_hand(hand)
                        ru_midi = self._pick_harmonious_fallback(
                            int(base_item["midi"]),
                            pitch_criteria,
                            used_in_cand,
                            prefer_up=(
                                ru_finger > int(base_item["finger"])
                                if hand == "RH"
                                else ru_finger < int(base_item["finger"])
                            ),
                        )
                        used_in_cand.add(ru_midi)
                        cand_notes.append(
                            {
                                "midi": ru_midi,
                                "note_name": midi_to_note_name(ru_midi),
                                "hand": hand,
                                "finger": ru_finger,
                                "orig_hand": hand,
                                "orig_finger": ru_finger,
                                "duration_beats": float(base_item["duration_beats"]),
                                "velocity": int(base_item["velocity"]),
                                "articulation": str(base_item["articulation"]),
                            }
                        )

                self._align_pitches_anatomically(cand_notes)
                if lh_style_i == "chord_block" and self._hand_span_semitones("LH", cand_notes) > 12:
                    lh_style_i = "chord_roll"
                    lh_span_rolled_i = True
                if rh_style_i == "chord_block" and self._hand_span_semitones("RH", cand_notes) > 12:
                    rh_style_i = "chord_roll"
                    rh_span_rolled_i = True

            lh_cand_notes = [n for n in cand_notes if n["hand"] == "LH"]
            rh_cand_notes = [n for n in cand_notes if n["hand"] == "RH"]
            pedals_dict = {
                "sustain": sustain_choice in ("down", "re_pedal"),
                "soft": soft_choice == "down",
            }
            abc_snippet = format_candidate_abc_snippet(
                lh_notes=lh_cand_notes,
                rh_notes=rh_cand_notes,
                key_signature=self._planned_key_signature,
                lh_clef=self._planned_lh_clef,
                rh_clef=self._planned_rh_clef,
                pedals=pedals_dict,
            )
            summary_str_i = f"M{tick_measure} {sub_label} | {abc_snippet}"
            summary_dict_i = {
                "measure": tick_measure,
                "beat": beat_num,
                "subdivision": sub_label,
                "lh_style": lh_style_i,
                "rh_style": rh_style_i,
                "sustain_pedal": sustain_choice,
                "soft_pedal": soft_choice,
                "abc": abc_snippet,
                "notes": [
                    {
                        "hand": n["hand"],
                        "finger": n["finger"],
                        "note": n["note_name"],
                        "duration_beats": n["duration_beats"],
                    }
                    for n in cand_notes
                ],
                "summary": summary_str_i,
            }
            candidates.append(
                {
                    "key": cand_key,
                    "index": cand_idx,
                    "notes": cand_notes,
                    "lh_style": lh_style_i,
                    "rh_style": rh_style_i,
                    "lh_span_rolled": lh_span_rolled_i,
                    "rh_span_rolled": rh_span_rolled_i,
                    "summary": summary_str_i,
                    "summary_dict": summary_dict_i,
                }
            )

        state_payload = self._make_tick_state(tick_decisions, rejected_attempts or [])
        state_payload["proposed_tick_summary"] = candidates[0]["summary"]
        state_payload["superposition_candidates"] = {
            c["key"]: c["summary_dict"] for c in candidates
        }

        sp_questions: list[DecisionQuestion] = []
        for i in range(1, k + 1):
            prefix = f"Candidate {i}: " if k > 1 else ""
            sp_questions.extend(
                [
                    DecisionQuestion(
                        key=f"candidate_{i}_sound_good",
                        qtype="choice",
                        instructions=f"{prefix}Given what has been played so far, would this sound good?",
                        criteria=dict(_SUPERPOSITION_SOUND_GOOD_CRITERIA),
                    ),
                    DecisionQuestion(
                        key=f"candidate_{i}_makes_sense",
                        qtype="noul",
                        instructions=f"{prefix}Given what has been played so far, does this make sense for this composition?",
                        criteria=dict(_SUPERPOSITION_MAKES_SENSE_CRITERIA),
                    ),
                    DecisionQuestion(
                        key=f"candidate_{i}_too_repetitive",
                        qtype="noul",
                        instructions=f"{prefix}Given what has been played so far, is this too repetitive?",
                        criteria=dict(_SUPERPOSITION_TOO_REPETITIVE_CRITERIA),
                    ),
                ]
            )
        if k > 1:
            sp_questions.append(
                DecisionQuestion(
                    key="superposition_choice",
                    qtype="choice",
                    instructions=(
                        "Given what has been played so far, which candidate continuation "
                        "sounds best and makes the most sense for this composition?"
                    ),
                    criteria={c["key"]: c["summary"] for c in candidates},
                )
            )

        sp_answers = self._ask(
            "Super-Positioning",
            sp_questions,
            state_override=state_payload,
        )

        valid_cand_keys = [c["key"] for c in candidates]
        preferred_choice = (
            self._pick_choice(
                sp_answers, "superposition_choice", valid_cand_keys, "candidate_1"
            )
            if k > 1
            else "candidate_1"
        )
        choice_ans = sp_answers.get("superposition_choice")

        for i in range(1, k + 1):
            cand = candidates[i - 1]
            cand_key = cand["key"]

            ans_sound = sp_answers.get(f"candidate_{i}_sound_good")
            if ans_sound is not None and ans_sound.refusal:
                sound_good = "no"
                sound_good_prob = 0.0
            elif (
                ans_sound is not None
                and ans_sound.choice in _SUPERPOSITION_SOUND_GOOD_CRITERIA
            ):
                sound_good = ans_sound.choice
                if sound_good in ans_sound.probabilities:
                    sound_good_prob = max(
                        0.0, min(1.0, float(ans_sound.probabilities[sound_good]))
                    )
                elif (
                    ans_sound.confidence is not None
                    and ans_sound.confidence > 0.0
                ):
                    sound_good_prob = max(
                        0.0, min(1.0, float(ans_sound.confidence))
                    )
                else:
                    sound_good_prob = 1.0
            else:
                sound_good = "yes"
                sound_good_prob = 1.0

            ans_sense = sp_answers.get(f"candidate_{i}_makes_sense")
            if ans_sense is not None and ans_sense.refusal:
                makes_sense_score = 0.0
            elif (
                ans_sense is not None
                and not ans_sense.refusal
                and ans_sense.noul is not None
            ):
                makes_sense_score = max(0.0, min(1.0, float(ans_sense.noul)))
            elif choice_ans is not None and not choice_ans.refusal:
                if cand_key in choice_ans.probabilities:
                    makes_sense_score = max(
                        0.0, min(1.0, float(choice_ans.probabilities[cand_key]))
                    )
                elif choice_ans.choice == cand_key:
                    makes_sense_score = max(
                        0.5, min(1.0, float(choice_ans.confidence or 0.85))
                    )
                else:
                    makes_sense_score = 0.5 if i == 1 else 0.0
            else:
                makes_sense_score = 0.85 if i == 1 else 0.5

            ans_rep = sp_answers.get(f"candidate_{i}_too_repetitive")
            if ans_rep is not None and ans_rep.refusal:
                too_repetitive_score = 0.0
            elif (
                ans_rep is not None
                and not ans_rep.refusal
                and ans_rep.noul is not None
            ):
                too_repetitive_score = max(0.0, min(1.0, float(ans_rep.noul)))
            else:
                too_repetitive_score = 0.0
            too_repetitive = too_repetitive_score >= 0.5

            makes_sense_ok = makes_sense_score >= 0.5
            if too_repetitive:
                passed = False
                reject_reason = "too_repetitive=yes"
            elif not makes_sense_ok:
                passed = False
                reject_reason = "makes_sense=no"
            elif sound_good == "no":
                passed = False
                reject_reason = "sound_good=no"
            elif sound_good == "yes_with_resolution":
                if self._planned_unresolved_tension_beats < self._max_tension_beats:
                    passed = True
                    reject_reason = ""
                else:
                    passed = False
                    reject_reason = "tension_cap_reached"
            else:
                passed = True
                reject_reason = ""

            verdict_rank = (
                2
                if sound_good == "yes"
                else (1 if sound_good == "yes_with_resolution" else 0)
            )
            if too_repetitive:
                combined_score = round(
                    makes_sense_score * (1.0 - too_repetitive_score) * 0.5, 6
                )
            elif sound_good != "no":
                combined_score = round(makes_sense_score * sound_good_prob, 6)
            else:
                combined_score = round(
                    makes_sense_score * (1.0 - sound_good_prob) * 0.5, 6
                )

            cand["sound_good"] = sound_good
            cand["sound_good_prob"] = sound_good_prob
            cand["makes_sense_score"] = makes_sense_score
            cand["too_repetitive_score"] = too_repetitive_score
            cand["too_repetitive"] = too_repetitive
            cand["combined_score"] = combined_score
            cand["verdict_rank"] = verdict_rank
            cand["passed"] = passed
            cand["reject_reason"] = reject_reason

        passing_candidates = [c for c in candidates if c["passed"]]
        pool = passing_candidates if passing_candidates else candidates
        winner = max(
            pool,
            key=lambda c: (
                round(float(c["combined_score"]), 6),
                int(c["verdict_rank"]),
                round(float(c["makes_sense_score"]), 6),
                1 if c["key"] == preferred_choice else 0,
                -int(c["index"]),
            ),
        )
        reject_reason_summary = "; ".join(
            f"{c['key']}: {c['reject_reason']}"
            for c in candidates
            if not c["passed"]
        )
        return {
            "passed": bool(passing_candidates),
            "winner": winner,
            "candidates": candidates,
            "reject_reason_summary": reject_reason_summary,
        }

    def _plan_single_16th_tick(self) -> tuple[int, bool]:
        """Descend top-down through one 16th-note tick (0.25 beats), commit it, and check ending."""
        tick_measure = self._planned_measure
        tick_beat = self._planned_beat
        sub_idx, sub_label = format_beat_subdivision(tick_beat)
        beat_num = max(0, int(round(tick_beat - (sub_idx * _SIXTEENTH_STEP_BEATS))))

        rejected_attempts: list[dict[str, Any]] = []
        best_attempt_bundle: dict[str, Any] | None = None
        accepted_bundle: dict[str, Any] | None = None
        retries_used = 0

        for attempt in range(self._superposition_max_retries + 1):
            self._check_stopped()
            tick_decisions: list[dict[str, Any]] = []
            used_midis: set[int] = {
                n.midi
                for n in self._planned_active_notes
                if not n.sustained_by_pedal
            }
            finger_play_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None] = {}
            pitch_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None] = {}
            dur_ans_by_hf: dict[tuple[str, int], DecisionAnswer | None] = {}
            action_ans_by_hand: dict[str, DecisionAnswer | None] = {}

            free_lh = self._planned_free_finger_list("LH")
            lh_result = self._descend_hand_tick(
                hand="LH",
                free_fingers=free_lh,
                tick_measure=tick_measure,
                sub_label=sub_label,
                tick_decisions=tick_decisions,
                used_midis=used_midis,
                already_planned_notes=[],
                finger_play_ans_by_hf=finger_play_ans_by_hf,
                pitch_ans_by_hf=pitch_ans_by_hf,
                dur_ans_by_hf=dur_ans_by_hf,
                action_ans_by_hand=action_ans_by_hand,
                rejected_attempts=rejected_attempts,
            )

            borrowed_rh_fingers = {
                int(n["finger"]) for n in lh_result["notes"] if n["hand"] == "RH"
            }
            free_rh = [
                f
                for f in self._planned_free_finger_list("RH")
                if f not in borrowed_rh_fingers
            ]
            rh_result = self._descend_hand_tick(
                hand="RH",
                free_fingers=free_rh,
                tick_measure=tick_measure,
                sub_label=sub_label,
                tick_decisions=tick_decisions,
                used_midis=used_midis,
                already_planned_notes=lh_result["notes"],
                finger_play_ans_by_hf=finger_play_ans_by_hf,
                pitch_ans_by_hf=pitch_ans_by_hf,
                dur_ans_by_hf=dur_ans_by_hf,
                action_ans_by_hand=action_ans_by_hand,
                rejected_attempts=rejected_attempts,
            )

            planned_notes = list(lh_result["notes"]) + list(rh_result["notes"])
            lh_style = str(lh_result["style"])
            rh_style = str(rh_result["style"])
            lh_span_rolled = bool(lh_result["span_rolled"])
            rh_span_rolled = bool(rh_result["span_rolled"])

            # Beat-1 / First-Sound Guard: first tick of the piece must start with music.
            if self._event_index == 0 and not planned_notes and (free_lh or free_rh):
                lh_prob = float(lh_result["play_prob"]) if free_lh else -1.0
                rh_prob = float(rh_result["play_prob"]) if free_rh else -1.0
                guard_hand = (
                    "RH" if free_rh and (not free_lh or rh_prob >= lh_prob) else "LH"
                )
                guard_free = free_rh if guard_hand == "RH" else free_lh
                tick_decisions.append(
                    {
                        "decision": f"{guard_hand.lower()}_play_guard",
                        "hand": guard_hand,
                        "answer": "yes",
                        "reason": "first_sound_guard",
                    }
                )
                guard_res = self._descend_hand_tick(
                    hand=guard_hand,
                    free_fingers=guard_free,
                    tick_measure=tick_measure,
                    sub_label=sub_label,
                    tick_decisions=tick_decisions,
                    used_midis=used_midis,
                    already_planned_notes=[],
                    finger_play_ans_by_hf=finger_play_ans_by_hf,
                    pitch_ans_by_hf=pitch_ans_by_hf,
                    dur_ans_by_hf=dur_ans_by_hf,
                    action_ans_by_hand=action_ans_by_hand,
                    rejected_attempts=rejected_attempts,
                    force_play=True,
                )
                planned_notes = list(guard_res["notes"])
                if guard_hand == "LH":
                    lh_style = str(guard_res["style"])
                    lh_span_rolled = bool(guard_res["span_rolled"])
                else:
                    rh_style = str(guard_res["style"])
                    rh_span_rolled = bool(guard_res["span_rolled"])

            should_ask_pedals = (
                bool(planned_notes)
                or self._planned_pedals.sustain
                or self._planned_pedals.soft
                or bool(self._planned_active_notes)
            )
            if should_ask_pedals:
                sustain_choice, soft_choice = self._ask_pedals_tick(
                    tick_decisions=tick_decisions,
                    rejected_attempts=rejected_attempts,
                )
            else:
                sustain_choice = "up"
                soft_choice = "up"

            if not planned_notes:
                accepted_bundle = {
                    "attempt": attempt,
                    "notes": [],
                    "lh_style": lh_style,
                    "rh_style": rh_style,
                    "lh_span_rolled": False,
                    "rh_span_rolled": False,
                    "sustain_choice": sustain_choice,
                    "soft_choice": soft_choice,
                    "sp_score": self._planned_superposition_score,
                    "verdict": self._planned_sound_good_verdict,
                    "summary": "",
                    "has_strikes": False,
                }
                retries_used = attempt
                break

            eval_result = self._evaluate_tick_superposition(
                tick_measure=tick_measure,
                beat_num=beat_num,
                sub_label=sub_label,
                primary_notes=planned_notes,
                lh_style=lh_style,
                rh_style=rh_style,
                lh_span_rolled=lh_span_rolled,
                rh_span_rolled=rh_span_rolled,
                sustain_choice=sustain_choice,
                soft_choice=soft_choice,
                tick_decisions=tick_decisions,
                finger_play_ans_by_hf=finger_play_ans_by_hf,
                pitch_ans_by_hf=pitch_ans_by_hf,
                dur_ans_by_hf=dur_ans_by_hf,
                action_ans_by_hand=action_ans_by_hand,
                rejected_attempts=rejected_attempts,
            )

            winner = eval_result["winner"]
            current_bundle: dict[str, Any] = {
                "attempt": attempt,
                "notes": winner["notes"],
                "lh_style": winner["lh_style"],
                "rh_style": winner["rh_style"],
                "lh_span_rolled": bool(winner.get("lh_span_rolled", False)),
                "rh_span_rolled": bool(winner.get("rh_span_rolled", False)),
                "sustain_choice": sustain_choice,
                "soft_choice": soft_choice,
                "sp_score": round(float(winner["combined_score"]), 4),
                "verdict": str(winner["sound_good"]),
                "summary": str(winner["summary"]),
                "has_strikes": True,
                "winner": winner,
            }

            if best_attempt_bundle is None or (
                round(float(winner["combined_score"]), 6),
                int(winner["verdict_rank"]),
                round(float(winner["makes_sense_score"]), 6),
            ) > (
                round(float(best_attempt_bundle["winner"]["combined_score"]), 6),
                int(best_attempt_bundle["winner"]["verdict_rank"]),
                round(float(best_attempt_bundle["winner"]["makes_sense_score"]), 6),
            ):
                best_attempt_bundle = current_bundle

            if eval_result["passed"]:
                accepted_bundle = current_bundle
                retries_used = attempt
                break

            self._step_id += 1
            trace_choice = (
                "discarded_retry"
                if attempt < self._superposition_max_retries
                else "fallback_after_retries"
            )
            self._emit_decision(
                DecisionTraceEntry(
                    step_id=self._step_id,
                    stage="Super-Positioning",
                    question=(
                        f"Tick M{tick_measure} {sub_label} "
                        f"attempt {attempt + 1} acceptance"
                    ),
                    choice=trace_choice,
                    confidence=round(float(winner["combined_score"]), 4),
                    probabilities={},
                    detail=eval_result["reject_reason_summary"],
                )
            )
            rejected_attempts.append(
                {
                    "attempt": attempt + 1,
                    "summary": winner["summary"],
                    "reason": eval_result["reject_reason_summary"],
                    "candidates": [
                        {
                            "candidate": c["key"],
                            "summary": c["summary"],
                            "sound_good": c["sound_good"],
                            "makes_sense": round(float(c["makes_sense_score"]), 4),
                            "too_repetitive": round(
                                float(c["too_repetitive_score"]), 4
                            ),
                            "reason": c["reject_reason"],
                        }
                        for c in eval_result["candidates"]
                    ],
                }
            )

            if attempt < self._superposition_max_retries:
                continue

            accepted_bundle = best_attempt_bundle
            retries_used = attempt
            break

        assert accepted_bundle is not None
        final_notes = [dict(n) for n in accepted_bundle["notes"]]
        lh_style = str(accepted_bundle["lh_style"])
        rh_style = str(accepted_bundle["rh_style"])
        lh_span_rolled = bool(accepted_bundle["lh_span_rolled"])
        rh_span_rolled = bool(accepted_bundle["rh_span_rolled"])
        sustain_choice = str(accepted_bundle["sustain_choice"])
        soft_choice = str(accepted_bundle["soft_choice"])

        self._apply_planned_pedals(sustain_choice, soft_choice)
        if accepted_bundle["has_strikes"]:
            sp_score = float(accepted_bundle["sp_score"])
            verdict = str(accepted_bundle["verdict"])
            self._planned_superposition_score = sp_score
            self._planned_superposition_retries = retries_used
            self._planned_sound_good_verdict = verdict
            if verdict == "yes":
                self._planned_unresolved_tension_beats = 0
                self._planned_tension_origin = ""
            elif verdict == "yes_with_resolution":
                if self._planned_unresolved_tension_beats < self._max_tension_beats:
                    self._planned_unresolved_tension_beats += 1
                if not self._planned_tension_origin:
                    self._planned_tension_origin = str(accepted_bundle["summary"])
        else:
            self._planned_superposition_retries = retries_used

        if final_notes:
            final_notes = self._resolve_slot_finger_conflicts(final_notes)
            self._align_pitches_anatomically(final_notes)

        lh_final_count = sum(1 for n in final_notes if n["hand"] == "LH")
        rh_final_count = sum(1 for n in final_notes if n["hand"] == "RH")
        lh_rolled = (lh_style == "chord_roll" and lh_final_count >= 2) or lh_span_rolled
        rh_rolled = (rh_style == "chord_roll" and rh_final_count >= 2) or rh_span_rolled

        if lh_final_count == 0:
            lh_technique = "holding" if self._hand_has_held_notes("LH") else "rest"
            self._planned_last_lh_action = "hold_or_rest"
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
            self._planned_last_rh_action = "hold_or_rest"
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
        newly_struck = self._strike_planned_notes(final_notes) if final_notes else []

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

        self._append_composition_history_tick(
            measure=tick_measure,
            beat_num=beat_num,
            sub_label=sub_label,
            newly_struck=newly_struck,
            lh_technique=lh_technique,
            rh_technique=rh_technique,
        )
        abc_tick = {
            "measure": tick_measure,
            "beat": round(tick_beat, 3),
            "subdivision_index": sub_idx,
            "lh_notes": [
                {
                    "note_name": n.note_name,
                    "midi": n.midi,
                    "finger": n.finger,
                    "duration_beats": n.duration_beats,
                    "articulation": n.articulation,
                }
                for n in newly_struck
                if n.hand == "LH"
            ],
            "rh_notes": [
                {
                    "note_name": n.note_name,
                    "midi": n.midi,
                    "finger": n.finger,
                    "duration_beats": n.duration_beats,
                    "articulation": n.articulation,
                }
                for n in newly_struck
                if n.hand == "RH"
            ],
            "lh_held": self._hand_has_held_notes("LH"),
            "rh_held": self._hand_has_held_notes("RH"),
        }
        with self._live_lock:
            self._planned_abc_ticks.append(abc_tick)
        beats_count = len(self._planned_composition_history)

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
            measure=tick_measure,
            beat=round(tick_beat, 3),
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
            superposition_score=self._planned_superposition_score,
            composition_beats_count=beats_count,
            unresolved_tension_beats=self._planned_unresolved_tension_beats,
            superposition_retries=self._planned_superposition_retries,
            sound_good_verdict=self._planned_sound_good_verdict,
        )
        self._enqueue_event(event)
        self._planned_last_was_rest = not bool(newly_struck)

        should_finish = False
        if newly_struck or sub_idx == 3:
            done_q = DecisionQuestion(
                key="is_song_done",
                qtype="noul",
                instructions=(
                    "Given what has been played so far in this composition, "
                    "is this musical composition done?"
                ),
                criteria=dict(_DONE_CRITERIA),
            )
            done_answers = self._ask(
                "Ending Check",
                [done_q],
                state_override=self._planned_state_context(),
            )
            done_ans = done_answers.get("is_song_done")
            noul_val = (
                float(done_ans.noul)
                if done_ans is not None
                and not done_ans.refusal
                and done_ans.noul is not None
                else 0.0
            )
            should_finish = noul_val >= 0.5

        return 1, should_finish

    @staticmethod
    def _anchor_finger_for_independent(hand: str, fingers: list[int]) -> int:
        if hand == "LH":
            return fingers[0]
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
    def _human_finger_name(hand: str, finger: int) -> str:
        hand_word = _HAND_NAMES.get(hand, hand.lower())
        finger_word = _FINGER_NAMES.get(finger, f"finger {finger}")
        return f"{hand_word} {finger_word}"

    def _apply_independent_duration_differentiation(
        self,
        slot_indices: list[int],
        planned_by_slot: dict[int, list[dict[str, Any]]],
        lh_action: str,
        rh_action: str,
        lh_anchor_sf: tuple[int, int] | None,
        rh_anchor_sf: tuple[int, int] | None,
    ) -> None:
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
            hand_word = _HAND_NAMES.get(hand, hand.lower())

            criteria: dict[str, str] = {
                "roll": f"Roll the {hand_word}-hand chord",
            }
            if other_free_after >= 1 and hand_new_notes:
                criteria["borrow_other_hand"] = (
                    "Play the inner note with the other hand"
                )

            q = DecisionQuestion(
                key="hand_span_adaptation",
                qtype="choice",
                instructions=f"How should the {hand_word} hand play this wide chord?",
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
                    with self._live_lock:
                        self._live_superposition_score = getattr(
                            event, "superposition_score", self._live_superposition_score
                        )
                        self._live_composition_beats_count = getattr(
                            event,
                            "composition_beats_count",
                            self._live_composition_beats_count,
                        )
                        self._live_unresolved_tension_beats = getattr(
                            event,
                            "unresolved_tension_beats",
                            self._live_unresolved_tension_beats,
                        )
                        self._live_superposition_retries = getattr(
                            event,
                            "superposition_retries",
                            self._live_superposition_retries,
                        )
                        self._live_sound_good_verdict = getattr(
                            event,
                            "sound_good_verdict",
                            self._live_sound_good_verdict,
                        )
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
                    self._live_superposition_score = getattr(
                        event, "superposition_score", self._live_superposition_score
                    )
                    self._live_composition_beats_count = getattr(
                        event,
                        "composition_beats_count",
                        self._live_composition_beats_count,
                    )
                    self._live_unresolved_tension_beats = getattr(
                        event,
                        "unresolved_tension_beats",
                        self._live_unresolved_tension_beats,
                    )
                    self._live_superposition_retries = getattr(
                        event,
                        "superposition_retries",
                        self._live_superposition_retries,
                    )
                    self._live_sound_good_verdict = getattr(
                        event,
                        "sound_good_verdict",
                        self._live_sound_good_verdict,
                    )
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
