"""Human Pianist Decision Tree engine with true top-down sequential descent and producer-consumer playback queue."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import json
import queue
import random
import threading
import time
from typing import Any

from piano_demo.abc_notation import (
    duration_beats_to_abc_units,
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
    MIDI_MAX,
    MIDI_MIN,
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

_DURATION_BEATS: dict[str, float] = {
    "sixteenth": 0.25,
    "eighth": 0.5,
    "dotted_eighth": 0.75,
    "quarter": 1.0,
    "dotted_quarter": 1.5,
    "half": 2.0,
    "dotted_half": 3.0,
    "whole": 4.0,
}

_DURATION_NAME_BY_BEATS: dict[float, str] = {
    val: key for key, val in _DURATION_BEATS.items()
}

_BEAT_16TH_MASKS: tuple[str, ...] = (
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

_BEAT_16TH_MASK_CRITERIA: dict[str, str] = {
    "....": "Rest or hold",
    "x...": "Strike on 1",
    ".x..": "Strike on e",
    "..x.": "Strike on &",
    "...x": "Strike on a",
    "xx..": "Strikes on 1 and e",
    "x.x.": "Strikes on 1 and &",
    "x..x": "Strikes on 1 and a",
    ".xx.": "Strikes on e and &",
    ".x.x": "Strikes on e and a",
    "..xx": "Strikes on & and a",
    "xxx.": "Strikes on 1, e, &",
    "xx.x": "Strikes on 1, e, a",
    "x.xx": "Strikes on 1, &, a",
    ".xxx": "Strikes on e, &, a",
    "xxxx": "Strikes on 1, e, &, a",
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

_DURATION_CRITERIA: dict[str, str] = {
    "sixteenth": "0.25 beats (one 16th note)",
    "eighth": "0.5 beats (two 16th notes)",
    "dotted_eighth": "0.75 beats (three 16th notes)",
    "quarter": "1.0 beat (four 16th notes)",
    "dotted_quarter": "1.5 beats (six 16th notes)",
    "half": "2.0 beats (eight 16th notes)",
    "dotted_half": "3.0 beats (twelve 16th notes)",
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

_SUSTAIN_PEDAL_CRITERIA: dict[str, str] = {
    "up": "Sustain pedal up",
    "down": "Sustain pedal down",
    "re_pedal": "Re-pedal (lift and press sustain pedal)",
}

_SOFT_PEDAL_CRITERIA: dict[str, str] = {
    "up": "Soft pedal up",
    "down": "Soft pedal down",
}

_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    # Dyads (2 notes, usable with >=2 free fingers)
    "fifth": (0, 7),
    "octave": (0, 12),
    "major_third": (0, 4),
    "minor_third": (0, 3),
    # Triads (3 notes, usable with >=3 free fingers)
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    # Sevenths (4 notes, usable with >=4 free fingers)
    "major7": (0, 4, 7, 11),
    "minor7": (0, 3, 7, 10),
    "dominant7": (0, 4, 7, 10),
}

_CHORD_QUALITY_LABELS: dict[str, str] = {
    "major": "Major triad",
    "minor": "Minor triad",
    "diminished": "Diminished triad",
    "augmented": "Augmented triad",
    "sus2": "Suspended 2nd triad",
    "sus4": "Suspended 4th triad",
    "major7": "Major 7th chord",
    "minor7": "Minor 7th chord",
    "dominant7": "Dominant 7th chord",
    "fifth": "Open fifth (dyad)",
    "octave": "Octave (dyad)",
    "major_third": "Major third (dyad)",
    "minor_third": "Minor third (dyad)",
}

_CHORD_INVERSION_CRITERIA: dict[str, str] = {
    "root_position": "Root position",
    "first_inversion": "First inversion",
    "second_inversion": "Second inversion",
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


def build_chord_pitches(
    root_midi: int,
    quality: str,
    inversion: str = "root_position",
    max_notes: int | None = None,
) -> list[int]:
    """Expand `(root_midi, quality, inversion)` into sorted 88-key MIDI pitches (21..108)."""
    root = max(MIDI_MIN, min(MIDI_MAX, int(root_midi)))
    intervals = _CHORD_INTERVALS.get(quality, _CHORD_INTERVALS["major"])
    if max_notes is not None:
        intervals = intervals[: max(1, int(max_notes))]
    pitches = [root + offset for offset in intervals]

    if inversion == "first_inversion" and len(pitches) >= 2:
        pitches[0] += 12
    elif inversion == "second_inversion" and len(pitches) >= 3:
        pitches[0] += 12
        pitches[1] += 12

    return sorted({max(MIDI_MIN, min(MIDI_MAX, p)) for p in pitches})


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
        self._parallel_hands = bool(getattr(self._config, "parallel_hands", True))
        self._speculative_prefetch = bool(
            getattr(self._config, "speculative_prefetch", True)
        )
        self._rng = random.Random()
        self._rng_lock = threading.Lock()

        self._executor: ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._trace_lock = threading.Lock()
        self._spec_lock = threading.Lock()
        self._spec_measure_future: Future[Any] | None = None
        self._spec_measure_meta: dict[str, Any] | None = None
        self._spec_measure_cancel_event: threading.Event | None = None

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
        self._cancel_speculative_prefetch()
        with self._executor_lock:
            executor = self._executor
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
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

    def _cancel_speculative_prefetch(self) -> None:
        with self._spec_lock:
            cancel_ev = self._spec_measure_cancel_event
            fut = self._spec_measure_future
            self._spec_measure_future = None
            self._spec_measure_meta = None
            self._spec_measure_cancel_event = None
        if cancel_ev is not None:
            cancel_ev.set()
        if fut is not None:
            fut.cancel()

    def _reset_musical_state(self) -> None:
        self._cancel_speculative_prefetch()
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

    def _make_measure_state(
        self,
        measure_decisions: list[dict[str, Any]],
        rejected_attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build state dict for a decision with snapshots of measure & retry history."""
        state = self._planned_state_context()
        state["current_measure_decisions"] = [dict(d) for d in measure_decisions]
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

    def _raw_decide(
        self,
        questions: list[DecisionQuestion],
        state_override: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        effective_cancel = cancel_event if cancel_event is not None else self._stop_event
        if self._stop_event.is_set() or effective_cancel.is_set():
            raise _StoppedSignal()
        state_payload = (
            state_override if state_override is not None else self._state_context()
        )
        try:
            response = self._client.decide(
                state_payload,
                questions,
                cancel_event=effective_cancel,
            )
        except DecisionModelError:
            if self._stop_event.is_set() or effective_cancel.is_set():
                raise _StoppedSignal()
            raise

        if self._stop_event.is_set() or effective_cancel.is_set():
            raise _StoppedSignal()
        return response

    def _record_decision_trace(
        self,
        stage: str,
        questions: list[DecisionQuestion],
        answers: dict[str, DecisionAnswer],
        detail_fn: Callable[[str, DecisionAnswer | None], str] | None = None,
    ) -> None:
        with self._trace_lock:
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

    def _ask(
        self,
        stage: str,
        questions: list[DecisionQuestion],
        detail_fn: Callable[[str, DecisionAnswer | None], str] | None = None,
        state_override: dict[str, Any] | None = None,
    ) -> dict[str, DecisionAnswer]:
        response = self._raw_decide(questions, state_override=state_override)
        answers = response.answers or {}
        self._record_decision_trace(stage, questions, answers, detail_fn=detail_fn)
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

        with self._rng_lock:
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
        with self._rng_lock:
            draw = self._rng.random()
        return (prob > 0.0 and draw < prob), prob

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
        executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="piano-decider"
        )
        with self._executor_lock:
            self._executor = executor
        try:
            self._run_setup_stage()
            self._sync_setup_to_live()

            steps_done = 0
            while not self._stop_event.is_set():
                self._check_stopped()
                if max_steps is not None and steps_done >= max_steps:
                    break

                remaining_steps = (
                    max(1, max_steps - steps_done) if max_steps is not None else None
                )
                events_emitted, should_finish = self._plan_full_measure(
                    max_remaining_steps=remaining_steps,
                    allow_speculative_prefetch=self._speculative_prefetch,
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
            self._cancel_speculative_prefetch()
            with self._executor_lock:
                ex = self._executor
                self._executor = None
            if ex is not None:
                ex.shutdown(
                    wait=not self._stop_event.is_set(), cancel_futures=True
                )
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

    def _apply_setup_choice(
        self,
        key: str,
        chosen: str,
        setup_decisions_so_far: dict[str, Any],
    ) -> None:
        setup_decisions_so_far[key] = chosen
        if key == "key_signature":
            self._planned_key_signature = chosen
        elif key == "musical_style":
            self._planned_musical_style = chosen
        elif key == "time_signature":
            self._planned_time_signature = chosen
        elif key == "tempo_bpm":
            try:
                self._planned_bpm = max(20, int(chosen))
            except ValueError:
                self._planned_bpm = 96
            setup_decisions_so_far[key] = self._planned_bpm
        elif key == "rh_clef":
            self._planned_rh_clef = chosen
        elif key == "lh_clef":
            self._planned_lh_clef = chosen
        elif key == "pickup_measure":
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
        elif key == "opening_dynamic":
            self._planned_opening_dynamic = chosen

    def _run_setup_stage(self) -> None:
        """Execute 4-layer top-down setup preserving parent->child dependencies."""
        setup_layers: list[list[DecisionQuestion]] = [
            # Step 1: Key signature
            [
                DecisionQuestion(
                    key="key_signature",
                    qtype="choice",
                    instructions="What key should this musical composition use?",
                    criteria=dict(_KEY_SIGNATURE_CRITERIA),
                ),
            ],
            # Step 2: Musical style (seeing key)
            [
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
            ],
            # Step 3: Batched meter + tempo (seeing key + style)
            [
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
            ],
            # Step 4: Batched clefs + pickup + dynamic (seeing key + style + meter + tempo)
            [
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
            ],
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

        for layer_questions in setup_layers:
            setup_state = self._planned_state_context()
            setup_state["setup_decisions_so_far"] = dict(setup_decisions_so_far)
            answers = self._ask("Setup", layer_questions, state_override=setup_state)
            for question in layer_questions:
                chosen = self._select_choice(
                    answers, question.key, question.criteria, defaults[question.key]
                )
                self._apply_setup_choice(question.key, chosen, setup_decisions_so_far)

    def _pitch_criteria_for_hand(self, hand: str) -> dict[str, str]:
        clef = self._planned_lh_clef if hand == "LH" else self._planned_rh_clef
        return _TREBLE_PITCH_CRITERIA if clef == "Treble" else _BASS_PITCH_CRITERIA

    @staticmethod
    def _valid_onset_mode_criteria(hand: str, free_count: int) -> dict[str, str]:
        hand_word = _HAND_NAMES.get(hand, hand.lower())
        criteria: dict[str, str] = {
            "one_finger": f"Play one note with a single {hand_word}-hand finger",
        }
        if free_count >= 2:
            criteria["chord"] = f"Play a chord with the {hand_word} hand"
            criteria["individual_fingers"] = (
                f"Choose individual {hand_word}-hand fingers to play"
            )
        return criteria

    @staticmethod
    def _valid_chord_quality_criteria(free_count: int) -> dict[str, str]:
        criteria: dict[str, str] = {}
        for quality, intervals in _CHORD_INTERVALS.items():
            if len(intervals) <= free_count:
                criteria[quality] = _CHORD_QUALITY_LABELS.get(quality, quality)
        return criteria

    @staticmethod
    def _select_chord_fingers(
        hand: str,
        free_fingers: list[int],
        count: int,
    ) -> list[int]:
        """Pick `count` free fingers ordered anatomically left-to-right (LH 5..1, RH 1..5)."""
        if count <= 0 or not free_fingers:
            return []
        if count >= len(free_fingers):
            return list(free_fingers)

        preferred_grips: dict[tuple[str, int], tuple[int, ...]] = {
            ("LH", 4): (5, 3, 2, 1),
            ("LH", 3): (5, 3, 1),
            ("LH", 2): (5, 1),
            ("RH", 4): (1, 2, 3, 5),
            ("RH", 3): (1, 3, 5),
            ("RH", 2): (1, 5),
        }
        grip = preferred_grips.get((hand, count))
        free_set = set(free_fingers)
        if grip is not None and set(grip).issubset(free_set):
            return list(grip)
        return list(free_fingers[:count])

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
        """Select fingers via linearity-of-expectation when all individual fingers fell below 0.5."""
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
                with self._rng_lock:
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

    @staticmethod
    def _assign_ergonomic_finger(
        hand: str,
        target_midi: int,
        free_fingers: list[int],
        last_midi: int | None = None,
        last_finger: int | None = None,
    ) -> int:
        """Assign the ergonomically closest free finger for a one_finger onset."""
        if not free_fingers:
            return 1 if hand == "RH" else 5
        if len(free_fingers) == 1:
            return free_fingers[0]

        if last_midi is not None and last_finger is not None:
            semitone_diff = target_midi - last_midi
            if semitone_diff == 0 and last_finger in free_fingers:
                return last_finger
            delta_fingers = semitone_diff / 2.5
            raw_ideal = (
                last_finger + delta_fingers
                if hand == "RH"
                else last_finger - delta_fingers
            )
            ideal_finger = max(1, min(5, int(round(raw_ideal))))
        else:
            if hand == "RH":
                if target_midi <= 64:
                    ideal_finger = 1
                elif target_midi <= 67:
                    ideal_finger = 2
                elif target_midi <= 72:
                    ideal_finger = 3
                elif target_midi <= 76:
                    ideal_finger = 4
                else:
                    ideal_finger = 5
            else:
                if target_midi <= 43:
                    ideal_finger = 5
                elif target_midi <= 48:
                    ideal_finger = 4
                elif target_midi <= 53:
                    ideal_finger = 3
                elif target_midi <= 57:
                    ideal_finger = 2
                else:
                    ideal_finger = 1

        return min(free_fingers, key=lambda f: (abs(f - ideal_finger), abs(f - 3)))

    @staticmethod
    def _build_measure_grid_questions(
        measure: int,
        beat_nums: list[int],
    ) -> list[DecisionQuestion]:
        """Build Call 1 Measure Rhythm Grid (16 beat masks per beat/hand) & Pedals."""
        questions: list[DecisionQuestion] = []
        for b in beat_nums:
            questions.append(
                DecisionQuestion(
                    key=f"lh_b{b}_mask",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what 16th-note onset pattern should the left hand play on beat {b} of measure {measure}?"
                    ),
                    criteria=dict(_BEAT_16TH_MASK_CRITERIA),
                )
            )
            questions.append(
                DecisionQuestion(
                    key=f"rh_b{b}_mask",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what 16th-note onset pattern should the right hand play on beat {b} of measure {measure}?"
                    ),
                    criteria=dict(_BEAT_16TH_MASK_CRITERIA),
                )
            )
        questions.extend(
            [
                DecisionQuestion(
                    key="sustain_pedal",
                    qtype="choice",
                    instructions=(
                        "Given what has been played so far in this composition, "
                        "what should the right foot do with the sustain pedal?"
                    ),
                    criteria=dict(_SUSTAIN_PEDAL_CRITERIA),
                ),
                DecisionQuestion(
                    key="soft_pedal",
                    qtype="choice",
                    instructions=(
                        "Given what has been played so far in this composition, "
                        "what should the left foot do with the soft pedal?"
                    ),
                    criteria=dict(_SOFT_PEDAL_CRITERIA),
                ),
            ]
        )
        return questions

    def _consume_speculative_measure_prefetch(
        self,
        measure: int,
        start_beat: float,
        ticks_in_bar: int,
        grid_questions: list[DecisionQuestion],
    ) -> dict[str, DecisionAnswer] | None:
        with self._spec_lock:
            fut = self._spec_measure_future
            meta = self._spec_measure_meta
            cancel_ev = self._spec_measure_cancel_event
            self._spec_measure_future = None
            self._spec_measure_meta = None
            self._spec_measure_cancel_event = None

        if fut is None or meta is None:
            return None

        matches = (
            meta.get("measure") == measure
            and abs(float(meta.get("start_beat", -1.0)) - start_beat) < 1e-4
            and meta.get("ticks_in_bar") == ticks_in_bar
            and meta.get("total_ticks") == len(self._planned_abc_ticks)
        )
        if not matches:
            if cancel_ev is not None:
                cancel_ev.set()
            fut.cancel()
            return None

        self._check_stopped()
        try:
            response = fut.result()
        except _StoppedSignal:
            if self._stop_event.is_set():
                raise
            return None
        except DecisionModelError:
            if self._stop_event.is_set():
                raise _StoppedSignal()
            raise

        self._check_stopped()
        answers = response.answers or {}
        self._record_decision_trace("Measure Grid & Pedals", grid_questions, answers)
        return answers

    def _plan_hand_measure(
        self,
        hand: str,
        measure: int,
        onsets: list[int],
        slot_info: list[tuple[int, int, str, float]],
        base_decisions: list[dict[str, Any]],
        initial_active_notes: list[ActiveNote],
        rejected_attempts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Plan all onsets of one hand for the full measure (Calls A, B, C)."""
        if not onsets:
            return {
                "hand": hand,
                "onsets": [],
                "onset_plans": {},
                "articulation": "legato",
                "dynamic": self._planned_opening_dynamic,
                "new_decisions": [],
            }

        stage = "Left Hand" if hand == "LH" else "Right Hand"
        hand_word = _HAND_NAMES.get(hand, hand.lower())
        h_low = hand.lower()
        hand_decisions = [dict(d) for d in base_decisions]
        base_len = len(hand_decisions)
        pitch_criteria = self._pitch_criteria_for_hand(hand)

        def _initial_free_at_tick(t: int) -> list[int]:
            elapsed = t * _SIXTEENTH_STEP_BEATS
            held = {
                n.finger
                for n in initial_active_notes
                if n.hand == hand
                and not n.sustained_by_pedal
                and n.remaining_beats > elapsed + 1e-6
            }
            return [f for f in _HAND_FINGER_ORDER[hand] if f not in held]

        def _initial_held_midis_at_tick(t: int) -> set[int]:
            elapsed = t * _SIXTEENTH_STEP_BEATS
            return {
                n.midi
                for n in initial_active_notes
                if n.hand == hand
                and not n.sustained_by_pedal
                and n.remaining_beats > elapsed + 1e-6
            }

        # Hand Call A: 1 batched call for all onset modes in this measure
        mode_qs: list[DecisionQuestion] = []
        mode_criteria_by_t: dict[int, dict[str, str]] = {}
        for t in onsets:
            free_t = _initial_free_at_tick(t)
            effective_free_count = len(free_t) if free_t else 5
            criteria_t = self._valid_onset_mode_criteria(hand, effective_free_count)
            mode_criteria_by_t[t] = criteria_t
            sub_lbl = slot_info[t][2]
            mode_qs.append(
                DecisionQuestion(
                    key=f"{h_low}_t{t}_mode",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what should the {hand_word} hand do on M{measure} {sub_lbl}?"
                    ),
                    criteria=criteria_t,
                )
            )

        mode_answers = self._ask(
            stage,
            mode_qs,
            state_override=self._make_measure_state(hand_decisions, rejected_attempts),
        )
        modes: dict[int, str] = {}
        for t in onsets:
            qkey = f"{h_low}_t{t}_mode"
            chosen_mode = self._select_choice(
                mode_answers, qkey, mode_criteria_by_t[t], "one_finger"
            )
            modes[t] = chosen_mode
            hand_decisions.append(
                {
                    "decision": qkey,
                    "hand": hand,
                    "tick_offset": t,
                    "subdivision": slot_info[t][2],
                    "answer": chosen_mode,
                }
            )

        # Hand Call B: sequential pitch/root walk across this hand's onsets
        onset_plans: dict[int, dict[str, Any]] = {}
        for t in onsets:
            sub_lbl = slot_info[t][2]
            mode_t = modes[t]
            free_t = _initial_free_at_tick(t)
            effective_free_t = free_t if free_t else list(_HAND_FINGER_ORDER[hand])

            if mode_t == "chord" and len(effective_free_t) >= 2:
                root_q = DecisionQuestion(
                    key=f"{h_low}_t{t}_chord_root",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what starting root note should the {hand_word} chord use on M{measure} {sub_lbl}?"
                    ),
                    criteria=pitch_criteria,
                )
                root_answers = self._ask(
                    stage,
                    [root_q],
                    state_override=self._make_measure_state(
                        hand_decisions, rejected_attempts
                    ),
                )
                root_ans = root_answers.get(root_q.key)
                root_name = self._select_choice(
                    root_answers, root_q.key, pitch_criteria
                )
                root_midi = note_name_to_midi(root_name)
                root_name = midi_to_note_name(root_midi)
                root_abc = note_name_to_abc(root_name, self._planned_key_signature)
                hand_decisions.append(
                    {
                        "decision": root_q.key,
                        "hand": hand,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": root_name,
                        "abc": root_abc,
                        "midi": root_midi,
                    }
                )
                onset_plans[t] = {
                    "mode": "chord",
                    "root_midi": root_midi,
                    "root_name": root_name,
                    "root_ans": root_ans,
                    "free_count": len(effective_free_t),
                }
            elif mode_t == "individual_fingers" and len(effective_free_t) >= 2:
                play_qs = [
                    DecisionQuestion(
                        key=f"{h_low}_t{t}_f{finger}_play",
                        qtype="noul",
                        instructions=(
                            f"Given what has been played so far in this composition, "
                            f"should the {self._human_finger_name(hand, finger)} play on M{measure} {sub_lbl}?"
                        ),
                        criteria=dict(_FINGER_PLAY_CRITERIA),
                    )
                    for finger in effective_free_t
                ]
                play_answers = self._ask(
                    stage,
                    play_qs,
                    state_override=self._make_measure_state(
                        hand_decisions, rejected_attempts
                    ),
                )
                finger_play_ans: dict[int, DecisionAnswer | None] = {}
                finger_probs: dict[int, float] = {}
                chosen_fingers: list[int] = []
                for finger in effective_free_t:
                    qkey = f"{h_low}_t{t}_f{finger}_play"
                    f_ans = play_answers.get(qkey)
                    finger_play_ans[finger] = f_ans
                    f_plays, f_prob = self._select_finger_play(f_ans)
                    finger_probs[finger] = f_prob
                    hand_decisions.append(
                        {
                            "decision": qkey,
                            "hand": hand,
                            "tick_offset": t,
                            "subdivision": sub_lbl,
                            "finger": finger,
                            "answer": "yes" if f_plays else "no",
                            "probability": round(f_prob, 4),
                        }
                    )
                    if f_plays:
                        chosen_fingers.append(finger)

                if not chosen_fingers:
                    chosen_fingers = self._select_fallback_fingers(
                        hand, effective_free_t, finger_probs
                    )

                slot_used_midis = _initial_held_midis_at_tick(t)
                pitch_by_f: dict[int, tuple[int, str]] = {}
                pitch_ans_by_f: dict[int, DecisionAnswer | None] = {}
                for idx_f, finger in enumerate(chosen_fingers):
                    human_finger = self._human_finger_name(hand, finger)
                    pitch_q = DecisionQuestion(
                        key=f"{h_low}_t{t}_f{finger}_pitch",
                        qtype="choice",
                        instructions=(
                            f"Given what has been played so far in this composition, "
                            f"what note should the {human_finger} play on M{measure} {sub_lbl}?"
                        ),
                        criteria=pitch_criteria,
                    )
                    pitch_answers = self._ask(
                        stage,
                        [pitch_q],
                        state_override=self._make_measure_state(
                            hand_decisions, rejected_attempts
                        ),
                    )
                    p_ans = pitch_answers.get(pitch_q.key)
                    p_name = self._select_choice(
                        pitch_answers, pitch_q.key, pitch_criteria
                    )
                    midi = note_name_to_midi(p_name)
                    if midi in slot_used_midis:
                        midi = self._pick_harmonious_fallback(
                            midi,
                            pitch_criteria,
                            slot_used_midis,
                            prefer_up=(idx_f > 0 or hand == "RH"),
                        )
                    p_name = midi_to_note_name(midi)
                    slot_used_midis.add(midi)
                    abc_pitch = note_name_to_abc(p_name, self._planned_key_signature)
                    hand_decisions.append(
                        {
                            "decision": pitch_q.key,
                            "hand": hand,
                            "tick_offset": t,
                            "subdivision": sub_lbl,
                            "finger": finger,
                            "answer": p_name,
                            "abc": abc_pitch,
                            "midi": midi,
                        }
                    )
                    pitch_by_f[finger] = (midi, p_name)
                    pitch_ans_by_f[finger] = p_ans

                onset_plans[t] = {
                    "mode": "individual_fingers",
                    "chosen_fingers": chosen_fingers,
                    "finger_play_ans": finger_play_ans,
                    "pitch_by_f": pitch_by_f,
                    "pitch_ans_by_f": pitch_ans_by_f,
                }
            else:
                pitch_q = DecisionQuestion(
                    key=f"{h_low}_t{t}_pitch",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what note should the {hand_word} hand play on M{measure} {sub_lbl}?"
                    ),
                    criteria=pitch_criteria,
                )
                pitch_answers = self._ask(
                    stage,
                    [pitch_q],
                    state_override=self._make_measure_state(
                        hand_decisions, rejected_attempts
                    ),
                )
                p_ans = pitch_answers.get(pitch_q.key)
                p_name = self._select_choice(pitch_answers, pitch_q.key, pitch_criteria)
                midi = note_name_to_midi(p_name)
                p_name = midi_to_note_name(midi)
                abc_pitch = note_name_to_abc(p_name, self._planned_key_signature)
                hand_decisions.append(
                    {
                        "decision": pitch_q.key,
                        "hand": hand,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": p_name,
                        "abc": abc_pitch,
                        "midi": midi,
                    }
                )
                onset_plans[t] = {
                    "mode": "one_finger",
                    "midi": midi,
                    "note_name": p_name,
                    "pitch_ans": p_ans,
                }

        # Hand Call C: 1 SINGLE batched call for ALL remaining attributes in the measure
        callc_qs: list[DecisionQuestion] = []
        for t in onsets:
            sub_lbl = slot_info[t][2]
            plan_t = onset_plans[t]
            m_t = plan_t["mode"]
            if m_t == "chord":
                qual_criteria = self._valid_chord_quality_criteria(plan_t["free_count"])
                plan_t["quality_criteria"] = qual_criteria
                callc_qs.extend(
                    [
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_chord_quality",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what chord quality should the {hand_word} hand play on M{measure} {sub_lbl}?"
                            ),
                            criteria=qual_criteria,
                        ),
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_chord_inversion",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what inversion should the {hand_word} chord use on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_CHORD_INVERSION_CRITERIA),
                        ),
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_chord_style",
                            qtype="choice",
                            instructions=(
                                f"How should the {hand_word} hand play the chord on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_HAND_ACTION_CRITERIA),
                        ),
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_duration",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what duration should the {hand_word} chord hold on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_DURATION_CRITERIA),
                        ),
                    ]
                )
            elif m_t == "one_finger":
                callc_qs.append(
                    DecisionQuestion(
                        key=f"{h_low}_t{t}_duration",
                        qtype="choice",
                        instructions=(
                            f"Given what has been played so far in this composition, "
                            f"what duration should the {hand_word} note hold on M{measure} {sub_lbl}?"
                        ),
                        criteria=dict(_DURATION_CRITERIA),
                    )
                )
            else:
                chosen_fingers = plan_t["chosen_fingers"]
                for finger in chosen_fingers:
                    human_finger = self._human_finger_name(hand, finger)
                    callc_qs.append(
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_f{finger}_duration",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what duration should the {human_finger} hold on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_DURATION_CRITERIA),
                        )
                    )
                if len(chosen_fingers) >= 2:
                    callc_qs.append(
                        DecisionQuestion(
                            key=f"{h_low}_t{t}_action",
                            qtype="choice",
                            instructions=(
                                f"How should the {hand_word} hand play the notes on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_HAND_ACTION_CRITERIA),
                        )
                    )

        callc_qs.extend(
            [
                DecisionQuestion(
                    key=f"{h_low}_articulation",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what articulation should the {hand_word} hand use in measure {measure}?"
                    ),
                    criteria=dict(_ARTICULATION_CRITERIA),
                ),
                DecisionQuestion(
                    key=f"{h_low}_dynamic",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what dynamic should the {hand_word} hand use in measure {measure}?"
                    ),
                    criteria=dict(_DYNAMIC_CRITERIA),
                ),
            ]
        )

        callc_answers = self._ask(
            stage,
            callc_qs,
            state_override=self._make_measure_state(hand_decisions, rejected_attempts),
        )

        articulation = self._select_choice(
            callc_answers, f"{h_low}_articulation", _ARTICULATION_CRITERIA, "legato"
        )
        dynamic = self._select_choice(
            callc_answers,
            f"{h_low}_dynamic",
            _DYNAMIC_VELOCITY,
            self._planned_opening_dynamic,
        )

        for t in onsets:
            sub_lbl = slot_info[t][2]
            plan_t = onset_plans[t]
            m_t = plan_t["mode"]
            if m_t == "chord":
                qual_criteria = plan_t["quality_criteria"]
                quality = self._select_choice(
                    callc_answers, f"{h_low}_t{t}_chord_quality", qual_criteria, "major"
                )
                inversion = self._select_choice(
                    callc_answers,
                    f"{h_low}_t{t}_chord_inversion",
                    _CHORD_INVERSION_CRITERIA,
                    "root_position",
                )
                chord_style = self._select_choice(
                    callc_answers,
                    f"{h_low}_t{t}_chord_style",
                    _HAND_ACTION_CRITERIA,
                    "chord_block",
                )
                dur_key = self._select_choice(
                    callc_answers, f"{h_low}_t{t}_duration", _DURATION_BEATS, "quarter"
                )
                plan_t["quality"] = quality
                plan_t["quality_ans"] = callc_answers.get(f"{h_low}_t{t}_chord_quality")
                plan_t["inversion"] = inversion
                plan_t["inv_ans"] = callc_answers.get(f"{h_low}_t{t}_chord_inversion")
                plan_t["chord_style"] = chord_style
                plan_t["style_ans"] = callc_answers.get(f"{h_low}_t{t}_chord_style")
                plan_t["dur_key"] = dur_key
                plan_t["dur_ans"] = callc_answers.get(f"{h_low}_t{t}_duration")
                hand_decisions.extend(
                    [
                        {
                            "decision": f"{h_low}_t{t}_chord_quality",
                            "hand": hand,
                            "tick_offset": t,
                            "answer": quality,
                        },
                        {
                            "decision": f"{h_low}_t{t}_chord_inversion",
                            "hand": hand,
                            "tick_offset": t,
                            "answer": inversion,
                        },
                        {
                            "decision": f"{h_low}_t{t}_chord_style",
                            "hand": hand,
                            "tick_offset": t,
                            "answer": chord_style,
                        },
                        {
                            "decision": f"{h_low}_t{t}_duration",
                            "hand": hand,
                            "tick_offset": t,
                            "answer": dur_key,
                            "duration_beats": _DURATION_BEATS[dur_key],
                        },
                    ]
                )
            elif m_t == "one_finger":
                dur_key = self._select_choice(
                    callc_answers, f"{h_low}_t{t}_duration", _DURATION_BEATS, "quarter"
                )
                plan_t["dur_key"] = dur_key
                plan_t["dur_ans"] = callc_answers.get(f"{h_low}_t{t}_duration")
                hand_decisions.append(
                    {
                        "decision": f"{h_low}_t{t}_duration",
                        "hand": hand,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": dur_key,
                        "duration_beats": _DURATION_BEATS[dur_key],
                    }
                )
            else:
                dur_by_f: dict[int, str] = {}
                dur_ans_by_f: dict[int, DecisionAnswer | None] = {}
                for finger in plan_t["chosen_fingers"]:
                    d_key = f"{h_low}_t{t}_f{finger}_duration"
                    d_val = self._select_choice(
                        callc_answers, d_key, _DURATION_BEATS, "quarter"
                    )
                    dur_by_f[finger] = d_val
                    dur_ans_by_f[finger] = callc_answers.get(d_key)
                    hand_decisions.append(
                        {
                            "decision": d_key,
                            "hand": hand,
                            "tick_offset": t,
                            "finger": finger,
                            "answer": d_val,
                            "duration_beats": _DURATION_BEATS[d_val],
                        }
                    )
                if len(plan_t["chosen_fingers"]) >= 2:
                    a_key = f"{h_low}_t{t}_action"
                    action_val = self._select_choice(
                        callc_answers, a_key, _HAND_ACTION_CRITERIA, "chord_block"
                    )
                    action_ans = callc_answers.get(a_key)
                    hand_decisions.append(
                        {
                            "decision": a_key,
                            "hand": hand,
                            "tick_offset": t,
                            "answer": action_val,
                        }
                    )
                else:
                    action_val = "single_note"
                    action_ans = None
                plan_t["dur_by_f"] = dur_by_f
                plan_t["dur_ans_by_f"] = dur_ans_by_f
                plan_t["action"] = action_val
                plan_t["action_ans"] = action_ans

        hand_decisions.extend(
            [
                {"decision": f"{h_low}_articulation", "hand": hand, "answer": articulation},
                {"decision": f"{h_low}_dynamic", "hand": hand, "answer": dynamic},
            ]
        )

        return {
            "hand": hand,
            "onsets": onsets,
            "onset_plans": onset_plans,
            "articulation": articulation,
            "dynamic": dynamic,
            "new_decisions": hand_decisions[base_len:],
        }

    def _render_measure_abc_snippet(
        self,
        cand_abc_ticks: list[dict[str, Any]],
        pedals: dict[str, bool],
    ) -> str:
        """Render a candidate measure's ticks into a compact standard ABC 2.1 snippet."""
        abc_res = render_abc_score(
            self._abc_header_dict(),
            cand_abc_ticks,
            max_beats=max(8, (len(cand_abc_ticks) + 3) // 4 + 2),
            max_chars=4096,
        )
        v1_bars: list[str] = []
        v2_bars: list[str] = []
        for line in str(abc_res.get("abc") or "").splitlines():
            if line.startswith("[V:1] "):
                v1_bars.append(line[len("[V:1] ") :].strip())
            elif line.startswith("[V:2] "):
                v2_bars.append(line[len("[V:2] ") :].strip())
        v1_str = " ".join(v1_bars).rstrip(" |").strip() or "z"
        v2_str = " ".join(v2_bars).rstrip(" |").strip() or "z"
        snippet = f"V:1: {v1_str} | V:2: {v2_str}"

        sustain = bool(pedals.get("sustain", False))
        soft = bool(pedals.get("soft", False))
        if sustain and soft:
            snippet += " | Ped. (una corda)"
        elif sustain:
            snippet += " | Ped."
        elif soft:
            snippet += " | una corda"
        return snippet

    @staticmethod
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

    def _simulate_measure_candidate(
        self,
        measure: int,
        ticks_in_bar: int,
        slot_info: list[tuple[int, int, str, float]],
        sustain_choice: str,
        soft_choice: str,
        lh_plan: dict[str, Any],
        rh_plan: dict[str, Any],
        variant_rank: int = 0,
    ) -> dict[str, Any]:
        """Purely simulate an entire measure across all 16th ticks without mutating real state."""
        beats_in_bar = _TIME_SIG_BEATS.get(self._planned_time_signature, 4.0)
        sim_pedals = PedalState(
            sustain=self._planned_pedals.sustain,
            soft=self._planned_pedals.soft,
        )
        sim_active: list[ActiveNote] = [replace(n) for n in self._planned_active_notes]
        if sustain_choice == "up":
            sim_pedals.sustain = False
            sim_active = [n for n in sim_active if not n.sustained_by_pedal]
        elif sustain_choice == "re_pedal":
            sim_active = [n for n in sim_active if not n.sustained_by_pedal]
            sim_pedals.sustain = True
        else:
            sim_pedals.sustain = True
        sim_pedals.soft = soft_choice == "down"

        sim_recent = list(self._planned_recent_notes)
        last_lh_action = self._planned_last_lh_action
        last_rh_action = self._planned_last_rh_action
        last_hand_pos: dict[str, tuple[int, int] | None] = {"LH": None, "RH": None}
        for n in sim_active:
            if not n.sustained_by_pedal:
                last_hand_pos[n.hand] = (n.midi, n.finger)

        hand_plans = {"LH": lh_plan, "RH": rh_plan}
        sim_ticks: list[dict[str, Any]] = []
        cand_abc_ticks: list[dict[str, Any]] = []
        last_tick_measure = measure
        last_tick_beat = slot_info[0][3] if slot_info else self._planned_beat

        for t in range(ticks_in_bar):
            beat_num, sub_idx, sub_label, tick_beat = slot_info[t]
            slot_notes: list[dict[str, Any]] = []
            slot_styles: dict[str, str] = {"LH": "rest", "RH": "rest"}
            slot_span_rolled: dict[str, bool] = {"LH": False, "RH": False}

            for hand in ("LH", "RH"):
                h_plan = hand_plans[hand]
                onset_plan = h_plan["onset_plans"].get(t)
                if onset_plan is None:
                    has_held = any(
                        n.hand == hand and not n.sustained_by_pedal for n in sim_active
                    )
                    slot_styles[hand] = "holding" if has_held else "rest"
                    continue

                vel = _DYNAMIC_VELOCITY.get(
                    str(h_plan["dynamic"]),
                    _DYNAMIC_VELOCITY.get(self._planned_opening_dynamic, 72),
                )
                artic = str(h_plan["articulation"])
                pitch_criteria = self._pitch_criteria_for_hand(hand)
                held_fingers_now = {
                    n.finger
                    for n in sim_active
                    if n.hand == hand and not n.sustained_by_pedal
                }
                free_fingers_now = [
                    f for f in _HAND_FINGER_ORDER[hand] if f not in held_fingers_now
                ]
                effective_free = free_fingers_now or list(_HAND_FINGER_ORDER[hand])
                used_midis_now = {
                    n.midi
                    for n in sim_active
                    if n.hand == hand and not n.sustained_by_pedal
                }

                o_mode = onset_plan["mode"]
                if o_mode == "chord":
                    qual_criteria = onset_plan["quality_criteria"]
                    ranked_roots = self._ranked_options(
                        onset_plan["root_ans"], pitch_criteria, onset_plan["root_name"]
                    )
                    ranked_quals = self._ranked_options(
                        onset_plan["quality_ans"], qual_criteria, onset_plan["quality"]
                    )
                    ranked_invs = self._ranked_options(
                        onset_plan["inv_ans"],
                        _CHORD_INVERSION_CRITERIA,
                        onset_plan["inversion"],
                    )
                    ranked_styles = self._ranked_options(
                        onset_plan["style_ans"],
                        _HAND_ACTION_CRITERIA,
                        onset_plan["chord_style"],
                    )
                    ranked_durs = self._ranked_options(
                        onset_plan["dur_ans"], _DURATION_BEATS, onset_plan["dur_key"]
                    )

                    if variant_rank == 0:
                        c_root_midi = int(onset_plan["root_midi"])
                        c_quality = str(onset_plan["quality"])
                        c_inv = str(onset_plan["inversion"])
                        c_style = str(onset_plan["chord_style"])
                        c_dur_key = str(onset_plan["dur_key"])
                    else:
                        alt_combos: list[tuple[int, str, str]] = []
                        for q_alt in ranked_quals[1:]:
                            alt_combos.append(
                                (
                                    int(onset_plan["root_midi"]),
                                    q_alt,
                                    str(onset_plan["inversion"]),
                                )
                            )
                        for r_alt in ranked_roots[1:]:
                            alt_combos.append(
                                (
                                    note_name_to_midi(r_alt),
                                    str(onset_plan["quality"]),
                                    str(onset_plan["inversion"]),
                                )
                            )
                        for inv_alt in ranked_invs[1:]:
                            alt_combos.append(
                                (
                                    int(onset_plan["root_midi"]),
                                    str(onset_plan["quality"]),
                                    inv_alt,
                                )
                            )
                        combo_idx = variant_rank - 1
                        if combo_idx < len(alt_combos):
                            c_root_midi, c_quality, c_inv = alt_combos[combo_idx]
                        else:
                            tried_roots = {
                                note_name_to_midi(r)
                                for r in ranked_roots
                                if r in pitch_criteria
                            }
                            c_root_midi = self._pick_harmonious_fallback(
                                int(onset_plan["root_midi"]),
                                pitch_criteria,
                                tried_roots,
                                prefer_up=(variant_rank % 2 == 1),
                            )
                            c_quality = ranked_quals[0]
                            c_inv = ranked_invs[0]
                        c_style = ranked_styles[
                            min(variant_rank, len(ranked_styles) - 1)
                        ]
                        c_dur_key = ranked_durs[min(variant_rank, len(ranked_durs) - 1)]

                    c_dur_beats = _DURATION_BEATS[c_dur_key]
                    c_pitches = build_chord_pitches(
                        root_midi=c_root_midi,
                        quality=c_quality,
                        inversion=c_inv,
                        max_notes=len(effective_free),
                    )
                    c_fingers = self._select_chord_fingers(
                        hand, effective_free, len(c_pitches)
                    )
                    hand_slot_notes: list[dict[str, Any]] = []
                    for finger, midi in zip(c_fingers, c_pitches):
                        hand_slot_notes.append(
                            {
                                "midi": midi,
                                "note_name": midi_to_note_name(midi),
                                "hand": hand,
                                "finger": finger,
                                "duration_beats": c_dur_beats,
                                "velocity": vel,
                                "articulation": artic,
                            }
                        )
                    all_hand_midis = [n["midi"] for n in hand_slot_notes] + [
                        n.midi
                        for n in sim_active
                        if n.hand == hand and not n.sustained_by_pedal
                    ]
                    span = (
                        (max(all_hand_midis) - min(all_hand_midis))
                        if len(all_hand_midis) >= 2
                        else 0
                    )
                    is_span_rolled = c_style == "chord_block" and span > 12
                    eff_style = (
                        "chord_roll"
                        if (c_style == "chord_roll" or is_span_rolled)
                        and len(hand_slot_notes) >= 2
                        else (
                            "single_note"
                            if len(hand_slot_notes) == 1
                            else "chord_block"
                        )
                    )
                    slot_styles[hand] = eff_style
                    slot_span_rolled[hand] = is_span_rolled
                    slot_notes.extend(hand_slot_notes)
                    if hand_slot_notes:
                        last_hand_pos[hand] = (
                            hand_slot_notes[-1]["midi"],
                            hand_slot_notes[-1]["finger"],
                        )

                elif o_mode == "one_finger":
                    ranked_pitches = self._ranked_options(
                        onset_plan["pitch_ans"], pitch_criteria, onset_plan["note_name"]
                    )
                    ranked_durs = self._ranked_options(
                        onset_plan["dur_ans"], _DURATION_BEATS, onset_plan["dur_key"]
                    )
                    if variant_rank == 0:
                        midi = int(onset_plan["midi"])
                        dur_key = str(onset_plan["dur_key"])
                    else:
                        if variant_rank < len(ranked_pitches):
                            midi = note_name_to_midi(ranked_pitches[variant_rank])
                        else:
                            exclude = {
                                note_name_to_midi(p)
                                for p in ranked_pitches
                                if p in pitch_criteria
                            } | used_midis_now
                            midi = self._pick_harmonious_fallback(
                                int(onset_plan["midi"]),
                                pitch_criteria,
                                exclude,
                                prefer_up=(variant_rank % 2 == 1),
                            )
                        dur_key = ranked_durs[min(variant_rank, len(ranked_durs) - 1)]
                    dur_beats = _DURATION_BEATS[dur_key]
                    prev_pos = last_hand_pos.get(hand)
                    assigned_finger = self._assign_ergonomic_finger(
                        hand=hand,
                        target_midi=midi,
                        free_fingers=effective_free,
                        last_midi=prev_pos[0] if prev_pos else None,
                        last_finger=prev_pos[1] if prev_pos else None,
                    )
                    slot_notes.append(
                        {
                            "midi": midi,
                            "note_name": midi_to_note_name(midi),
                            "hand": hand,
                            "finger": assigned_finger,
                            "duration_beats": dur_beats,
                            "velocity": vel,
                            "articulation": artic,
                        }
                    )
                    slot_styles[hand] = "single_note"
                    last_hand_pos[hand] = (midi, assigned_finger)

                else:  # individual_fingers
                    chosen_fingers = list(onset_plan["chosen_fingers"])
                    hand_slot_notes = []
                    for pos_f, finger in enumerate(chosen_fingers):
                        base_midi, base_name = onset_plan["pitch_by_f"][finger]
                        ranked_pitches = self._ranked_options(
                            onset_plan["pitch_ans_by_f"].get(finger),
                            pitch_criteria,
                            base_name,
                        )
                        ranked_durs = self._ranked_options(
                            onset_plan["dur_ans_by_f"].get(finger),
                            _DURATION_BEATS,
                            onset_plan["dur_by_f"][finger],
                        )
                        if variant_rank == 0:
                            midi = base_midi
                            dur_key = onset_plan["dur_by_f"][finger]
                        else:
                            if variant_rank < len(ranked_pitches):
                                midi = note_name_to_midi(ranked_pitches[variant_rank])
                            else:
                                exclude = {
                                    note_name_to_midi(p)
                                    for p in ranked_pitches
                                    if p in pitch_criteria
                                } | used_midis_now
                                midi = self._pick_harmonious_fallback(
                                    base_midi,
                                    pitch_criteria,
                                    exclude,
                                    prefer_up=(variant_rank % 2 == 1),
                                )
                            if midi in used_midis_now:
                                midi = self._pick_harmonious_fallback(
                                    midi,
                                    pitch_criteria,
                                    used_midis_now,
                                    prefer_up=(pos_f > 0),
                                )
                            dur_key = ranked_durs[
                                min(variant_rank, len(ranked_durs) - 1)
                            ]
                        used_midis_now.add(midi)
                        hand_slot_notes.append(
                            {
                                "midi": midi,
                                "note_name": midi_to_note_name(midi),
                                "hand": hand,
                                "finger": finger,
                                "duration_beats": _DURATION_BEATS[dur_key],
                                "velocity": vel,
                                "articulation": artic,
                            }
                        )
                    self._align_pitches_anatomically(hand_slot_notes)
                    ranked_actions = self._ranked_options(
                        onset_plan["action_ans"],
                        _HAND_ACTION_CRITERIA,
                        onset_plan["action"],
                    )
                    act_style = (
                        onset_plan["action"]
                        if variant_rank == 0 or len(hand_slot_notes) < 2
                        else ranked_actions[min(variant_rank, len(ranked_actions) - 1)]
                    )
                    all_hand_midis = [n["midi"] for n in hand_slot_notes] + [
                        n.midi
                        for n in sim_active
                        if n.hand == hand and not n.sustained_by_pedal
                    ]
                    span = (
                        (max(all_hand_midis) - min(all_hand_midis))
                        if len(all_hand_midis) >= 2
                        else 0
                    )
                    is_span_rolled = act_style == "chord_block" and span > 12
                    eff_style = (
                        "chord_roll"
                        if (act_style == "chord_roll" or is_span_rolled)
                        and len(hand_slot_notes) >= 2
                        else (
                            "single_note"
                            if len(hand_slot_notes) == 1
                            else "chord_block"
                        )
                    )
                    slot_styles[hand] = eff_style
                    slot_span_rolled[hand] = is_span_rolled
                    slot_notes.extend(hand_slot_notes)
                    if hand_slot_notes:
                        last_hand_pos[hand] = (
                            hand_slot_notes[-1]["midi"],
                            hand_slot_notes[-1]["finger"],
                        )

            if slot_notes:
                slot_notes = self._resolve_slot_finger_conflicts(
                    slot_notes, active_notes=sim_active
                )
                self._align_pitches_anatomically(slot_notes)

            pre_existing = [replace(n) for n in sim_active]
            new_midis = {n["midi"] for n in slot_notes}
            new_hf = {(n["hand"], int(n["finger"])) for n in slot_notes}
            sim_active = [
                n
                for n in sim_active
                if n.midi not in new_midis
                and (n.sustained_by_pedal or (n.hand, n.finger) not in new_hf)
            ]

            newly_struck: list[ActiveNote] = []
            for hand in ("LH", "RH"):
                for item in sorted(
                    (n for n in slot_notes if n["hand"] == hand),
                    key=lambda x: x["midi"],
                ):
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
                    sim_active.append(active)
                    newly_struck.append(active)
                    sim_recent.append(active.note_name)
            sim_recent = sim_recent[-16:]

            lh_cnt = sum(1 for n in newly_struck if n.hand == "LH")
            rh_cnt = sum(1 for n in newly_struck if n.hand == "RH")
            lh_rolled = (
                slot_styles["LH"] == "chord_roll" and lh_cnt >= 2
            ) or slot_span_rolled["LH"]
            rh_rolled = (
                slot_styles["RH"] == "chord_roll" and rh_cnt >= 2
            ) or slot_span_rolled["RH"]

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

            if lh_cnt == 0:
                lh_technique = (
                    "holding"
                    if any(
                        n.hand == "LH" and not n.sustained_by_pedal for n in sim_active
                    )
                    else "rest"
                )
                last_lh_action = "hold_or_rest"
            elif lh_rolled and lh_cnt >= 2:
                lh_technique = "chord_roll"
                last_lh_action = "chord_roll"
            elif lh_cnt == 1:
                lh_technique = "single_note"
                last_lh_action = "single_note"
            else:
                lh_technique = slot_styles["LH"]
                last_lh_action = slot_styles["LH"]

            if rh_cnt == 0:
                rh_technique = (
                    "holding"
                    if any(
                        n.hand == "RH" and not n.sustained_by_pedal for n in sim_active
                    )
                    else "rest"
                )
                last_rh_action = "hold_or_rest"
            elif rh_rolled and rh_cnt >= 2:
                rh_technique = "chord_roll"
                last_rh_action = "chord_roll"
            elif rh_cnt == 1:
                rh_technique = "single_note"
                last_rh_action = "single_note"
            else:
                rh_technique = slot_styles["RH"]
                last_rh_action = slot_styles["RH"]

            active_on_strike = [replace(n) for n in sim_active]
            pedals_on_strike = PedalState(
                sustain=sim_pedals.sustain,
                soft=sim_pedals.soft,
            )
            lh_free_on_strike = len(
                [
                    f
                    for f in _HAND_FINGER_ORDER["LH"]
                    if f
                    not in {
                        n.finger
                        for n in sim_active
                        if n.hand == "LH" and not n.sustained_by_pedal
                    }
                ]
            )
            rh_free_on_strike = len(
                [
                    f
                    for f in _HAND_FINGER_ORDER["RH"]
                    if f
                    not in {
                        n.finger
                        for n in sim_active
                        if n.hand == "RH" and not n.sustained_by_pedal
                    }
                ]
            )

            abc_tick = {
                "measure": measure,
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
                "lh_held": any(
                    n.hand == "LH" and not n.sustained_by_pedal for n in sim_active
                ),
                "rh_held": any(
                    n.hand == "RH" and not n.sustained_by_pedal for n in sim_active
                ),
            }
            cand_abc_ticks.append(abc_tick)

            beat_zero = round((tick_beat - 1.0) + _SIXTEENTH_STEP_BEATS, 6)
            tick_next_measure = measure + int(beat_zero // beats_in_bar)
            tick_next_beat = round((beat_zero % beats_in_bar) + 1.0, 4)

            next_active: list[ActiveNote] = []
            for note in sim_active:
                if note.sustained_by_pedal:
                    if sim_pedals.sustain:
                        next_active.append(note)
                    continue
                rem = round(
                    max(0.0, note.remaining_beats - _SIXTEENTH_STEP_BEATS), 6
                )
                if rem <= 1e-6 and not note.tied:
                    if sim_pedals.sustain:
                        note.sustained_by_pedal = True
                        next_active.append(note)
                else:
                    note.remaining_beats = rem
                    next_active.append(note)
            sim_active = next_active

            lh_free_after = len(
                [
                    f
                    for f in _HAND_FINGER_ORDER["LH"]
                    if f
                    not in {
                        n.finger
                        for n in sim_active
                        if n.hand == "LH" and not n.sustained_by_pedal
                    }
                ]
            )
            rh_free_after = len(
                [
                    f
                    for f in _HAND_FINGER_ORDER["RH"]
                    if f
                    not in {
                        n.finger
                        for n in sim_active
                        if n.hand == "RH" and not n.sustained_by_pedal
                    }
                ]
            )

            sim_ticks.append(
                {
                    "measure": measure,
                    "beat": round(tick_beat, 3),
                    "beat_num": beat_num,
                    "sub_idx": sub_idx,
                    "sub_label": sub_label,
                    "next_measure": tick_next_measure,
                    "next_beat": tick_next_beat,
                    "newly_struck": newly_struck,
                    "active_on_strike": active_on_strike,
                    "active_after_release": [replace(n) for n in sim_active],
                    "pedals_on_strike": pedals_on_strike,
                    "lh_free_on_strike": lh_free_on_strike,
                    "rh_free_on_strike": rh_free_on_strike,
                    "lh_free_after_release": lh_free_after,
                    "rh_free_after_release": rh_free_after,
                    "lh_technique": lh_technique,
                    "rh_technique": rh_technique,
                    "last_lh_action": last_lh_action,
                    "last_rh_action": last_rh_action,
                    "roll_frames": roll_frames,
                    "abc_tick": abc_tick,
                }
            )
            last_tick_measure = tick_next_measure
            last_tick_beat = tick_next_beat

        abc_snippet = self._render_measure_abc_snippet(
            cand_abc_ticks,
            {"sustain": sim_pedals.sustain, "soft": sim_pedals.soft},
        )
        summary_str = f"M{measure} | {abc_snippet}"
        notes_summary = [
            {
                "beat": st["sub_label"],
                "hand": n.hand,
                "finger": n.finger,
                "note": n.note_name,
                "duration_beats": n.duration_beats,
            }
            for st in sim_ticks
            for n in st["newly_struck"]
        ]
        summary_dict = {
            "measure": measure,
            "ticks": ticks_in_bar,
            "sustain_pedal": sustain_choice,
            "soft_pedal": soft_choice,
            "abc": abc_snippet,
            "notes": notes_summary,
            "summary": summary_str,
        }
        return {
            "key": f"candidate_{variant_rank + 1}",
            "index": variant_rank + 1,
            "sim_ticks": sim_ticks,
            "abc_ticks": cand_abc_ticks,
            "end_active": sim_active,
            "end_pedals": sim_pedals,
            "end_recent": sim_recent,
            "end_measure": last_tick_measure,
            "end_beat": last_tick_beat,
            "last_lh_action": last_lh_action,
            "last_rh_action": last_rh_action,
            "sustain_choice": sustain_choice,
            "soft_choice": soft_choice,
            "summary": summary_str,
            "summary_dict": summary_dict,
            "has_strikes": any(bool(st["newly_struck"]) for st in sim_ticks),
        }

    def _build_projected_state_after_measure(
        self,
        cand: dict[str, Any],
        max_remaining_steps: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build projected post-Candidate-1 ABC & Measure M+1 metadata for speculative prefetch."""
        sim_abc_ticks = list(self._planned_abc_ticks) + list(cand["abc_ticks"])
        max_beats = max(4, int(self._composition_context_max_beats))
        max_chars = max(512, int(self._composition_context_max_chars))
        abc_res = render_abc_score(
            self._abc_header_dict(),
            sim_abc_ticks,
            max_beats=max_beats,
            max_chars=max_chars,
        )
        comp_ctx = {
            "abc": abc_res["abc"],
            "total_ticks": abc_res["total_ticks"],
            "included_ticks": abc_res["included_ticks"],
            "total_beats": abc_res["total_beats"],
            "truncated": abc_res["truncated"],
            "max_beats": max_beats,
            "max_chars": max_chars,
        }
        abc_score = str(comp_ctx.get("abc") or "").strip()

        end_active: list[ActiveNote] = cand["end_active"]
        end_pedals: PedalState = cand["end_pedals"]
        next_measure = int(cand["end_measure"])
        next_beat = float(cand["end_beat"])
        next_sub_idx, next_sub_label = format_beat_subdivision(next_beat)

        def _free_list(h: str) -> list[int]:
            held = {
                n.finger
                for n in end_active
                if n.hand == h and not n.sustained_by_pedal
            }
            return [f for f in _HAND_FINGER_ORDER[h] if f not in held]

        def _fingers_state(h: str) -> dict[str, str]:
            held = {
                n.finger: n
                for n in end_active
                if n.hand == h and not n.sustained_by_pedal
            }
            return {
                f"f{f}": (
                    f"holding {held[f].note_name} ({round(held[f].remaining_beats, 2)}b)"
                    if f in held
                    else "free"
                )
                for f in _HAND_FINGER_ORDER[h]
            }

        free_lh = _free_list("LH")
        free_rh = _free_list("RH")

        beats_in_bar = _TIME_SIG_BEATS.get(self._planned_time_signature, 4.0)
        next_rem_beats = max(0.25, beats_in_bar - (next_beat - 1.0))
        next_full_ticks = max(1, int(round(next_rem_beats * 4)))
        cur_ticks = len(cand["abc_ticks"])
        if max_remaining_steps is not None:
            rem_after = max(1, int(max_remaining_steps) - cur_ticks)
            next_ticks_in_bar = min(next_full_ticks, rem_after)
        else:
            next_ticks_in_bar = next_full_ticks

        next_beat_nums = list(
            dict.fromkeys(
                max(
                    1,
                    int(
                        round(
                            round(next_beat + t * _SIXTEENTH_STEP_BEATS, 4)
                            - (
                                format_beat_subdivision(
                                    round(next_beat + t * _SIXTEENTH_STEP_BEATS, 4)
                                )[0]
                                * _SIXTEENTH_STEP_BEATS
                            )
                        )
                    ),
                )
                for t in range(next_ticks_in_bar)
            )
        )

        projected_state: dict[str, Any] = {
            "composition_played_so_far": abc_score,
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "musical_style": self._planned_musical_style,
            "lh_clef": self._planned_lh_clef,
            "rh_clef": self._planned_rh_clef,
            "opening_dynamic": self._planned_opening_dynamic,
            "pickup_measure": self._planned_pickup_measure,
            "measure": next_measure,
            "beat": round(next_beat, 2),
            "subdivision_index": next_sub_idx,
            "subdivision_label": next_sub_label,
            "lh_free_fingers": len(free_lh),
            "rh_free_fingers": len(free_rh),
            "lh_fingers_state": _fingers_state("LH"),
            "rh_fingers_state": _fingers_state("RH"),
            "last_lh_action": cand["last_lh_action"],
            "last_rh_action": cand["last_rh_action"],
            "held_notes": [
                {
                    "note": n.note_name,
                    "hand": n.hand,
                    "finger": n.finger,
                    "remaining_beats": round(n.remaining_beats, 2),
                }
                for n in end_active
                if not n.sustained_by_pedal
            ],
            "pedals": {
                "sustain": end_pedals.sustain,
                "soft": end_pedals.soft,
            },
            "recent_notes": list(cand["end_recent"][-6:]),
            "navigation_direction": self._planned_navigation,
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "composition_so_far": comp_ctx,
            "current_measure_decisions": [],
        }
        if self._planned_unresolved_tension_beats > 0:
            projected_state["tension_origin"] = self._planned_tension_origin

        spec_meta = {
            "measure": next_measure,
            "start_beat": next_beat,
            "ticks_in_bar": next_ticks_in_bar,
            "beat_nums": next_beat_nums,
            "total_ticks": len(sim_abc_ticks),
        }
        return projected_state, spec_meta

    def _evaluate_measure_superposition(
        self,
        measure: int,
        ticks_in_bar: int,
        slot_info: list[tuple[int, int, str, float]],
        sustain_choice: str,
        soft_choice: str,
        lh_plan: dict[str, Any],
        rh_plan: dict[str, Any],
        measure_decisions: list[dict[str, Any]],
        rejected_attempts: list[dict[str, Any]],
        allow_speculative_prefetch: bool,
        will_hit_max_steps: bool,
        max_remaining_steps: int | None,
    ) -> dict[str, Any]:
        """Evaluate measure candidates 1..K + is_song_done concurrently with Measure M+1 prefetch."""
        k = max(1, min(5, int(self._superposition_candidates)))
        candidates = [
            self._simulate_measure_candidate(
                measure=measure,
                ticks_in_bar=ticks_in_bar,
                slot_info=slot_info,
                sustain_choice=sustain_choice,
                soft_choice=soft_choice,
                lh_plan=lh_plan,
                rh_plan=rh_plan,
                variant_rank=rank_idx,
            )
            for rank_idx in range(k)
        ]

        projected_state_c1, spec_meta_c1 = self._build_projected_state_after_measure(
            candidates[0], max_remaining_steps=max_remaining_steps
        )

        state_payload = self._make_measure_state(measure_decisions, rejected_attempts)
        state_payload["proposed_measure_summary"] = candidates[0]["summary"]
        state_payload["superposition_candidates"] = {
            c["key"]: c["summary_dict"] for c in candidates
        }
        state_payload["projected_composition_after_candidate_1"] = projected_state_c1[
            "composition_played_so_far"
        ]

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
        sp_questions.append(
            DecisionQuestion(
                key="is_song_done",
                qtype="noul",
                instructions=(
                    "Given what has been played so far in this composition, "
                    "is this musical composition done?"
                ),
                criteria=dict(_DONE_CRITERIA),
            )
        )

        # Launch speculative Measure M+1 Call 1 concurrently with Measure-Level Super-Positioning
        self._cancel_speculative_prefetch()
        with self._executor_lock:
            executor = self._executor
        if allow_speculative_prefetch and not will_hit_max_steps and executor is not None:
            spec_questions = self._build_measure_grid_questions(
                spec_meta_c1["measure"], spec_meta_c1["beat_nums"]
            )
            spec_cancel = threading.Event()
            spec_fut = executor.submit(
                self._raw_decide,
                spec_questions,
                projected_state_c1,
                spec_cancel,
            )
            with self._spec_lock:
                self._spec_measure_future = spec_fut
                self._spec_measure_meta = spec_meta_c1
                self._spec_measure_cancel_event = spec_cancel

        try:
            sp_answers = self._ask(
                "Super-Positioning",
                sp_questions,
                state_override=state_payload,
            )
        except Exception:
            self._cancel_speculative_prefetch()
            raise

        done_ans = sp_answers.get("is_song_done")
        cand1_done_noul = (
            float(done_ans.noul)
            if done_ans is not None
            and not done_ans.refusal
            and done_ans.noul is not None
            else 0.0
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
            "cand1_done_noul": cand1_done_noul,
        }

    def _commit_measure_and_enqueue(
        self,
        cand: dict[str, Any],
        sp_score: float,
        verdict: str,
        retries_used: int,
    ) -> None:
        """Commit simulated measure ticks & end-of-bar state, and enqueue 16th ScheduledEvents."""
        if cand["has_strikes"]:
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
                    self._planned_tension_origin = str(cand["summary"])
        else:
            self._planned_superposition_retries = retries_used

        for st in cand["sim_ticks"]:
            self._planned_last_lh_action = st["last_lh_action"]
            self._planned_last_rh_action = st["last_rh_action"]
            self._append_composition_history_tick(
                measure=st["measure"],
                beat_num=st["beat_num"],
                sub_label=st["sub_label"],
                newly_struck=st["newly_struck"],
                lh_technique=st["lh_technique"],
                rh_technique=st["rh_technique"],
            )
            with self._live_lock:
                self._planned_abc_ticks.append(st["abc_tick"])
            beats_count = len(self._planned_composition_history)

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
                measure=st["measure"],
                beat=st["beat"],
                subdivision_index=st["sub_idx"],
                subdivision_label=st["sub_label"],
                next_measure=st["next_measure"],
                next_beat=st["next_beat"],
                is_rest=not bool(st["newly_struck"]),
                step_beats=_SIXTEENTH_STEP_BEATS,
                newly_struck=[replace(n) for n in st["newly_struck"]],
                active_notes_on_strike=[replace(n) for n in st["active_on_strike"]],
                active_notes_after_release=[
                    replace(n) for n in st["active_after_release"]
                ],
                pedals=PedalState(
                    sustain=st["pedals_on_strike"].sustain,
                    soft=st["pedals_on_strike"].soft,
                ),
                lh_free_on_strike=st["lh_free_on_strike"],
                rh_free_on_strike=st["rh_free_on_strike"],
                lh_free_after_release=st["lh_free_after_release"],
                rh_free_after_release=st["rh_free_after_release"],
                is_ending=False,
                lh_technique=st["lh_technique"],
                rh_technique=st["rh_technique"],
                roll_frames=[
                    (t_off, [replace(fn) for fn in f_notes])
                    for t_off, f_notes in st["roll_frames"]
                ],
                superposition_score=self._planned_superposition_score,
                composition_beats_count=beats_count,
                unresolved_tension_beats=self._planned_unresolved_tension_beats,
                superposition_retries=self._planned_superposition_retries,
                sound_good_verdict=self._planned_sound_good_verdict,
            )
            self._enqueue_event(event)
            self._planned_last_was_rest = not bool(st["newly_struck"])

        self._planned_active_notes = [replace(n) for n in cand["end_active"]]
        self._planned_pedals = PedalState(
            sustain=cand["end_pedals"].sustain,
            soft=cand["end_pedals"].soft,
        )
        self._planned_recent_notes = list(cand["end_recent"])
        self._planned_measure = int(cand["end_measure"])
        self._planned_beat = float(cand["end_beat"])

    def _ask_is_song_done(self) -> bool:
        """Ask is_song_done once against the real committed ABC score."""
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
        return noul_val >= 0.5

    def _plan_full_measure(
        self,
        max_remaining_steps: int | None = None,
        allow_speculative_prefetch: bool = False,
    ) -> tuple[int, bool]:
        """Measure-at-a-Time planning: Call 1 Grid -> Parallel LH/RH -> Measure Super-Positioning + M+1 Prefetch."""
        measure = self._planned_measure
        start_beat = self._planned_beat
        beats_in_bar = _TIME_SIG_BEATS.get(self._planned_time_signature, 4.0)
        remaining_beats_in_bar = max(0.25, beats_in_bar - (start_beat - 1.0))
        full_ticks_in_bar = max(1, int(round(remaining_beats_in_bar * 4)))
        if max_remaining_steps is not None:
            ticks_in_bar = min(full_ticks_in_bar, max(1, int(max_remaining_steps)))
        else:
            ticks_in_bar = full_ticks_in_bar
        will_hit_max_steps = (
            max_remaining_steps is not None and ticks_in_bar >= max_remaining_steps
        )

        slot_info: list[tuple[int, int, str, float]] = []
        slot_by_bs: dict[tuple[int, int], int] = {}
        for t in range(ticks_in_bar):
            tick_beat = round(start_beat + t * _SIXTEENTH_STEP_BEATS, 4)
            sub_idx, sub_label = format_beat_subdivision(tick_beat)
            beat_num = max(1, int(round(tick_beat - (sub_idx * _SIXTEENTH_STEP_BEATS))))
            slot_info.append((beat_num, sub_idx, sub_label, tick_beat))
            slot_by_bs[(beat_num, sub_idx)] = t

        beat_nums = list(dict.fromkeys(info[0] for info in slot_info))
        grid_questions = self._build_measure_grid_questions(measure, beat_nums)

        rejected_attempts: list[dict[str, Any]] = []
        best_attempt_bundle: dict[str, Any] | None = None
        accepted_bundle: dict[str, Any] | None = None
        retries_used = 0
        cand1_accepted_directly = False
        cand1_done_noul = 0.0
        fast_path_rest_measure = False

        initial_active = [replace(n) for n in self._planned_active_notes]

        for attempt in range(self._superposition_max_retries + 1):
            self._check_stopped()
            measure_decisions: list[dict[str, Any]] = []

            # Call 1: Measure Rhythm Grid & Pedals (0ms when satisfied from _spec_measure_future)
            grid_answers: dict[str, DecisionAnswer] | None = None
            if attempt == 0:
                grid_answers = self._consume_speculative_measure_prefetch(
                    measure=measure,
                    start_beat=start_beat,
                    ticks_in_bar=ticks_in_bar,
                    grid_questions=grid_questions,
                )
            else:
                self._cancel_speculative_prefetch()

            if grid_answers is None:
                grid_answers = self._ask(
                    "Measure Grid & Pedals",
                    grid_questions,
                    state_override=self._make_measure_state(
                        measure_decisions, rejected_attempts
                    ),
                )

            lh_masks: dict[int, str] = {}
            rh_masks: dict[int, str] = {}
            for b in beat_nums:
                lh_masks[b] = self._select_choice(
                    grid_answers, f"lh_b{b}_mask", _BEAT_16TH_MASK_CRITERIA, "...."
                )
                rh_masks[b] = self._select_choice(
                    grid_answers, f"rh_b{b}_mask", _BEAT_16TH_MASK_CRITERIA, "...."
                )

            sustain_choice = self._select_choice(
                grid_answers, "sustain_pedal", _SUSTAIN_PEDAL_CRITERIA, "up"
            )
            soft_choice = self._select_choice(
                grid_answers, "soft_pedal", _SOFT_PEDAL_CRITERIA, "up"
            )

            def _expand_onsets(masks: dict[int, str]) -> list[int]:
                onsets: list[int] = []
                for b in beat_nums:
                    mask = masks[b]
                    for s in range(4):
                        if mask[s] == "x" and (b, s) in slot_by_bs:
                            onsets.append(slot_by_bs[(b, s)])
                return sorted(onsets)

            lh_onsets = _expand_onsets(lh_masks)
            rh_onsets = _expand_onsets(rh_masks)

            # First-Sound Guard: Measure 1 (or pickup M0) must start with sound
            if not self._planned_abc_ticks and not lh_onsets and not rh_onsets:
                first_beat = beat_nums[0]
                valid_non_rest = [
                    m
                    for m in _BEAT_16TH_MASKS
                    if m != "...."
                    and any(
                        m[s] == "x" and (first_beat, s) in slot_by_bs
                        for s in range(4)
                    )
                ]
                if not valid_non_rest:
                    valid_non_rest = ["x..."]

                def _non_rest_info(
                    ans: DecisionAnswer | None,
                ) -> tuple[float, str]:
                    probs = ans.probabilities if ans is not None else {}
                    total_non_rest = sum(float(probs.get(m, 0.0)) for m in valid_non_rest)
                    best_m = max(
                        valid_non_rest,
                        key=lambda m: (float(probs.get(m, 0.0)), 1 if m == "x..." else 0),
                    )
                    return total_non_rest, best_m

                lh_nr_prob, lh_best_mask = _non_rest_info(
                    grid_answers.get(f"lh_b{first_beat}_mask")
                )
                rh_nr_prob, rh_best_mask = _non_rest_info(
                    grid_answers.get(f"rh_b{first_beat}_mask")
                )
                if rh_nr_prob >= lh_nr_prob:
                    rh_masks[first_beat] = rh_best_mask
                    rh_onsets = _expand_onsets(rh_masks)
                    measure_decisions.append(
                        {
                            "decision": f"rh_b{first_beat}_mask_guard",
                            "hand": "RH",
                            "beat": first_beat,
                            "answer": rh_best_mask,
                            "reason": "first_sound_guard",
                        }
                    )
                else:
                    lh_masks[first_beat] = lh_best_mask
                    lh_onsets = _expand_onsets(lh_masks)
                    measure_decisions.append(
                        {
                            "decision": f"lh_b{first_beat}_mask_guard",
                            "hand": "LH",
                            "beat": first_beat,
                            "answer": lh_best_mask,
                            "reason": "first_sound_guard",
                        }
                    )

            for b in beat_nums:
                measure_decisions.append(
                    {
                        "decision": f"lh_b{b}_mask",
                        "hand": "LH",
                        "beat": b,
                        "answer": lh_masks[b],
                    }
                )
                measure_decisions.append(
                    {
                        "decision": f"rh_b{b}_mask",
                        "hand": "RH",
                        "beat": b,
                        "answer": rh_masks[b],
                    }
                )
            measure_decisions.append(
                {"decision": "sustain_pedal", "answer": sustain_choice}
            )
            measure_decisions.append(
                {"decision": "soft_pedal", "answer": soft_choice}
            )

            # Silent/Held Measure Fast Path: skip Step 2 & Super-Positioning completely
            if not lh_onsets and not rh_onsets:
                empty_lh = {
                    "hand": "LH",
                    "onsets": [],
                    "onset_plans": {},
                    "articulation": "legato",
                    "dynamic": self._planned_opening_dynamic,
                    "new_decisions": [],
                }
                empty_rh = {
                    "hand": "RH",
                    "onsets": [],
                    "onset_plans": {},
                    "articulation": "legato",
                    "dynamic": self._planned_opening_dynamic,
                    "new_decisions": [],
                }
                silent_cand = self._simulate_measure_candidate(
                    measure=measure,
                    ticks_in_bar=ticks_in_bar,
                    slot_info=slot_info,
                    sustain_choice=sustain_choice,
                    soft_choice=soft_choice,
                    lh_plan=empty_lh,
                    rh_plan=empty_rh,
                    variant_rank=0,
                )
                accepted_bundle = {
                    "cand": silent_cand,
                    "sp_score": self._planned_superposition_score,
                    "verdict": self._planned_sound_good_verdict,
                }
                retries_used = attempt
                fast_path_rest_measure = True
                cand1_accepted_directly = False
                break

            # Step 2: Parallel LH & RH Measure Note Planning
            with self._executor_lock:
                executor = self._executor

            if (
                lh_onsets
                and rh_onsets
                and self._parallel_hands
                and executor is not None
            ):
                lh_fut = executor.submit(
                    self._plan_hand_measure,
                    "LH",
                    measure,
                    lh_onsets,
                    slot_info,
                    measure_decisions,
                    initial_active,
                    rejected_attempts,
                )
                rh_fut = executor.submit(
                    self._plan_hand_measure,
                    "RH",
                    measure,
                    rh_onsets,
                    slot_info,
                    measure_decisions,
                    initial_active,
                    rejected_attempts,
                )
                lh_plan = lh_fut.result()
                rh_plan = rh_fut.result()
            else:
                lh_plan = self._plan_hand_measure(
                    hand="LH",
                    measure=measure,
                    onsets=lh_onsets,
                    slot_info=slot_info,
                    base_decisions=measure_decisions,
                    initial_active_notes=initial_active,
                    rejected_attempts=rejected_attempts,
                )
                rh_base = measure_decisions + list(lh_plan["new_decisions"])
                rh_plan = self._plan_hand_measure(
                    hand="RH",
                    measure=measure,
                    onsets=rh_onsets,
                    slot_info=slot_info,
                    base_decisions=rh_base,
                    initial_active_notes=initial_active,
                    rejected_attempts=rejected_attempts,
                )

            measure_decisions.extend(lh_plan["new_decisions"])
            measure_decisions.extend(rh_plan["new_decisions"])

            # Step 3: Measure-Level Super-Positioning + is_song_done + Speculative Measure M+1 Prefetch
            eval_result = self._evaluate_measure_superposition(
                measure=measure,
                ticks_in_bar=ticks_in_bar,
                slot_info=slot_info,
                sustain_choice=sustain_choice,
                soft_choice=soft_choice,
                lh_plan=lh_plan,
                rh_plan=rh_plan,
                measure_decisions=measure_decisions,
                rejected_attempts=rejected_attempts,
                allow_speculative_prefetch=allow_speculative_prefetch,
                will_hit_max_steps=will_hit_max_steps,
                max_remaining_steps=max_remaining_steps,
            )

            winner = eval_result["winner"]
            current_bundle: dict[str, Any] = {
                "cand": winner,
                "sp_score": round(float(winner["combined_score"]), 4),
                "verdict": str(winner["sound_good"]),
            }

            if best_attempt_bundle is None or (
                round(float(winner["combined_score"]), 6),
                int(winner["verdict_rank"]),
                round(float(winner["makes_sense_score"]), 6),
            ) > (
                round(float(best_attempt_bundle["cand"]["combined_score"]), 6),
                int(best_attempt_bundle["cand"]["verdict_rank"]),
                round(float(best_attempt_bundle["cand"]["makes_sense_score"]), 6),
            ):
                best_attempt_bundle = current_bundle

            if eval_result["passed"]:
                accepted_bundle = current_bundle
                retries_used = attempt
                cand1_accepted_directly = int(winner["index"]) == 1
                cand1_done_noul = float(eval_result["cand1_done_noul"])
                break

            self._cancel_speculative_prefetch()
            with self._trace_lock:
                self._step_id += 1
                trace_step_id = self._step_id
            trace_choice = (
                "discarded_retry"
                if attempt < self._superposition_max_retries
                else "fallback_after_retries"
            )
            self._emit_decision(
                DecisionTraceEntry(
                    step_id=trace_step_id,
                    stage="Super-Positioning",
                    question=f"Measure M{measure} attempt {attempt + 1} acceptance",
                    choice=trace_choice,
                    confidence=round(float(winner["combined_score"]), 4),
                    probabilities={},
                    detail=eval_result["reject_reason_summary"],
                )
            )
            rejected_attempts.append(
                {
                    "attempt": attempt + 1,
                    "measure": measure,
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
            cand1_accepted_directly = False
            break

        assert accepted_bundle is not None
        if not cand1_accepted_directly:
            self._cancel_speculative_prefetch()

        self._commit_measure_and_enqueue(
            cand=accepted_bundle["cand"],
            sp_score=float(accepted_bundle["sp_score"]),
            verdict=str(accepted_bundle["verdict"]),
            retries_used=retries_used,
        )

        if will_hit_max_steps:
            self._cancel_speculative_prefetch()
            return ticks_in_bar, False

        if cand1_accepted_directly:
            should_finish = cand1_done_noul >= 0.5
            if should_finish:
                self._cancel_speculative_prefetch()
            return ticks_in_bar, should_finish

        if fast_path_rest_measure or not cand1_accepted_directly:
            should_finish = self._ask_is_song_done()
            return ticks_in_bar, should_finish

        return ticks_in_bar, False

    def _resolve_slot_finger_conflicts(
        self,
        slot_notes: list[dict[str, Any]],
        active_notes: list[ActiveNote] | None = None,
    ) -> list[dict[str, Any]]:
        """Shift colliding fingers to free fingers when pitch differs so held notes keep ringing."""
        source_notes = (
            active_notes if active_notes is not None else self._planned_active_notes
        )
        for hand in ("LH", "RH"):
            held_by_finger = {
                n.finger: n
                for n in source_notes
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
