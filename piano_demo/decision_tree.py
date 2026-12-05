"""Pure Two-Voice Composition Decision Tree engine with melody-first V1 -> V2 planning and producer-consumer playback queue."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from itertools import combinations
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
from piano_demo.config import DEFAULT_COMPOSITION_PRINCIPLES, AppConfig
from piano_demo.decision_client import (
    DecisionAnswer,
    DecisionModelError,
    DecisionQuestion,
    SystemOneDecisionClient,
    build_instrument_prompt,
)
from piano_demo.models import (
    DEFAULT_INSTRUMENT_ID,
    MAX_NOTES_PER_VOICE,
    MIDI_MAX,
    MIDI_MIN,
    ActiveNote,
    DecisionTraceEntry,
    PedalState,
    PianoStateSnapshot,
    ScheduledEvent,
    ScrollNote,
    format_beat_subdivision,
    get_instrument_spec,
    midi_to_note_name,
    normalize_instrument_id,
    note_name_to_midi,
)

_SIXTEENTH_STEP_BEATS = 0.25
_SUBDIVISION_NAMES = ("", "e", "&", "a")

_DURATION_BEATS: dict[str, float] = {
    "thirty_second": 0.125,
    "sixteenth_triplet": 1.0 / 6.0,
    "sixteenth": 0.25,
    "eighth_triplet": 1.0 / 3.0,
    "eighth": 0.5,
    "quarter_triplet": 2.0 / 3.0,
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

_ACTIVE_16TH_MASKS: tuple[str, ...] = tuple(
    mask for mask in _BEAT_16TH_MASKS if mask != "...."
)

_ACTIVE_16TH_MASK_CRITERIA: dict[str, str] = {
    mask: _BEAT_16TH_MASK_CRITERIA[mask] for mask in _ACTIVE_16TH_MASKS
}

_HAS_ONSETS_CRITERIA: dict[str, str] = {
    "true": "Yes",
    "false": "No",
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

_VOICES: tuple[str, str] = ("V1", "V2")
_VOICE_LABELS: dict[str, str] = {
    "V1": "Voice 1 (V:1)",
    "V2": "Voice 2 (V:2)",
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
    "thirty_second": "0.125 beats (one 32nd note)",
    "sixteenth_triplet": "0.167 beats (one 16th-note triplet)",
    "sixteenth": "0.25 beats (one 16th note)",
    "eighth_triplet": "0.333 beats (one 8th-note triplet)",
    "eighth": "0.5 beats (two 16th notes)",
    "quarter_triplet": "0.667 beats (one quarter-note triplet)",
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
    "G1": "Note G1",
    "Ab1": "Note Ab1",
    "A1": "Note A1",
    "Bb1": "Note Bb1",
    "B1": "Note B1",
    "C2": "Note C2",
    "C#2": "Note C#2",
    "D2": "Note D2",
    "Eb2": "Note Eb2",
    "E2": "Note E2",
    "F2": "Note F2",
    "F#2": "Note F#2",
    "G2": "Note G2",
    "Ab2": "Note Ab2",
    "A2": "Note A2",
    "Bb2": "Note Bb2",
    "B2": "Note B2",
    "C3": "Note C3",
    "C#3": "Note C#3",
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
    "C#4": "Note C#4",
    "D4": "Note D4",
    "Eb4": "Note Eb4",
    "E4": "Note E4",
    "F4": "Note F4",
    "F#4": "Note F#4",
    "G4": "Note G4",
}

_TREBLE_PITCH_CRITERIA: dict[str, str] = {
    "G3": "Note G3",
    "Ab3": "Note Ab3",
    "A3": "Note A3",
    "Bb3": "Note Bb3",
    "B3": "Note B3",
    "C4": "Note C4",
    "C#4": "Note C#4",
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
    "C#5": "Note C#5",
    "D5": "Note D5",
    "Eb5": "Note Eb5",
    "E5": "Note E5",
    "F5": "Note F5",
    "F#5": "Note F#5",
    "G5": "Note G5",
    "Ab5": "Note Ab5",
    "A5": "Note A5",
    "Bb5": "Note Bb5",
    "B5": "Note B5",
    "C6": "Note C6",
    "C#6": "Note C#6",
    "D6": "Note D6",
    "Eb6": "Note Eb6",
    "E6": "Note E6",
    "F6": "Note F6",
    "F#6": "Note F#6",
    "G6": "Note G6",
}

_DONE_CRITERIA: dict[str, str] = {
    "true": "Yes, the composition is complete.",
    "false": "No, the composition should continue.",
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

_VOICING_STYLE_CRITERIA: dict[str, str] = {
    "chord_block": "Play simultaneously as a block voicing",
    "chord_roll": "Play as a staggered roll or arpeggio",
}

_FREE_VOICING_COUNT_CRITERIA: dict[str, str] = {
    "2": "2 notes",
    "3": "3 notes",
    "4": "4 notes",
}

_SUSTAIN_PEDAL_CRITERIA: dict[str, str] = {
    "up": "Sustain pedal up (off)",
    "down": "Sustain pedal down (Ped.)",
    "re_pedal": "Re-pedal (lift and re-press Ped.)",
}

_SOFT_PEDAL_CRITERIA: dict[str, str] = {
    "up": "Soft pedal up (off)",
    "down": "Soft pedal down (una corda)",
}

_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    # Dyads (2 notes)
    "fifth": (0, 7),
    "octave": (0, 12),
    "major_third": (0, 4),
    "minor_third": (0, 3),
    # Triads (3 notes)
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    # 4-note chords (4 notes)
    "major7": (0, 4, 7, 11),
    "minor7": (0, 3, 7, 10),
    "dominant7": (0, 4, 7, 10),
    "diminished7": (0, 3, 6, 9),
    "half_diminished7": (0, 3, 6, 10),
    "minor_major7": (0, 3, 7, 11),
    "major6": (0, 4, 7, 9),
    "minor6": (0, 3, 7, 9),
    "add9": (0, 4, 7, 14),
}

_CHORD_QUALITY_LABELS: dict[str, str] = {
    "fifth": "Open fifth (dyad)",
    "octave": "Octave (dyad)",
    "major_third": "Major third (dyad)",
    "minor_third": "Minor third (dyad)",
    "major": "Major triad",
    "minor": "Minor triad",
    "diminished": "Diminished triad",
    "augmented": "Augmented triad",
    "sus2": "Suspended 2nd triad",
    "sus4": "Suspended 4th triad",
    "major7": "Major 7th chord",
    "minor7": "Minor 7th chord",
    "dominant7": "Dominant 7th chord",
    "diminished7": "Diminished 7th chord",
    "half_diminished7": "Half-diminished 7th chord",
    "minor_major7": "Minor-major 7th chord",
    "major6": "Major 6th chord",
    "minor6": "Minor 6th chord",
    "add9": "Add9 chord",
}

_CHORD_INVERSION_CRITERIA: dict[str, str] = {
    "root_position": "Root position",
    "first_inversion": "First inversion",
    "second_inversion": "Second inversion",
    "third_inversion": "Third inversion",
}


_CHORD_PITCH_NAMES = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)


def _build_pitch_criteria_for_range(midi_min: int, midi_max: int) -> dict[str, str]:
    """Build chromatic note criteria dict for `[midi_min, midi_max]`."""
    criteria: dict[str, str] = {}
    for midi in range(int(midi_min), int(midi_max) + 1):
        octave = (midi // 12) - 1
        name = f"{_CHORD_PITCH_NAMES[midi % 12]}{octave}"
        criteria[name] = f"Note {name}"
    return criteria


def build_chord_pitches(
    root_midi: int,
    quality: str,
    inversion: str = "root_position",
    max_notes: int = MAX_NOTES_PER_VOICE,
) -> list[int]:
    """Expand `(root_midi, quality, inversion)` into <= 4 sorted 88-key MIDI pitches (21..108)."""
    root = max(MIDI_MIN, min(MIDI_MAX, int(root_midi)))
    intervals = _CHORD_INTERVALS.get(quality, _CHORD_INTERVALS["major"])
    cap = (
        min(MAX_NOTES_PER_VOICE, max(1, int(max_notes)))
        if max_notes is not None
        else MAX_NOTES_PER_VOICE
    )
    intervals = intervals[:cap]
    pitches = [root + offset for offset in intervals]

    if inversion == "first_inversion" and len(pitches) >= 2:
        pitches[0] += 12
    elif inversion == "second_inversion" and len(pitches) >= 3:
        pitches[0] += 12
        pitches[1] += 12
    elif inversion == "third_inversion" and len(pitches) >= 4:
        pitches[0] += 12
        pitches[1] += 12
        pitches[2] += 12

    return sorted({max(MIDI_MIN, min(MIDI_MAX, p)) for p in pitches})


class _StoppedSignal(Exception):
    """Internal cooperative cancellation signal."""


class PianoDecisionEngine:
    """Executes the Pure Two-Voice Composition Decision Tree (V:1 -> V:2) via producer-consumer queueing."""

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
        self._instrument = normalize_instrument_id(
            getattr(self._config, "instrument", DEFAULT_INSTRUMENT_ID)
        )
        if self._audio is not None and hasattr(self._audio, "set_instrument"):
            self._audio.set_instrument(self._instrument)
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
        self._speculative_prefetch = bool(
            getattr(self._config, "speculative_prefetch", True)
        )
        raw_principles = getattr(
            self._config, "composition_principles", DEFAULT_COMPOSITION_PRINCIPLES
        )
        cleaned_principles = (
            str(raw_principles).strip() if raw_principles is not None else ""
        )
        self._composition_principles = (
            cleaned_principles if cleaned_principles else DEFAULT_COMPOSITION_PRINCIPLES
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

        default_clef = get_instrument_spec(self._instrument).default_clef

        # Planned state (mutated exclusively by the producer thread)
        self._planned_instrument = self._instrument
        self._planned_key_signature = "C major"
        self._planned_time_signature = "4/4"
        self._planned_bpm = 0
        self._planned_musical_style = "classical_lyrical"
        self._planned_v1_clef = default_clef
        self._planned_v2_clef = default_clef
        self._planned_opening_dynamic = "mp"
        self._planned_pickup_measure = False
        self._planned_measure = 1
        self._planned_beat = 1.0
        self._planned_active_notes: list[ActiveNote] = []
        self._planned_pedals = PedalState()
        self._planned_recent_notes: list[str] = []
        self._planned_composition_history: list[dict[str, Any]] = []
        self._planned_abc_ticks: list[dict[str, Any]] = []
        self._planned_scroll_notes: list[ScrollNote] = []
        self._planned_opening_motif_abc: str = ""
        self._planned_measures_composed: int = 0
        self._planned_tick_index = 0
        self._planned_superposition_score: float = 0.0
        self._planned_unresolved_tension_beats: int = 0
        self._planned_tension_origin: str = ""
        self._planned_superposition_retries: int = 0
        self._planned_sound_good_verdict: str = ""
        self._planned_last_was_rest = False
        self._planned_last_v1_action = "idle"
        self._planned_last_v2_action = "idle"
        self._step_id = 0
        self._event_index = 0

        # Live playback state (protected by _live_lock, emitted by consumer / lifecycle)
        self._live_instrument = self._instrument
        self._live_status = "idle"
        self._live_key_signature = "C major"
        self._live_time_signature = "4/4"
        self._live_bpm = 0
        self._live_v1_clef = default_clef
        self._live_v2_clef = default_clef
        self._live_opening_dynamic = "mp"
        self._live_pickup_measure = False
        self._live_measure = 1
        self._live_beat = 1.0
        self._live_subdivision_index = 0
        self._live_subdivision_label = "1"
        self._live_playhead_tick = 0
        self._live_abc_score = ""
        self._live_active_notes: list[ActiveNote] = []
        self._live_pedals = PedalState()
        self._live_v1_active_count = 0
        self._live_v2_active_count = 0
        self._live_v1_style = "idle"
        self._live_v2_style = "idle"
        self._live_superposition_score = 0.0
        self._live_composition_beats_count = 0
        self._live_unresolved_tension_beats = 0
        self._live_superposition_retries = 0
        self._live_sound_good_verdict = ""
        self._live_current_stage = "Idle"
        self._live_last_decision: DecisionTraceEntry | None = None
        self._live_error_message: str | None = None

    @property
    def instrument(self) -> str:
        """Return the canonical ID of the currently selected brass instrument."""
        return self._instrument

    def set_instrument(self, instrument: str) -> None:
        """Select the active brass instrument, sync audio/config, and emit state when idle."""
        normalized = normalize_instrument_id(instrument)
        self._instrument = normalized
        if hasattr(self._config, "instrument"):
            try:
                self._config.instrument = normalized
            except Exception:
                pass
        if self._audio is not None and hasattr(self._audio, "set_instrument"):
            self._audio.set_instrument(normalized)

        spec = get_instrument_spec(normalized)
        with self._run_lock:
            is_running = self._is_alive_locked()
        if not is_running:
            self._planned_instrument = normalized
            self._planned_v1_clef = spec.default_clef
            self._planned_v2_clef = spec.default_clef
            with self._live_lock:
                self._live_instrument = normalized
                self._live_v1_clef = spec.default_clef
                self._live_v2_clef = spec.default_clef
            self._emit_state()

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
            self._planned_tick_index = 0
            with self._live_lock:
                self._planned_abc_ticks = []
                self._planned_scroll_notes = []
                self._live_playhead_tick = 0
                self._live_abc_score = ""
                self._live_status = "idle"
                self._live_current_stage = "Idle"
                self._live_v1_style = "idle"
                self._live_v2_style = "idle"
                self._live_v1_active_count = 0
                self._live_v2_active_count = 0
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
        default_clef = get_instrument_spec(self._instrument).default_clef
        self._planned_instrument = self._instrument
        self._planned_key_signature = "C major"
        self._planned_time_signature = "4/4"
        self._planned_bpm = 0
        self._planned_musical_style = "classical_lyrical"
        self._planned_v1_clef = default_clef
        self._planned_v2_clef = default_clef
        self._planned_opening_dynamic = "mp"
        self._planned_pickup_measure = False
        self._planned_measure = 1
        self._planned_beat = 1.0
        self._planned_active_notes = []
        self._planned_pedals = PedalState(sustain=False, soft=False)
        self._planned_recent_notes = []
        self._planned_composition_history = []
        self._planned_opening_motif_abc = ""
        self._planned_measures_composed = 0
        self._planned_tick_index = 0
        with self._live_lock:
            self._planned_abc_ticks = []
            self._planned_scroll_notes = []
        self._planned_superposition_score = 0.0
        self._planned_unresolved_tension_beats = 0
        self._planned_tension_origin = ""
        self._planned_superposition_retries = 0
        self._planned_sound_good_verdict = ""
        self._planned_last_was_rest = False
        self._planned_last_v1_action = "idle"
        self._planned_last_v2_action = "idle"
        self._step_id = 0
        self._event_index = 0

        with self._live_lock:
            self._live_instrument = self._instrument
            self._live_key_signature = "C major"
            self._live_time_signature = "4/4"
            self._live_bpm = 0
            self._live_v1_clef = default_clef
            self._live_v2_clef = default_clef
            self._live_opening_dynamic = "mp"
            self._live_pickup_measure = False
            self._live_measure = 1
            self._live_beat = 1.0
            self._live_subdivision_index = 0
            self._live_subdivision_label = "1"
            self._live_playhead_tick = 0
            self._live_abc_score = ""
            self._live_active_notes = []
            self._live_pedals = PedalState(sustain=False, soft=False)
            self._live_v1_active_count = 0
            self._live_v2_active_count = 0
            self._live_v1_style = "idle"
            self._live_v2_style = "idle"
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
            self._live_v1_active_count = 0
            self._live_v2_active_count = 0
            self._live_v1_style = "idle"
            self._live_v2_style = "idle"
        if self._audio is not None:
            self._audio.stop_all()

    @staticmethod
    def _count_voice_held(notes: list[ActiveNote], voice: str) -> int:
        return sum(1 for n in notes if n.voice == voice and not n.sustained_by_pedal)

    def _snapshot(self) -> PianoStateSnapshot:
        with self._live_lock:
            queued = (
                0
                if self._live_status in ("idle", "done", "error")
                else self._event_queue.qsize()
            )
            return PianoStateSnapshot(
                status=self._live_status,
                instrument=self._live_instrument,
                key_signature=self._live_key_signature,
                time_signature=self._live_time_signature,
                bpm=self._live_bpm,
                measure=self._live_measure,
                beat=round(self._live_beat, 3),
                subdivision_index=self._live_subdivision_index,
                subdivision_label=self._live_subdivision_label,
                playhead_tick=self._live_playhead_tick,
                active_notes=[replace(n) for n in self._live_active_notes],
                scroll_notes=[replace(sn) for sn in self._planned_scroll_notes],
                abc_score=self._live_abc_score,
                pedals=PedalState(
                    sustain=self._live_pedals.sustain,
                    soft=self._live_pedals.soft,
                ),
                v1_active_count=self._live_v1_active_count,
                v2_active_count=self._live_v2_active_count,
                v1_max_notes=MAX_NOTES_PER_VOICE,
                v2_max_notes=MAX_NOTES_PER_VOICE,
                v1_clef=self._live_v1_clef,
                v2_clef=self._live_v2_clef,
                v1_style=self._live_v1_style,
                v2_style=self._live_v2_style,
                opening_dynamic=self._live_opening_dynamic,
                pickup_measure=self._live_pickup_measure,
                queued_events=queued,
                prebuffer_target=self._effective_prebuffer_target,
                current_stage=self._live_current_stage,
                last_decision=(
                    replace(self._live_last_decision)
                    if self._live_last_decision
                    else None
                ),
                error_message=self._live_error_message,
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
            self._live_instrument = self._planned_instrument
            self._live_key_signature = self._planned_key_signature
            self._live_time_signature = self._planned_time_signature
            self._live_bpm = self._planned_bpm
            self._live_v1_clef = self._planned_v1_clef
            self._live_v2_clef = self._planned_v2_clef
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

    def _append_composition_history_tick(
        self,
        measure: int,
        beat_num: int,
        sub_label: str,
        newly_struck: list[ActiveNote],
        v1_style: str,
        v2_style: str,
    ) -> dict[str, Any]:
        """Record a committed 16th-note tick, aggregating into beat buckets for context capping."""
        parts: list[str] = []
        for voice in _VOICES:
            voice_notes = [n for n in newly_struck if n.voice == voice]
            if not voice_notes:
                continue
            tokens = []
            for n in voice_notes:
                dur_val = float(n.duration_beats)
                dur_name = _DURATION_NAME_BY_BEATS.get(dur_val, f"{dur_val:g}b")
                tokens.append(f"{n.note_name}:{dur_name}")
            parts.append(f"{voice}({','.join(tokens)})")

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
                if v1_style not in ("rest", "holding"):
                    existing["v1_rhythm"] = v1_style
                if v2_style not in ("rest", "holding"):
                    existing["v2_rhythm"] = v2_style
                existing["summary"] = (
                    f"M{measure}B{beat_num} "
                    f"[V1:{existing['v1_rhythm']}, V2:{existing['v2_rhythm']}]: "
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
            "v1_rhythm": v1_style,
            "v2_rhythm": v2_style,
            "events": events_new,
            "summary": (
                f"M{measure}B{beat_num} [V1:{v1_style}, V2:{v2_style}]: "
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
        v1_abc: str | None = None,
        v1_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build state dict for a decision with measure, V1 preview, and retry history."""
        state = self._planned_state_context()
        state["current_measure_decisions"] = [dict(d) for d in measure_decisions]
        if v1_abc is not None:
            state["current_measure_v1_abc"] = v1_abc
        if v1_events is not None:
            state["current_measure_v1_events"] = [dict(ev) for ev in v1_events]
        if rejected_attempts is not None:
            state["rejected_attempts"] = list(rejected_attempts)
        return state

    def _abc_header_dict(self) -> dict[str, Any]:
        return {
            "instrument": self._planned_instrument,
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "v1_clef": self._planned_v1_clef,
            "v2_clef": self._planned_v2_clef,
            "musical_style": self._planned_musical_style,
        }

    def _units_per_measure(self) -> int:
        return max(
            1, int(round(_TIME_SIG_BEATS.get(self._planned_time_signature, 4.0) * 4))
        )

    def _render_opening_motif_abc(self, motif_ticks: list[dict[str, Any]]) -> str:
        if not motif_ticks:
            return ""
        motif_res = render_abc_score(
            self._abc_header_dict(),
            [dict(t) for t in motif_ticks],
            max_beats=max(8, (len(motif_ticks) + 3) // 4 + 2),
            max_chars=4096,
        )
        return str(motif_res.get("abc") or "").strip()

    def _compute_opening_motif_abc(self, ticks: list[dict[str, Any]]) -> str:
        motif_limit = 2 * self._units_per_measure()
        if (
            self._planned_opening_motif_abc
            and len(self._planned_abc_ticks) >= motif_limit
        ):
            return self._planned_opening_motif_abc
        if not ticks:
            return self._planned_opening_motif_abc
        return self._render_opening_motif_abc(ticks[:motif_limit])

    def _render_full_abc_locked(self) -> str:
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

    def get_abc_score(self) -> str:
        """Return the full standard ABC 2.1 score of all committed ticks so far."""
        with self._live_lock:
            return self._render_full_abc_locked()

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
                        "v1_rhythm": b["v1_rhythm"],
                        "v2_rhythm": b["v2_rhythm"],
                        "events": list(b["events"]),
                    }
                    for b in items
                ],
                "timeline": " | ".join(
                    b.get(
                        "summary",
                        f"M{b['measure']}B{b['beat']} [V1:{b['v1_rhythm']}, V2:{b['v2_rhythm']}]: "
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
        measure = self._planned_measure
        measure_in_phrase = 0 if measure <= 0 else ((measure - 1) % 4) + 1
        total_measures_composed = max(
            self._planned_measures_composed,
            len(
                {
                    t.get("measure")
                    for t in self._planned_abc_ticks
                    if t.get("measure") is not None
                }
            ),
        )
        spec = get_instrument_spec(self._planned_instrument)
        ctx: dict[str, Any] = {
            "composition_played_so_far": comp_played_so_far,
            "composition_principles": self._composition_principles,
            "instrument": spec.id,
            "instrument_display_name": spec.display_name,
            "instrument_range": f"{spec.note_min}-{spec.note_max} (MIDI {spec.midi_min}..{spec.midi_max}, ABC {spec.abc_min}..{spec.abc_max})",
            "instrument_midi_min": spec.midi_min,
            "instrument_midi_max": spec.midi_max,
            "instrument_abc_min": spec.abc_min,
            "instrument_abc_max": spec.abc_max,
            "instrument_musicality": spec.musicality_guidance,
            "instrument_prompt": build_instrument_prompt(spec.id),
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "musical_style": self._planned_musical_style,
            "v1_clef": self._planned_v1_clef,
            "v2_clef": self._planned_v2_clef,
            "opening_dynamic": self._planned_opening_dynamic,
            "pickup_measure": self._planned_pickup_measure,
            "measure": measure,
            "measure_in_phrase": measure_in_phrase,
            "total_measures_composed": total_measures_composed,
            "beat": round(self._planned_beat, 2),
            "subdivision_index": sub_idx,
            "subdivision_label": sub_label,
            "v1_active_count": self._count_voice_held(self._planned_active_notes, "V1"),
            "v2_active_count": self._count_voice_held(self._planned_active_notes, "V2"),
            "v1_max_notes": MAX_NOTES_PER_VOICE,
            "v2_max_notes": MAX_NOTES_PER_VOICE,
            "last_v1_action": self._planned_last_v1_action,
            "last_v2_action": self._planned_last_v2_action,
            "held_notes": [
                {
                    "note": n.note_name,
                    "voice": n.voice,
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
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "composition_so_far": comp_ctx,
        }
        if self._planned_opening_motif_abc:
            ctx["opening_motif_abc"] = self._planned_opening_motif_abc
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

    def _select_noul_bool(self, ans: DecisionAnswer | None) -> tuple[bool, float]:
        """Select a boolean from a noul answer, respecting sampling_temperature."""
        if ans is None or ans.refusal or ans.noul is None:
            return False, 0.0
        prob = max(0.0, min(1.0, float(ans.noul)))
        if self._sampling_temperature <= 0.0:
            return prob >= 0.5, prob
        if prob <= 0.0:
            return False, 0.0
        if prob >= 1.0:
            return True, 1.0
        inv_temp = 1.0 / max(1e-6, self._sampling_temperature)
        w_true = prob ** inv_temp
        w_false = (1.0 - prob) ** inv_temp
        total_w = w_true + w_false
        if total_w <= 0.0:
            return prob >= 0.5, prob
        p_draw = w_true / total_w
        with self._rng_lock:
            r = self._rng.random()
        return r < p_draw, prob

    def _sleep_until(self, end_time: float) -> None:
        # Sleep in <=20ms slices on _stop_event so Stop aborts nearly instantaneously.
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
        executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="piano-decider"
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
                    tick_index=self._planned_tick_index,
                    instrument=self._planned_instrument,
                    key_signature=self._planned_key_signature,
                    time_signature=self._planned_time_signature,
                    bpm=self._planned_bpm,
                    v1_clef=self._planned_v1_clef,
                    v2_clef=self._planned_v2_clef,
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
        elif key == "v1_clef":
            self._planned_v1_clef = chosen
        elif key == "v2_clef":
            self._planned_v2_clef = chosen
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
        spec = get_instrument_spec(self._planned_instrument)
        inst_context = f"for {spec.display_name} ({spec.note_min}-{spec.note_max}, ABC {spec.abc_min}..{spec.abc_max})"
        clef_criteria = (
            {
                "Treble": f"Treble clef ({spec.note_min}-{spec.note_max})",
                "Bass": f"Bass clef ({spec.note_min}-{spec.note_max})",
            }
            if spec.default_clef == "Treble"
            else {
                "Bass": f"Bass clef ({spec.note_min}-{spec.note_max})",
                "Treble": f"Treble clef ({spec.note_min}-{spec.note_max})",
            }
        )
        setup_layers: list[list[DecisionQuestion]] = [
            # Layer 1: Key signature
            [
                DecisionQuestion(
                    key="key_signature",
                    qtype="choice",
                    instructions=f"What key should this musical composition use {inst_context}?",
                    criteria=dict(_KEY_SIGNATURE_CRITERIA),
                ),
            ],
            # Layer 2: Musical style (seeing key)
            [
                DecisionQuestion(
                    key="musical_style",
                    qtype="choice",
                    instructions=f"What musical style should this musical composition use {inst_context}?",
                    criteria={
                        "classical_lyrical": "Classical lyrical",
                        "romantic_expressive": "Romantic expressive",
                        "jazz_voicing": "Jazz voicing",
                        "minimalist_pulse": "Minimalist pulse",
                    },
                ),
            ],
            # Layer 3: Batched meter + tempo (seeing key + style)
            [
                DecisionQuestion(
                    key="time_signature",
                    qtype="choice",
                    instructions=f"What time signature should this musical composition use {inst_context}?",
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
                    instructions=f"What tempo in BPM should this musical composition use {inst_context}?",
                    criteria={
                        "72": "72 BPM",
                        "96": "96 BPM",
                        "108": "108 BPM",
                        "124": "124 BPM",
                    },
                ),
            ],
            # Layer 4: Batched clefs + pickup + dynamic (seeing key + style + meter + tempo)
            [
                DecisionQuestion(
                    key="v1_clef",
                    qtype="choice",
                    instructions=f"What clef should Voice 1 (V:1) use {inst_context}?",
                    criteria=dict(clef_criteria),
                ),
                DecisionQuestion(
                    key="v2_clef",
                    qtype="choice",
                    instructions=f"What clef should Voice 2 (V:2) use {inst_context}?",
                    criteria=dict(clef_criteria),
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
            "v1_clef": spec.default_clef,
            "v2_clef": spec.default_clef,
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

    def _pitch_criteria_for_voice(self, voice: str) -> dict[str, str]:
        del voice
        spec = get_instrument_spec(self._planned_instrument)
        return _build_pitch_criteria_for_range(spec.midi_min, spec.midi_max)

    @staticmethod
    def _valid_onset_mode_criteria(voice: str) -> dict[str, str]:
        voice_label = _VOICE_LABELS.get(voice, voice)
        return {
            "single_note": f"Single note in {voice_label}",
            "chord": f"Chord (2-4 notes) in {voice_label}",
            "free_voicing": f"Custom 2-4 note voicing in {voice_label}",
        }

    @staticmethod
    def _valid_chord_quality_criteria() -> dict[str, str]:
        return {
            quality: _CHORD_QUALITY_LABELS.get(quality, quality)
            for quality, intervals in _CHORD_INTERVALS.items()
            if len(intervals) <= MAX_NOTES_PER_VOICE
        }

    @staticmethod
    def _build_active_beat_skeleton_criteria(beat_nums: list[int]) -> dict[str, str]:
        """Build all 2^N - 1 non-empty beat subsets in ascending beat order."""
        ordered = sorted(dict.fromkeys(int(b) for b in beat_nums))
        if not ordered:
            return {}
        criteria: dict[str, str] = {}
        total_beats = len(ordered)
        for size in range(1, total_beats + 1):
            for subset in combinations(ordered, size):
                key = ",".join(str(b) for b in subset)
                if size == total_beats and total_beats > 1:
                    label = f"All beats ({', '.join(str(b) for b in subset)})"
                elif size == 1:
                    label = f"Beat {subset[0]} only"
                elif size == 2:
                    label = f"Beats {subset[0]} and {subset[1]}"
                else:
                    prefix = ", ".join(str(b) for b in subset[:-1])
                    label = f"Beats {prefix}, and {subset[-1]}"
                criteria[key] = label
        return criteria

    @staticmethod
    def _valid_active_masks_for_beat(
        beat_num: int,
        slot_by_bs: dict[tuple[int, int], int],
    ) -> dict[str, str]:
        """Return active 15-pattern masks having >=1 onset at a valid (beat_num, s) slot."""
        return {
            mask: label
            for mask, label in _ACTIVE_16TH_MASK_CRITERIA.items()
            if any(mask[s] == "x" and (beat_num, s) in slot_by_bs for s in range(4))
        }

    @classmethod
    def _build_v1_rhythm_stage1_questions(
        cls,
        measure: int,
        beat_nums: list[int],
    ) -> list[DecisionQuestion]:
        """Build Step 1 Stage 1 V1 Rhythm & Pedals questions (has_onsets + beat_skeleton + Ped. + una corda)."""
        questions: list[DecisionQuestion] = [
            DecisionQuestion(
                key="v1_has_onsets",
                qtype="noul",
                instructions=(
                    f"Given what has been played so far in this composition, "
                    f"should Voice 1 (V:1) play new note(s) in measure {measure}?"
                ),
                criteria=dict(_HAS_ONSETS_CRITERIA),
            ),
        ]
        if len(beat_nums) > 1:
            questions.append(
                DecisionQuestion(
                    key="v1_beat_skeleton",
                    qtype="choice",
                    instructions=(
                        f"If Voice 1 (V:1) plays in measure {measure}, "
                        f"on which beat(s) should Voice 1 (V:1) have onsets?"
                    ),
                    criteria=cls._build_active_beat_skeleton_criteria(beat_nums),
                )
            )
        questions.extend(
            [
                DecisionQuestion(
                    key="sustain_pedal",
                    qtype="choice",
                    instructions=(
                        f"What sustain pedal (Ped.) marking should measure {measure} use?"
                    ),
                    criteria=dict(_SUSTAIN_PEDAL_CRITERIA),
                ),
                DecisionQuestion(
                    key="soft_pedal",
                    qtype="choice",
                    instructions=(
                        f"What soft pedal (una corda) marking should measure {measure} use?"
                    ),
                    criteria=dict(_SOFT_PEDAL_CRITERIA),
                ),
            ]
        )
        return questions

    @classmethod
    def _build_v2_rhythm_stage1_questions(
        cls,
        measure: int,
        beat_nums: list[int],
    ) -> list[DecisionQuestion]:
        """Build Step 3 Stage 3A V2 Rhythm questions seeing V1's completed bar."""
        questions: list[DecisionQuestion] = [
            DecisionQuestion(
                key="v2_has_onsets",
                qtype="noul",
                instructions=(
                    f"Given Voice 1 (V:1) in measure {measure} and what has been played so far in this composition, "
                    f"should Voice 2 (V:2) play new note(s) in measure {measure}?"
                ),
                criteria=dict(_HAS_ONSETS_CRITERIA),
            ),
        ]
        if len(beat_nums) > 1:
            questions.append(
                DecisionQuestion(
                    key="v2_beat_skeleton",
                    qtype="choice",
                    instructions=(
                        f"Given Voice 1 (V:1) in measure {measure}, if Voice 2 (V:2) plays, "
                        f"on which beat(s) should Voice 2 (V:2) have onsets?"
                    ),
                    criteria=cls._build_active_beat_skeleton_criteria(beat_nums),
                )
            )
        return questions

    @classmethod
    def _build_voice_beat_mask_questions(
        cls,
        voice: str,
        measure: int,
        active_beats: list[int],
        slot_by_bs: dict[tuple[int, int], int],
    ) -> list[DecisionQuestion]:
        """Build active-only 16th-note mask questions for a voice's chosen active beats."""
        v_low = voice.lower()
        voice_label = _VOICE_LABELS.get(voice, voice)
        if voice == "V2":
            prefix = (
                f"Given Voice 1 (V:1) in measure {measure} and what has been played so far in this composition, "
            )
        else:
            prefix = "Given what has been played so far in this composition, "
        return [
            DecisionQuestion(
                key=f"{v_low}_b{b}_mask",
                qtype="choice",
                instructions=(
                    f"{prefix}what 16th-note onset pattern should {voice_label} play on beat {b} of measure {measure}?"
                ),
                criteria=cls._valid_active_masks_for_beat(b, slot_by_bs),
            )
            for b in active_beats
        ]

    def _consume_speculative_measure_prefetch(
        self,
        measure: int,
        start_beat: float,
        ticks_in_bar: int,
        v1_grid_questions: list[DecisionQuestion],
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
        self._record_decision_trace("V1 Rhythm & Pedals", v1_grid_questions, answers)
        return answers

    def _plan_voice_measure(
        self,
        voice: str,
        measure: int,
        onsets: list[int],
        slot_info: list[tuple[int, int, str, float]],
        base_decisions: list[dict[str, Any]],
        initial_active_notes: list[ActiveNote],
        rejected_attempts: list[dict[str, Any]],
        v1_abc: str | None = None,
        v1_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Plan all onsets of one voice (V1 or V2) for the full measure (Calls A, B, C)."""
        if not onsets:
            return {
                "voice": voice,
                "onsets": [],
                "onset_plans": {},
                "articulation": "legato",
                "dynamic": self._planned_opening_dynamic,
                "new_decisions": [],
            }

        stage = "V1 Notes" if voice == "V1" else "V2 Notes"
        voice_label = _VOICE_LABELS.get(voice, voice)
        v_low = voice.lower()
        voice_decisions = [dict(d) for d in base_decisions]
        base_len = len(voice_decisions)
        pitch_criteria = self._pitch_criteria_for_voice(voice)
        mode_criteria = self._valid_onset_mode_criteria(voice)
        qual_criteria = self._valid_chord_quality_criteria()

        def _make_state() -> dict[str, Any]:
            return self._make_measure_state(
                voice_decisions,
                rejected_attempts,
                v1_abc=v1_abc,
                v1_events=v1_events,
            )

        def _initial_held_midis_at_tick(t: int) -> set[int]:
            elapsed = t * _SIXTEENTH_STEP_BEATS
            return {
                n.midi
                for n in initial_active_notes
                if n.voice == voice
                and not n.sustained_by_pedal
                and n.remaining_beats > elapsed + 1e-6
            }

        # Voice Call A: 1 batched call for all onset modes in this measure
        mode_qs: list[DecisionQuestion] = []
        for t in onsets:
            sub_lbl = slot_info[t][2]
            mode_qs.append(
                DecisionQuestion(
                    key=f"{v_low}_t{t}_mode",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what voicing mode should {voice_label} use on M{measure} {sub_lbl}?"
                    ),
                    criteria=dict(mode_criteria),
                )
            )

        mode_answers = self._ask(stage, mode_qs, state_override=_make_state())
        modes: dict[int, str] = {}
        for t in onsets:
            qkey = f"{v_low}_t{t}_mode"
            chosen_mode = self._select_choice(
                mode_answers, qkey, mode_criteria, "single_note"
            )
            modes[t] = chosen_mode
            voice_decisions.append(
                {
                    "decision": qkey,
                    "voice": voice,
                    "tick_offset": t,
                    "subdivision": slot_info[t][2],
                    "answer": chosen_mode,
                }
            )

        # Voice Call B: sequential pitch / chord_root / free_voicing walk across onsets
        onset_plans: dict[int, dict[str, Any]] = {}
        for t in onsets:
            sub_lbl = slot_info[t][2]
            mode_t = modes[t]

            if mode_t == "chord":
                root_q = DecisionQuestion(
                    key=f"{v_low}_t{t}_chord_root",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what root note should the {voice_label} chord use on M{measure} {sub_lbl}?"
                    ),
                    criteria=pitch_criteria,
                )
                root_answers = self._ask(stage, [root_q], state_override=_make_state())
                root_ans = root_answers.get(root_q.key)
                root_name = self._select_choice(
                    root_answers, root_q.key, pitch_criteria
                )
                root_midi = note_name_to_midi(root_name)
                root_name = midi_to_note_name(root_midi)
                root_abc = note_name_to_abc(root_name, self._planned_key_signature)
                voice_decisions.append(
                    {
                        "decision": root_q.key,
                        "voice": voice,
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
                }
            elif mode_t == "free_voicing":
                count_q = DecisionQuestion(
                    key=f"{v_low}_t{t}_note_count",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"how many notes should {voice_label} play on M{measure} {sub_lbl}?"
                    ),
                    criteria=dict(_FREE_VOICING_COUNT_CRITERIA),
                )
                count_answers = self._ask(stage, [count_q], state_override=_make_state())
                count_str = self._select_choice(
                    count_answers, count_q.key, _FREE_VOICING_COUNT_CRITERIA, "2"
                )
                note_count = max(2, min(MAX_NOTES_PER_VOICE, int(count_str)))
                voice_decisions.append(
                    {
                        "decision": count_q.key,
                        "voice": voice,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": str(note_count),
                    }
                )

                slot_used_midis = _initial_held_midis_at_tick(t)
                notes_picked: list[tuple[int, str]] = []
                pitch_ans_list: list[DecisionAnswer | None] = []
                for idx_n in range(1, note_count + 1):
                    pitch_q = DecisionQuestion(
                        key=f"{v_low}_t{t}_n{idx_n}_pitch",
                        qtype="choice",
                        instructions=(
                            f"Given what has been played so far in this composition, "
                            f"what pitch should note {idx_n} of {note_count} in {voice_label} play on M{measure} {sub_lbl}?"
                        ),
                        criteria=pitch_criteria,
                    )
                    pitch_answers = self._ask(stage, [pitch_q], state_override=_make_state())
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
                            prefer_up=(idx_n > 1 or voice == "V1"),
                        )
                    p_name = midi_to_note_name(midi)
                    slot_used_midis.add(midi)
                    abc_pitch = note_name_to_abc(p_name, self._planned_key_signature)
                    voice_decisions.append(
                        {
                            "decision": pitch_q.key,
                            "voice": voice,
                            "tick_offset": t,
                            "subdivision": sub_lbl,
                            "note_index": idx_n,
                            "answer": p_name,
                            "abc": abc_pitch,
                            "midi": midi,
                        }
                    )
                    notes_picked.append((midi, p_name))
                    pitch_ans_list.append(p_ans)

                onset_plans[t] = {
                    "mode": "free_voicing",
                    "note_count": note_count,
                    "notes_picked": notes_picked,
                    "pitch_ans_list": pitch_ans_list,
                }
            else:  # single_note
                pitch_q = DecisionQuestion(
                    key=f"{v_low}_t{t}_pitch",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what note should {voice_label} play on M{measure} {sub_lbl}?"
                    ),
                    criteria=pitch_criteria,
                )
                pitch_answers = self._ask(stage, [pitch_q], state_override=_make_state())
                p_ans = pitch_answers.get(pitch_q.key)
                p_name = self._select_choice(pitch_answers, pitch_q.key, pitch_criteria)
                midi = note_name_to_midi(p_name)
                p_name = midi_to_note_name(midi)
                abc_pitch = note_name_to_abc(p_name, self._planned_key_signature)
                voice_decisions.append(
                    {
                        "decision": pitch_q.key,
                        "voice": voice,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": p_name,
                        "abc": abc_pitch,
                        "midi": midi,
                    }
                )
                onset_plans[t] = {
                    "mode": "single_note",
                    "midi": midi,
                    "note_name": p_name,
                    "pitch_ans": p_ans,
                }

        # Voice Call C: 1 batched call for qualities, inversions, styles, durations, articulation, dynamic
        callc_qs: list[DecisionQuestion] = []
        for t in onsets:
            sub_lbl = slot_info[t][2]
            plan_t = onset_plans[t]
            m_t = plan_t["mode"]
            if m_t == "chord":
                plan_t["quality_criteria"] = qual_criteria
                callc_qs.extend(
                    [
                        DecisionQuestion(
                            key=f"{v_low}_t{t}_chord_quality",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what chord quality should {voice_label} play on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(qual_criteria),
                        ),
                        DecisionQuestion(
                            key=f"{v_low}_t{t}_chord_inversion",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what inversion should the {voice_label} chord use on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_CHORD_INVERSION_CRITERIA),
                        ),
                        DecisionQuestion(
                            key=f"{v_low}_t{t}_chord_style",
                            qtype="choice",
                            instructions=(
                                f"How should {voice_label} phrase the chord on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_VOICING_STYLE_CRITERIA),
                        ),
                        DecisionQuestion(
                            key=f"{v_low}_t{t}_duration",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what duration should the {voice_label} chord hold on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_DURATION_CRITERIA),
                        ),
                    ]
                )
            elif m_t == "free_voicing":
                note_count = int(plan_t["note_count"])
                for idx_n in range(1, note_count + 1):
                    callc_qs.append(
                        DecisionQuestion(
                            key=f"{v_low}_t{t}_n{idx_n}_duration",
                            qtype="choice",
                            instructions=(
                                f"Given what has been played so far in this composition, "
                                f"what duration should note {idx_n} of {note_count} in {voice_label} hold on M{measure} {sub_lbl}?"
                            ),
                            criteria=dict(_DURATION_CRITERIA),
                        )
                    )
                callc_qs.append(
                    DecisionQuestion(
                        key=f"{v_low}_t{t}_action",
                        qtype="choice",
                        instructions=(
                            f"How should {voice_label} phrase the voicing on M{measure} {sub_lbl}?"
                        ),
                        criteria=dict(_VOICING_STYLE_CRITERIA),
                    )
                )
            else:
                callc_qs.append(
                    DecisionQuestion(
                        key=f"{v_low}_t{t}_duration",
                        qtype="choice",
                        instructions=(
                            f"Given what has been played so far in this composition, "
                            f"what duration should the {voice_label} note hold on M{measure} {sub_lbl}?"
                        ),
                        criteria=dict(_DURATION_CRITERIA),
                    )
                )

        callc_qs.extend(
            [
                DecisionQuestion(
                    key=f"{v_low}_articulation",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what articulation should {voice_label} use in measure {measure}?"
                    ),
                    criteria=dict(_ARTICULATION_CRITERIA),
                ),
                DecisionQuestion(
                    key=f"{v_low}_dynamic",
                    qtype="choice",
                    instructions=(
                        f"Given what has been played so far in this composition, "
                        f"what dynamic should {voice_label} use in measure {measure}?"
                    ),
                    criteria=dict(_DYNAMIC_CRITERIA),
                ),
            ]
        )

        callc_answers = self._ask(stage, callc_qs, state_override=_make_state())

        articulation = self._select_choice(
            callc_answers, f"{v_low}_articulation", _ARTICULATION_CRITERIA, "legato"
        )
        dynamic = self._select_choice(
            callc_answers,
            f"{v_low}_dynamic",
            _DYNAMIC_VELOCITY,
            self._planned_opening_dynamic,
        )

        for t in onsets:
            sub_lbl = slot_info[t][2]
            plan_t = onset_plans[t]
            m_t = plan_t["mode"]
            if m_t == "chord":
                quality = self._select_choice(
                    callc_answers, f"{v_low}_t{t}_chord_quality", qual_criteria, "major"
                )
                inversion = self._select_choice(
                    callc_answers,
                    f"{v_low}_t{t}_chord_inversion",
                    _CHORD_INVERSION_CRITERIA,
                    "root_position",
                )
                chord_style = self._select_choice(
                    callc_answers,
                    f"{v_low}_t{t}_chord_style",
                    _VOICING_STYLE_CRITERIA,
                    "chord_block",
                )
                dur_key = self._select_choice(
                    callc_answers, f"{v_low}_t{t}_duration", _DURATION_BEATS, "quarter"
                )
                plan_t["quality"] = quality
                plan_t["quality_ans"] = callc_answers.get(f"{v_low}_t{t}_chord_quality")
                plan_t["inversion"] = inversion
                plan_t["inv_ans"] = callc_answers.get(f"{v_low}_t{t}_chord_inversion")
                plan_t["chord_style"] = chord_style
                plan_t["style_ans"] = callc_answers.get(f"{v_low}_t{t}_chord_style")
                plan_t["dur_key"] = dur_key
                plan_t["dur_ans"] = callc_answers.get(f"{v_low}_t{t}_duration")
                voice_decisions.extend(
                    [
                        {
                            "decision": f"{v_low}_t{t}_chord_quality",
                            "voice": voice,
                            "tick_offset": t,
                            "answer": quality,
                        },
                        {
                            "decision": f"{v_low}_t{t}_chord_inversion",
                            "voice": voice,
                            "tick_offset": t,
                            "answer": inversion,
                        },
                        {
                            "decision": f"{v_low}_t{t}_chord_style",
                            "voice": voice,
                            "tick_offset": t,
                            "answer": chord_style,
                        },
                        {
                            "decision": f"{v_low}_t{t}_duration",
                            "voice": voice,
                            "tick_offset": t,
                            "answer": dur_key,
                            "duration_beats": _DURATION_BEATS[dur_key],
                        },
                    ]
                )
            elif m_t == "free_voicing":
                note_count = int(plan_t["note_count"])
                dur_keys: list[str] = []
                dur_ans_list: list[DecisionAnswer | None] = []
                for idx_n in range(1, note_count + 1):
                    d_key = f"{v_low}_t{t}_n{idx_n}_duration"
                    d_val = self._select_choice(
                        callc_answers, d_key, _DURATION_BEATS, "quarter"
                    )
                    dur_keys.append(d_val)
                    dur_ans_list.append(callc_answers.get(d_key))
                    voice_decisions.append(
                        {
                            "decision": d_key,
                            "voice": voice,
                            "tick_offset": t,
                            "note_index": idx_n,
                            "answer": d_val,
                            "duration_beats": _DURATION_BEATS[d_val],
                        }
                    )
                a_key = f"{v_low}_t{t}_action"
                action_val = self._select_choice(
                    callc_answers, a_key, _VOICING_STYLE_CRITERIA, "chord_block"
                )
                action_ans = callc_answers.get(a_key)
                voice_decisions.append(
                    {
                        "decision": a_key,
                        "voice": voice,
                        "tick_offset": t,
                        "answer": action_val,
                    }
                )
                plan_t["dur_keys"] = dur_keys
                plan_t["dur_ans_list"] = dur_ans_list
                plan_t["action"] = action_val
                plan_t["action_ans"] = action_ans
            else:  # single_note
                dur_key = self._select_choice(
                    callc_answers, f"{v_low}_t{t}_duration", _DURATION_BEATS, "quarter"
                )
                plan_t["dur_key"] = dur_key
                plan_t["dur_ans"] = callc_answers.get(f"{v_low}_t{t}_duration")
                voice_decisions.append(
                    {
                        "decision": f"{v_low}_t{t}_duration",
                        "voice": voice,
                        "tick_offset": t,
                        "subdivision": sub_lbl,
                        "answer": dur_key,
                        "duration_beats": _DURATION_BEATS[dur_key],
                    }
                )

        voice_decisions.extend(
            [
                {"decision": f"{v_low}_articulation", "voice": voice, "answer": articulation},
                {"decision": f"{v_low}_dynamic", "voice": voice, "answer": dynamic},
            ]
        )

        return {
            "voice": voice,
            "onsets": onsets,
            "onset_plans": onset_plans,
            "articulation": articulation,
            "dynamic": dynamic,
            "new_decisions": voice_decisions[base_len:],
        }

    def _empty_voice_plan(self, voice: str) -> dict[str, Any]:
        return {
            "voice": voice,
            "onsets": [],
            "onset_plans": {},
            "articulation": "legato",
            "dynamic": self._planned_opening_dynamic,
            "new_decisions": [],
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

    def _render_v1_bar_context(
        self,
        measure: int,
        ticks_in_bar: int,
        slot_info: list[tuple[int, int, str, float]],
        sustain_choice: str,
        soft_choice: str,
        v1_plan: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Purely render V1's completed bar into ABC and structured per-onset events for V2."""
        sim_v1 = self._simulate_measure_candidate(
            measure=measure,
            ticks_in_bar=ticks_in_bar,
            slot_info=slot_info,
            sustain_choice=sustain_choice,
            soft_choice=soft_choice,
            v1_plan=v1_plan,
            v2_plan=self._empty_voice_plan("V2"),
            variant_rank=0,
        )
        abc_res = render_abc_score(
            self._abc_header_dict(),
            sim_v1["abc_ticks"],
            max_beats=max(8, (len(sim_v1["abc_ticks"]) + 3) // 4 + 2),
            max_chars=4096,
        )
        v1_bars = [
            line[len("[V:1] ") :].strip()
            for line in str(abc_res.get("abc") or "").splitlines()
            if line.startswith("[V:1] ")
        ]
        v1_abc = " ".join(v1_bars).rstrip(" |").strip() or "z"

        v1_events: list[dict[str, Any]] = []
        for tick_offset, st in enumerate(sim_v1["sim_ticks"]):
            v1_struck = [n for n in st["newly_struck"] if n.voice == "V1"]
            if not v1_struck:
                continue
            v1_events.append(
                {
                    "tick_offset": tick_offset,
                    "beat": st["beat"],
                    "subdivision": st["sub_label"],
                    "style": st["v1_style"],
                    "notes": [
                        {
                            "note_name": n.note_name,
                            "midi": n.midi,
                            "duration_beats": n.duration_beats,
                            "articulation": n.articulation,
                        }
                        for n in v1_struck
                    ],
                }
            )
        return v1_abc, v1_events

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

    @staticmethod
    def _enforce_voice_note_cap(
        active_notes: list[ActiveNote],
        voice: str,
        new_count: int,
        sustain_down: bool,
    ) -> list[ActiveNote]:
        """Strictly cap non-pedal active notes per voice at MAX_NOTES_PER_VOICE (4)."""
        held = [
            n
            for n in active_notes
            if n.voice == voice and not n.sustained_by_pedal
        ]
        excess = len(held) + new_count - MAX_NOTES_PER_VOICE
        if excess <= 0:
            return active_notes

        # Evict shortest-remaining held notes in this voice first
        held_sorted = sorted(held, key=lambda n: (n.remaining_beats, n.midi))
        to_evict_ids = {id(n) for n in held_sorted[:excess]}
        updated: list[ActiveNote] = []
        for n in active_notes:
            if id(n) in to_evict_ids:
                if sustain_down:
                    updated.append(replace(n, sustained_by_pedal=True))
                continue
            updated.append(n)
        return updated

    def _simulate_measure_candidate(
        self,
        measure: int,
        ticks_in_bar: int,
        slot_info: list[tuple[int, int, str, float]],
        sustain_choice: str,
        soft_choice: str,
        v1_plan: dict[str, Any],
        v2_plan: dict[str, Any],
        variant_rank: int = 0,
    ) -> dict[str, Any]:
        """Purely simulate an entire two-voice measure across all 16th ticks without mutating real state."""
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
        last_v1_action = self._planned_last_v1_action
        last_v2_action = self._planned_last_v2_action

        voice_plans = {"V1": v1_plan, "V2": v2_plan}
        sim_ticks: list[dict[str, Any]] = []
        cand_abc_ticks: list[dict[str, Any]] = []
        last_tick_measure = measure
        last_tick_beat = slot_info[0][3] if slot_info else self._planned_beat

        for t in range(ticks_in_bar):
            beat_num, sub_idx, sub_label, tick_beat = slot_info[t]
            slot_notes: list[dict[str, Any]] = []
            slot_styles: dict[str, str] = {"V1": "rest", "V2": "rest"}

            for voice in _VOICES:
                v_plan = voice_plans[voice]
                onset_plan = v_plan["onset_plans"].get(t)
                if onset_plan is None:
                    has_held = any(
                        n.voice == voice and not n.sustained_by_pedal for n in sim_active
                    )
                    slot_styles[voice] = "holding" if has_held else "rest"
                    continue

                vel = _DYNAMIC_VELOCITY.get(
                    str(v_plan["dynamic"]),
                    _DYNAMIC_VELOCITY.get(self._planned_opening_dynamic, 72),
                )
                artic = str(v_plan["articulation"])
                pitch_criteria = self._pitch_criteria_for_voice(voice)
                used_midis_now = {
                    n.midi
                    for n in sim_active
                    if n.voice == voice and not n.sustained_by_pedal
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
                        _VOICING_STYLE_CRITERIA,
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
                        max_notes=MAX_NOTES_PER_VOICE,
                    )
                    voice_slot_notes = [
                        {
                            "midi": midi,
                            "note_name": midi_to_note_name(midi),
                            "voice": voice,
                            "duration_beats": c_dur_beats,
                            "velocity": vel,
                            "articulation": artic,
                        }
                        for midi in c_pitches
                    ]
                    eff_style = (
                        "chord_roll"
                        if c_style == "chord_roll" and len(voice_slot_notes) >= 2
                        else (
                            "single_note"
                            if len(voice_slot_notes) == 1
                            else "chord_block"
                        )
                    )
                    slot_styles[voice] = eff_style
                    slot_notes.extend(voice_slot_notes)

                elif o_mode == "single_note":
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
                    slot_notes.append(
                        {
                            "midi": midi,
                            "note_name": midi_to_note_name(midi),
                            "voice": voice,
                            "duration_beats": dur_beats,
                            "velocity": vel,
                            "articulation": artic,
                        }
                    )
                    slot_styles[voice] = "single_note"

                else:  # free_voicing (2..4 custom notes)
                    notes_picked = list(onset_plan["notes_picked"])
                    pitch_ans_list = list(onset_plan["pitch_ans_list"])
                    dur_keys = list(onset_plan["dur_keys"])
                    dur_ans_list = list(onset_plan["dur_ans_list"])
                    voice_slot_notes: list[dict[str, Any]] = []
                    slot_seen_midis: set[int] = set()
                    for idx_n, (base_midi, base_name) in enumerate(notes_picked):
                        ranked_pitches = self._ranked_options(
                            pitch_ans_list[idx_n],
                            pitch_criteria,
                            base_name,
                        )
                        ranked_durs = self._ranked_options(
                            dur_ans_list[idx_n],
                            _DURATION_BEATS,
                            dur_keys[idx_n],
                        )
                        if variant_rank == 0:
                            midi = base_midi
                            dur_key = dur_keys[idx_n]
                        else:
                            if variant_rank < len(ranked_pitches):
                                midi = note_name_to_midi(ranked_pitches[variant_rank])
                            else:
                                exclude = {
                                    note_name_to_midi(p)
                                    for p in ranked_pitches
                                    if p in pitch_criteria
                                } | used_midis_now | slot_seen_midis
                                midi = self._pick_harmonious_fallback(
                                    base_midi,
                                    pitch_criteria,
                                    exclude,
                                    prefer_up=(variant_rank % 2 == 1),
                                )
                            if midi in slot_seen_midis or midi in used_midis_now:
                                midi = self._pick_harmonious_fallback(
                                    midi,
                                    pitch_criteria,
                                    used_midis_now | slot_seen_midis,
                                    prefer_up=(idx_n > 0),
                                )
                            dur_key = ranked_durs[
                                min(variant_rank, len(ranked_durs) - 1)
                            ]
                        slot_seen_midis.add(midi)
                        voice_slot_notes.append(
                            {
                                "midi": midi,
                                "note_name": midi_to_note_name(midi),
                                "voice": voice,
                                "duration_beats": _DURATION_BEATS[dur_key],
                                "velocity": vel,
                                "articulation": artic,
                            }
                        )
                    voice_slot_notes = voice_slot_notes[:MAX_NOTES_PER_VOICE]
                    ranked_actions = self._ranked_options(
                        onset_plan["action_ans"],
                        _VOICING_STYLE_CRITERIA,
                        onset_plan["action"],
                    )
                    act_style = (
                        onset_plan["action"]
                        if variant_rank == 0 or len(voice_slot_notes) < 2
                        else ranked_actions[min(variant_rank, len(ranked_actions) - 1)]
                    )
                    eff_style = (
                        "chord_roll"
                        if act_style == "chord_roll" and len(voice_slot_notes) >= 2
                        else (
                            "single_note"
                            if len(voice_slot_notes) == 1
                            else "chord_block"
                        )
                    )
                    slot_styles[voice] = eff_style
                    slot_notes.extend(voice_slot_notes)

            new_midis = {n["midi"] for n in slot_notes}
            sim_active = [n for n in sim_active if n.midi not in new_midis]

            # Enforce <= 4 non-pedal active notes per voice before appending newly struck notes
            for voice in _VOICES:
                v_new_cnt = sum(1 for n in slot_notes if n["voice"] == voice)
                if v_new_cnt > 0:
                    sim_active = self._enforce_voice_note_cap(
                        sim_active,
                        voice=voice,
                        new_count=v_new_cnt,
                        sustain_down=sim_pedals.sustain,
                    )
            pre_existing = [replace(n) for n in sim_active]

            newly_struck: list[ActiveNote] = []
            for voice in _VOICES:
                voice_items = sorted(
                    (n for n in slot_notes if n["voice"] == voice),
                    key=lambda x: x["midi"],
                )[:MAX_NOTES_PER_VOICE]
                for item in voice_items:
                    active = ActiveNote(
                        midi=item["midi"],
                        note_name=item["note_name"],
                        voice=voice,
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

            v1_cnt = sum(1 for n in newly_struck if n.voice == "V1")
            v2_cnt = sum(1 for n in newly_struck if n.voice == "V2")
            v1_rolled = slot_styles["V1"] == "chord_roll" and v1_cnt >= 2
            v2_rolled = slot_styles["V2"] == "chord_roll" and v2_cnt >= 2

            roll_frames = (
                self._apply_roll_stagger_and_build_frames(
                    newly_struck=newly_struck,
                    pre_existing=[
                        n
                        for n in pre_existing
                        if n.midi not in {st.midi for st in newly_struck}
                    ],
                    v1_rolled=v1_rolled,
                    v2_rolled=v2_rolled,
                    step_beats=_SIXTEENTH_STEP_BEATS,
                    bpm=self._planned_bpm,
                )
                if newly_struck
                else []
            )

            if v1_cnt == 0:
                v1_style = (
                    "holding"
                    if self._count_voice_held(sim_active, "V1") > 0
                    else "rest"
                )
                last_v1_action = "hold_or_rest"
            elif v1_rolled:
                v1_style = "chord_roll"
                last_v1_action = "chord_roll"
            elif v1_cnt == 1:
                v1_style = "single_note"
                last_v1_action = "single_note"
            else:
                v1_style = slot_styles["V1"]
                last_v1_action = slot_styles["V1"]

            if v2_cnt == 0:
                v2_style = (
                    "holding"
                    if self._count_voice_held(sim_active, "V2") > 0
                    else "rest"
                )
                last_v2_action = "hold_or_rest"
            elif v2_rolled:
                v2_style = "chord_roll"
                last_v2_action = "chord_roll"
            elif v2_cnt == 1:
                v2_style = "single_note"
                last_v2_action = "single_note"
            else:
                v2_style = slot_styles["V2"]
                last_v2_action = slot_styles["V2"]

            active_on_strike = [replace(n) for n in sim_active]
            pedals_on_strike = PedalState(
                sustain=sim_pedals.sustain,
                soft=sim_pedals.soft,
            )
            v1_active_on_strike = self._count_voice_held(sim_active, "V1")
            v2_active_on_strike = self._count_voice_held(sim_active, "V2")

            abc_tick = {
                "measure": measure,
                "beat": round(tick_beat, 3),
                "subdivision_index": sub_idx,
                "v1_notes": [
                    {
                        "note_name": n.note_name,
                        "midi": n.midi,
                        "duration_beats": n.duration_beats,
                        "articulation": n.articulation,
                    }
                    for n in newly_struck
                    if n.voice == "V1"
                ],
                "v2_notes": [
                    {
                        "note_name": n.note_name,
                        "midi": n.midi,
                        "duration_beats": n.duration_beats,
                        "articulation": n.articulation,
                    }
                    for n in newly_struck
                    if n.voice == "V2"
                ],
                "v1_held": v1_active_on_strike > 0,
                "v2_held": v2_active_on_strike > 0,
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

            v1_active_after = self._count_voice_held(sim_active, "V1")
            v2_active_after = self._count_voice_held(sim_active, "V2")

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
                    "v1_active_on_strike": v1_active_on_strike,
                    "v2_active_on_strike": v2_active_on_strike,
                    "v1_active_after_release": v1_active_after,
                    "v2_active_after_release": v2_active_after,
                    "v1_style": v1_style,
                    "v2_style": v2_style,
                    "last_v1_action": last_v1_action,
                    "last_v2_action": last_v2_action,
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
                "voice": n.voice,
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
            "last_v1_action": last_v1_action,
            "last_v2_action": last_v2_action,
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
        """Build projected post-Candidate-1 ABC & Measure M+1 metadata for speculative V1 prefetch."""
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

        next_measure_in_phrase = (
            0 if next_measure <= 0 else ((next_measure - 1) % 4) + 1
        )
        projected_total_measures = max(
            self._planned_measures_composed + 1,
            len(
                {
                    t.get("measure")
                    for t in sim_abc_ticks
                    if t.get("measure") is not None
                }
            ),
        )
        projected_opening_motif_abc = self._compute_opening_motif_abc(sim_abc_ticks)

        projected_state: dict[str, Any] = {
            "composition_played_so_far": abc_score,
            "composition_principles": self._composition_principles,
            "key_signature": self._planned_key_signature,
            "time_signature": self._planned_time_signature,
            "bpm": self._planned_bpm,
            "musical_style": self._planned_musical_style,
            "v1_clef": self._planned_v1_clef,
            "v2_clef": self._planned_v2_clef,
            "opening_dynamic": self._planned_opening_dynamic,
            "pickup_measure": self._planned_pickup_measure,
            "measure": next_measure,
            "measure_in_phrase": next_measure_in_phrase,
            "total_measures_composed": projected_total_measures,
            "beat": round(next_beat, 2),
            "subdivision_index": next_sub_idx,
            "subdivision_label": next_sub_label,
            "v1_active_count": self._count_voice_held(end_active, "V1"),
            "v2_active_count": self._count_voice_held(end_active, "V2"),
            "v1_max_notes": MAX_NOTES_PER_VOICE,
            "v2_max_notes": MAX_NOTES_PER_VOICE,
            "last_v1_action": cand["last_v1_action"],
            "last_v2_action": cand["last_v2_action"],
            "held_notes": [
                {
                    "note": n.note_name,
                    "voice": n.voice,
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
            "unresolved_tension_beats": self._planned_unresolved_tension_beats,
            "composition_so_far": comp_ctx,
            "current_measure_decisions": [],
        }
        if projected_opening_motif_abc:
            projected_state["opening_motif_abc"] = projected_opening_motif_abc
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
        v1_plan: dict[str, Any],
        v2_plan: dict[str, Any],
        measure_decisions: list[dict[str, Any]],
        rejected_attempts: list[dict[str, Any]],
        allow_speculative_prefetch: bool,
        will_hit_max_steps: bool,
        max_remaining_steps: int | None,
    ) -> dict[str, Any]:
        """Evaluate combined V1+V2 measure candidates 1..K + is_song_done concurrently with M+1 V1 prefetch."""
        k = max(1, min(5, int(self._superposition_candidates)))
        candidates = [
            self._simulate_measure_candidate(
                measure=measure,
                ticks_in_bar=ticks_in_bar,
                slot_info=slot_info,
                sustain_choice=sustain_choice,
                soft_choice=soft_choice,
                v1_plan=v1_plan,
                v2_plan=v2_plan,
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

        # Launch speculative Measure M+1 V1 Rhythm & Pedals prefetch concurrently with Super-Positioning
        self._cancel_speculative_prefetch()
        with self._executor_lock:
            executor = self._executor
        if allow_speculative_prefetch and not will_hit_max_steps and executor is not None:
            spec_questions = self._build_v1_rhythm_stage1_questions(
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
        """Commit simulated measure ticks, update live scroll & ABC score, and enqueue ScheduledEvents."""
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

        base_tick_index = self._planned_tick_index
        new_scroll_notes: list[ScrollNote] = []
        new_abc_ticks: list[dict[str, Any]] = []
        tick_events: list[ScheduledEvent] = []

        for offset, st in enumerate(cand["sim_ticks"]):
            tick_idx = base_tick_index + offset
            self._planned_last_v1_action = st["last_v1_action"]
            self._planned_last_v2_action = st["last_v2_action"]
            self._append_composition_history_tick(
                measure=st["measure"],
                beat_num=st["beat_num"],
                sub_label=st["sub_label"],
                newly_struck=st["newly_struck"],
                v1_style=st["v1_style"],
                v2_style=st["v2_style"],
            )
            beats_count = len(self._planned_composition_history)
            new_abc_ticks.append(st["abc_tick"])

            for n in st["newly_struck"]:
                new_scroll_notes.append(
                    ScrollNote(
                        start_tick=tick_idx,
                        duration_ticks=duration_beats_to_abc_units(n.duration_beats),
                        midi=n.midi,
                        note_name=n.note_name,
                        voice=n.voice,
                        measure=st["measure"],
                        articulation=n.articulation,
                        rolled="rolled" in n.articulation.lower(),
                    )
                )

            self._event_index += 1
            tick_events.append(
                ScheduledEvent(
                    event_index=self._event_index,
                    tick_index=tick_idx,
                    instrument=self._planned_instrument,
                    key_signature=self._planned_key_signature,
                    time_signature=self._planned_time_signature,
                    bpm=self._planned_bpm,
                    v1_clef=self._planned_v1_clef,
                    v2_clef=self._planned_v2_clef,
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
                    v1_active_on_strike=st["v1_active_on_strike"],
                    v2_active_on_strike=st["v2_active_on_strike"],
                    v1_active_after_release=st["v1_active_after_release"],
                    v2_active_after_release=st["v2_active_after_release"],
                    is_ending=False,
                    v1_style=st["v1_style"],
                    v2_style=st["v2_style"],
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
            )

        self._planned_tick_index = base_tick_index + len(cand["sim_ticks"])
        with self._live_lock:
            prev_total_ticks = len(self._planned_abc_ticks)
            self._planned_abc_ticks.extend(new_abc_ticks)
            self._planned_scroll_notes.extend(new_scroll_notes)
            self._live_abc_score = self._render_full_abc_locked()
            self._planned_measures_composed += 1
            motif_limit = 2 * self._units_per_measure()
            if self._planned_abc_ticks and (
                not self._planned_opening_motif_abc or prev_total_ticks < motif_limit
            ):
                self._planned_opening_motif_abc = self._render_opening_motif_abc(
                    self._planned_abc_ticks[:motif_limit]
                )

        for event in tick_events:
            self._enqueue_event(event)
            self._planned_last_was_rest = event.is_rest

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
        """Melody-First Cross-Voice Measure Planning: V1 Rhythm & Pedals -> V1 Notes -> V2 Rhythm -> V2 Notes -> Super-Positioning + M+1 V1 Prefetch."""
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
        v1_stage1_questions = self._build_v1_rhythm_stage1_questions(measure, beat_nums)
        v2_stage1_questions = self._build_v2_rhythm_stage1_questions(measure, beat_nums)
        skeleton_criteria = (
            self._build_active_beat_skeleton_criteria(beat_nums)
            if len(beat_nums) > 1
            else {}
        )
        default_skeleton = str(beat_nums[0])

        rejected_attempts: list[dict[str, Any]] = []
        best_attempt_bundle: dict[str, Any] | None = None
        accepted_bundle: dict[str, Any] | None = None
        retries_used = 0
        cand1_accepted_directly = False
        cand1_done_noul = 0.0
        fast_path_rest_measure = False

        initial_active = [replace(n) for n in self._planned_active_notes]

        def _expand_onsets(masks: dict[int, str]) -> list[int]:
            onsets: list[int] = []
            for b in beat_nums:
                mask = masks.get(b)
                if not mask:
                    continue
                for s in range(4):
                    if mask[s] == "x" and (b, s) in slot_by_bs:
                        onsets.append(slot_by_bs[(b, s)])
            return sorted(onsets)

        def _extract_skeleton(
            stage1_answers: dict[str, DecisionAnswer], key: str
        ) -> tuple[str, list[int]]:
            if len(beat_nums) <= 1:
                return default_skeleton, [beat_nums[0]]
            skel_str = self._select_choice(
                stage1_answers, key, skeleton_criteria, default_skeleton
            )
            beats = [int(part) for part in skel_str.split(",") if part]
            return skel_str, beats or [beat_nums[0]]

        def _ask_voice_beat_masks(
            voice: str,
            stage_name: str,
            active_beats: list[int],
            measure_decisions: list[dict[str, Any]],
            v1_abc: str | None = None,
            v1_events: list[dict[str, Any]] | None = None,
        ) -> dict[int, str]:
            v_low = voice.lower()
            mask_qs = self._build_voice_beat_mask_questions(
                voice=voice,
                measure=measure,
                active_beats=active_beats,
                slot_by_bs=slot_by_bs,
            )
            mask_answers = self._ask(
                stage_name,
                mask_qs,
                state_override=self._make_measure_state(
                    measure_decisions,
                    rejected_attempts,
                    v1_abc=v1_abc,
                    v1_events=v1_events,
                ),
            )
            masks: dict[int, str] = {}
            for b in active_beats:
                valid_masks = self._valid_active_masks_for_beat(b, slot_by_bs)
                default_mask = "x..." if "x..." in valid_masks else next(iter(valid_masks))
                chosen_mask = self._select_choice(
                    mask_answers, f"{v_low}_b{b}_mask", valid_masks, default_mask
                )
                masks[b] = chosen_mask
                measure_decisions.append(
                    {
                        "decision": f"{v_low}_b{b}_mask",
                        "voice": voice,
                        "beat": b,
                        "answer": chosen_mask,
                    }
                )
            return masks

        for attempt in range(self._superposition_max_retries + 1):
            self._check_stopped()
            measure_decisions: list[dict[str, Any]] = []

            # Step 1A: V1 Rhythm & Pedals Stage 1 (0ms when satisfied from _spec_measure_future)
            v1_stage1_answers: dict[str, DecisionAnswer] | None = None
            if attempt == 0:
                v1_stage1_answers = self._consume_speculative_measure_prefetch(
                    measure=measure,
                    start_beat=start_beat,
                    ticks_in_bar=ticks_in_bar,
                    v1_grid_questions=v1_stage1_questions,
                )
            else:
                self._cancel_speculative_prefetch()

            if v1_stage1_answers is None:
                v1_stage1_answers = self._ask(
                    "V1 Rhythm & Pedals",
                    v1_stage1_questions,
                    state_override=self._make_measure_state(
                        measure_decisions, rejected_attempts
                    ),
                )

            v1_plays, v1_onset_prob = self._select_noul_bool(
                v1_stage1_answers.get("v1_has_onsets")
            )
            v1_skel_str, v1_active_beats = _extract_skeleton(
                v1_stage1_answers, "v1_beat_skeleton"
            )
            sustain_choice = self._select_choice(
                v1_stage1_answers, "sustain_pedal", _SUSTAIN_PEDAL_CRITERIA, "up"
            )
            soft_choice = self._select_choice(
                v1_stage1_answers, "soft_pedal", _SOFT_PEDAL_CRITERIA, "up"
            )

            measure_decisions.append(
                {
                    "decision": "v1_has_onsets",
                    "voice": "V1",
                    "answer": "yes" if v1_plays else "no",
                    "probability": round(v1_onset_prob, 4),
                }
            )
            measure_decisions.append(
                {"decision": "sustain_pedal", "answer": sustain_choice}
            )
            measure_decisions.append(
                {"decision": "soft_pedal", "answer": soft_choice}
            )

            # Step 1B: V1 Rhythm active beat subdivisions (only if v1_has_onsets is True)
            if v1_plays:
                if len(beat_nums) > 1:
                    measure_decisions.append(
                        {
                            "decision": "v1_beat_skeleton",
                            "voice": "V1",
                            "answer": v1_skel_str,
                        }
                    )
                v1_masks = _ask_voice_beat_masks(
                    voice="V1",
                    stage_name="V1 Rhythm",
                    active_beats=v1_active_beats,
                    measure_decisions=measure_decisions,
                )
                v1_onsets = _expand_onsets(v1_masks)
            else:
                v1_masks = {}
                v1_onsets = []

            # Step 2: V1 Notes (skipped cleanly when v1_onsets is empty)
            v1_plan = self._plan_voice_measure(
                voice="V1",
                measure=measure,
                onsets=v1_onsets,
                slot_info=slot_info,
                base_decisions=measure_decisions,
                initial_active_notes=initial_active,
                rejected_attempts=rejected_attempts,
            )
            measure_decisions.extend(v1_plan["new_decisions"])
            current_measure_v1_abc, current_measure_v1_events = (
                self._render_v1_bar_context(
                    measure=measure,
                    ticks_in_bar=ticks_in_bar,
                    slot_info=slot_info,
                    sustain_choice=sustain_choice,
                    soft_choice=soft_choice,
                    v1_plan=v1_plan,
                )
            )

            # Step 3A: V2 Rhythm Stage 1 (SEEING current_measure_v1_abc & current_measure_v1_events)
            v2_stage1_answers = self._ask(
                "V2 Rhythm",
                v2_stage1_questions,
                state_override=self._make_measure_state(
                    measure_decisions,
                    rejected_attempts,
                    v1_abc=current_measure_v1_abc,
                    v1_events=current_measure_v1_events,
                ),
            )
            v2_plays, v2_onset_prob = self._select_noul_bool(
                v2_stage1_answers.get("v2_has_onsets")
            )
            v2_skel_str, v2_active_beats = _extract_skeleton(
                v2_stage1_answers, "v2_beat_skeleton"
            )
            measure_decisions.append(
                {
                    "decision": "v2_has_onsets",
                    "voice": "V2",
                    "answer": "yes" if v2_plays else "no",
                    "probability": round(v2_onset_prob, 4),
                }
            )

            # First-Sound Guard: Measure 1 (or pickup M0) must start with sound
            if not self._planned_abc_ticks and not v1_plays and not v2_plays:
                if v1_onset_prob >= v2_onset_prob:
                    v1_plays = True
                    measure_decisions.append(
                        {
                            "decision": "v1_has_onsets_guard",
                            "voice": "V1",
                            "answer": v1_skel_str,
                            "reason": "first_sound_guard",
                        }
                    )
                    if len(beat_nums) > 1:
                        measure_decisions.append(
                            {
                                "decision": "v1_beat_skeleton",
                                "voice": "V1",
                                "answer": v1_skel_str,
                            }
                        )
                    v1_masks = _ask_voice_beat_masks(
                        voice="V1",
                        stage_name="V1 Rhythm",
                        active_beats=v1_active_beats,
                        measure_decisions=measure_decisions,
                    )
                    v1_onsets = _expand_onsets(v1_masks)
                    v1_plan = self._plan_voice_measure(
                        voice="V1",
                        measure=measure,
                        onsets=v1_onsets,
                        slot_info=slot_info,
                        base_decisions=measure_decisions,
                        initial_active_notes=initial_active,
                        rejected_attempts=rejected_attempts,
                    )
                    measure_decisions.extend(v1_plan["new_decisions"])
                    current_measure_v1_abc, current_measure_v1_events = (
                        self._render_v1_bar_context(
                            measure=measure,
                            ticks_in_bar=ticks_in_bar,
                            slot_info=slot_info,
                            sustain_choice=sustain_choice,
                            soft_choice=soft_choice,
                            v1_plan=v1_plan,
                        )
                    )
                else:
                    v2_plays = True
                    measure_decisions.append(
                        {
                            "decision": "v2_has_onsets_guard",
                            "voice": "V2",
                            "answer": v2_skel_str,
                            "reason": "first_sound_guard",
                        }
                    )

            # Step 3B: V2 Rhythm active beat subdivisions (SEEING current_measure_v1_abc & current_measure_v1_events)
            if v2_plays:
                if len(beat_nums) > 1:
                    measure_decisions.append(
                        {
                            "decision": "v2_beat_skeleton",
                            "voice": "V2",
                            "answer": v2_skel_str,
                        }
                    )
                v2_masks = _ask_voice_beat_masks(
                    voice="V2",
                    stage_name="V2 Rhythm",
                    active_beats=v2_active_beats,
                    measure_decisions=measure_decisions,
                    v1_abc=current_measure_v1_abc,
                    v1_events=current_measure_v1_events,
                )
                v2_onsets = _expand_onsets(v2_masks)
            else:
                v2_masks = {}
                v2_onsets = []

            # Silent/Held Measure Fast Path: skip V2 Notes & Super-Positioning completely
            if not v1_onsets and not v2_onsets:
                silent_cand = self._simulate_measure_candidate(
                    measure=measure,
                    ticks_in_bar=ticks_in_bar,
                    slot_info=slot_info,
                    sustain_choice=sustain_choice,
                    soft_choice=soft_choice,
                    v1_plan=self._empty_voice_plan("V1"),
                    v2_plan=self._empty_voice_plan("V2"),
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

            # Step 4: V2 Notes (SEEING current_measure_v1_abc & current_measure_v1_events)
            v2_plan = self._plan_voice_measure(
                voice="V2",
                measure=measure,
                onsets=v2_onsets,
                slot_info=slot_info,
                base_decisions=measure_decisions,
                initial_active_notes=initial_active,
                rejected_attempts=rejected_attempts,
                v1_abc=current_measure_v1_abc,
                v1_events=current_measure_v1_events,
            )
            measure_decisions.extend(v2_plan["new_decisions"])

            # Step 5: Combined Two-Voice Measure Super-Positioning + is_song_done + Speculative M+1 V1 Prefetch
            eval_result = self._evaluate_measure_superposition(
                measure=measure,
                ticks_in_bar=ticks_in_bar,
                slot_info=slot_info,
                sustain_choice=sustain_choice,
                soft_choice=soft_choice,
                v1_plan=v1_plan,
                v2_plan=v2_plan,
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

    @staticmethod
    def _apply_roll_stagger_and_build_frames(
        newly_struck: list[ActiveNote],
        pre_existing: list[ActiveNote],
        v1_rolled: bool,
        v2_rolled: bool,
        step_beats: float,
        bpm: int,
    ) -> list[tuple[float, list[ActiveNote]]]:
        beat_sec = 60.0 / max(20, bpm)
        step_sec = max(0.05, float(step_beats) * beat_sec)
        cap_max = step_sec * 0.75

        for voice, is_rolled in (("V1", v1_rolled), ("V2", v2_rolled)):
            if not is_rolled:
                continue
            voice_notes = sorted(
                (n for n in newly_struck if n.voice == voice),
                key=lambda n: n.midi,
            )
            if len(voice_notes) < 2:
                continue
            raw_max = (len(voice_notes) - 1) * _ROLL_STAGGER_SEC
            dt = (
                _ROLL_STAGGER_SEC
                if raw_max <= cap_max
                else (cap_max / max(1, len(voice_notes) - 1))
            )
            for idx, note in enumerate(voice_notes):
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
                        self._live_playhead_tick = getattr(
                            event, "tick_index", self._live_playhead_tick
                        )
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
                    self._live_instrument = event.instrument
                    self._live_v1_clef = event.v1_clef
                    self._live_v2_clef = event.v2_clef
                    self._live_opening_dynamic = event.opening_dynamic
                    self._live_pickup_measure = event.pickup_measure
                    self._live_measure = event.measure
                    self._live_beat = event.beat
                    self._live_playhead_tick = event.tick_index
                    sub_idx, sub_label = format_beat_subdivision(event.beat)
                    self._live_subdivision_index = getattr(event, "subdivision_index", sub_idx)
                    self._live_subdivision_label = getattr(event, "subdivision_label", sub_label)
                    self._live_v1_style = event.v1_style
                    self._live_v2_style = event.v2_style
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
                    self._live_v1_active_count = event.v1_active_on_strike
                    self._live_v2_active_count = event.v2_active_on_strike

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
                    self._live_v1_active_count = event.v1_active_after_release
                    self._live_v2_active_count = event.v2_active_after_release
                    self._live_v1_style = (
                        "holding"
                        if self._count_voice_held(event.active_notes_after_release, "V1") > 0
                        else "idle"
                    )
                    self._live_v2_style = (
                        "holding"
                        if self._count_voice_held(event.active_notes_after_release, "V2") > 0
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
