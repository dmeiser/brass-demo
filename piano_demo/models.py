"""Core data models, brass instrument specs, and pitch utilities for piano_demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import re

MIDI_MIN = 21  # A0
MIDI_MAX = 108  # C8
MAX_NOTES_PER_VOICE = 4


class BrassInstrumentId(StrEnum):
    """Canonical identifiers for supported brass instruments."""

    TUBA = "tuba"
    BARITONE_EUPHONIUM = "baritone_euphonium"
    TRUMPET = "trumpet"


DEFAULT_INSTRUMENT_ID = BrassInstrumentId.TUBA.value


@dataclass(frozen=True)
class InstrumentSpec:
    """Immutable specification for a selectable brass instrument."""

    id: str
    display_name: str
    midi_min: int
    midi_max: int
    note_min: str
    note_max: str
    abc_min: str
    abc_max: str
    default_clef: str
    transposition: str
    musicality_guidance: str = ""


BRASS_INSTRUMENTS: dict[str, InstrumentSpec] = {
    BrassInstrumentId.TUBA.value: InstrumentSpec(
        id=BrassInstrumentId.TUBA.value,
        display_name="Tuba",
        midi_min=28,
        midi_max=65,
        note_min="E1",
        note_max="F4",
        abc_min="E,,,",
        abc_max="F",
        default_clef="Bass",
        transposition="Concert pitch (C)",
        musicality_guidance=(
            "Foundational bass role with bold half notes and sustained anchors, yet capable of "
            "sixteenth-note, 32nd-note, and triplet runs—when Tuba plays fast, agile passages it "
            "creates a special pop of excitement and rhythmic contrast."
        ),
    ),
    BrassInstrumentId.BARITONE_EUPHONIUM.value: InstrumentSpec(
        id=BrassInstrumentId.BARITONE_EUPHONIUM.value,
        display_name="Baritone or Euphonium",
        midi_min=40,
        midi_max=70,
        note_min="E2",
        note_max="Bb4",
        abc_min="E,,",
        abc_max="_B",
        default_clef="Bass",
        transposition="Concert pitch (C)",
        musicality_guidance=(
            "Lyrical, warm tenor/baritone role balancing sustained half and quarter notes with "
            "expressive sixteenth-note, 32nd-note, and triplet figures—when Baritone/Euphonium "
            "plays fast, agile passages it creates a special pop of excitement."
        ),
    ),
    BrassInstrumentId.TRUMPET.value: InstrumentSpec(
        id=BrassInstrumentId.TRUMPET.value,
        display_name="Trumpet",
        midi_min=52,
        midi_max=84,
        note_min="E3",
        note_max="C6",
        abc_min="E,",
        abc_max="c'",
        default_clef="Treble",
        transposition="Concert pitch (sounding E3-C6 / written F#3-D6 in Bb)",
        musicality_guidance=(
            "Highly agile, active, and florid lead brass voice—favor lively phrasing, brisk "
            "sixteenth-note and 32nd-note flourishes, triplets, syncopation, and bright rhythmic momentum."
        ),
    ),
}

BRASS_INSTRUMENT_LIST: tuple[InstrumentSpec, ...] = tuple(BRASS_INSTRUMENTS.values())

_INSTRUMENT_ALIASES: dict[str, str] = {
    "tuba": BrassInstrumentId.TUBA.value,
    "baritone_euphonium": BrassInstrumentId.BARITONE_EUPHONIUM.value,
    "baritone": BrassInstrumentId.BARITONE_EUPHONIUM.value,
    "euphonium": BrassInstrumentId.BARITONE_EUPHONIUM.value,
    "baritone or euphonium": BrassInstrumentId.BARITONE_EUPHONIUM.value,
    "baritone/euphonium": BrassInstrumentId.BARITONE_EUPHONIUM.value,
    "trumpet": BrassInstrumentId.TRUMPET.value,
}


def normalize_instrument_id(
    value: str | BrassInstrumentId | InstrumentSpec | None,
) -> str:
    """Normalize an instrument identifier, alias, or spec to a canonical ID."""
    if value is None:
        return DEFAULT_INSTRUMENT_ID
    if isinstance(value, InstrumentSpec):
        return value.id
    if isinstance(value, BrassInstrumentId):
        return value.value
    if not isinstance(value, str):
        raise ValueError(f"Instrument must be a str or InstrumentSpec, got {type(value).__name__}")
    cleaned = value.strip().lower()
    if not cleaned:
        return DEFAULT_INSTRUMENT_ID
    canonical = _INSTRUMENT_ALIASES.get(cleaned)
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Unknown brass instrument {value!r}; expected one of {tuple(BRASS_INSTRUMENTS)}"
    )


def get_instrument_spec(
    instrument_id: str | BrassInstrumentId | InstrumentSpec | None = None,
) -> InstrumentSpec:
    """Return the `InstrumentSpec` for the given instrument (defaults to Tuba)."""
    return BRASS_INSTRUMENTS[normalize_instrument_id(instrument_id)]

_NOTE_NAMES_SHARP = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)
_BLACK_KEY_PCS = frozenset({1, 3, 6, 8, 10})
_LETTER_TO_PC = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_ACCIDENTAL_OFFSETS = {
    "": 0,
    "#": 1,
    "♯": 1,
    "##": 2,
    "x": 2,
    "b": -1,
    "♭": -1,
    "bb": -2,
}
_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#♯b♭x]{0,2})(-?\d+)\s*$")


def _validate_midi_88(midi: int) -> None:
    if isinstance(midi, bool) or not isinstance(midi, int):
        raise ValueError(f"MIDI note must be an int, got {type(midi).__name__}")
    if midi < MIDI_MIN or midi > MIDI_MAX:
        raise ValueError(
            f"MIDI note {midi} out of 88-key piano range ({MIDI_MIN}..{MIDI_MAX})"
        )


def midi_to_note_name(midi: int) -> str:
    """Convert an 88-key MIDI note number (21..108) to scientific pitch name."""
    _validate_midi_88(midi)
    octave = (midi // 12) - 1
    pc = midi % 12
    return f"{_NOTE_NAMES_SHARP[pc]}{octave}"


def note_name_to_midi(name: str) -> int:
    """Parse a note name (e.g. 'C4', 'C#4', 'Bb3') into an 88-key MIDI number."""
    if not isinstance(name, str):
        raise ValueError(f"Note name must be a str, got {type(name).__name__}")
    match = _NOTE_RE.match(name)
    if not match:
        raise ValueError(f"Invalid note name: {name!r}")

    letter, accidental, octave_str = match.groups()
    acc_key = accidental.lower() if accidental == "x" else accidental
    if acc_key not in _ACCIDENTAL_OFFSETS:
        raise ValueError(f"Unsupported accidental in note name: {name!r}")

    octave = int(octave_str)
    midi = (octave + 1) * 12 + _LETTER_TO_PC[letter.upper()] + _ACCIDENTAL_OFFSETS[acc_key]
    _validate_midi_88(midi)
    return midi


def is_black_key(midi: int) -> bool:
    """Return True if the given 88-key MIDI note is a black key."""
    _validate_midi_88(midi)
    return (midi % 12) in _BLACK_KEY_PCS


def midi_to_freq(midi: int) -> float:
    """Convert an 88-key MIDI note number to equal-temperament frequency in Hz."""
    _validate_midi_88(midi)
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


_SUBDIVISION_SUFFIXES = ("", "e", "&", "a")


def format_beat_subdivision(beat: float) -> tuple[int, str]:
    """Convert a 1-based beat position into `(subdivision_index, formatted_label)`.

    Examples: `1.0 -> (0, "1")`, `1.25 -> (1, "1e")`, `1.5 -> (2, "1&")`, `1.75 -> (3, "1a")`.
    """
    total_sixteenths = max(0, int(round(float(beat) * 4.0)))
    beat_num = total_sixteenths // 4
    sub_idx = total_sixteenths % 4
    return sub_idx, f"{beat_num}{_SUBDIVISION_SUFFIXES[sub_idx]}"


@dataclass
class ScrollNote:
    """A single note event positioned on the live composition scroll timeline."""

    start_tick: int
    duration_ticks: int
    midi: int
    note_name: str
    voice: str  # "V1" or "V2"
    measure: int
    articulation: str = "legato"
    rolled: bool = False


@dataclass
class ActiveNote:
    """A single currently sounding or held composition note."""

    midi: int
    note_name: str
    voice: str = "V1"  # "V1" or "V2"
    duration_beats: float = 0.25
    remaining_beats: float = 0.25
    velocity: int = 80  # 1..127
    articulation: str = "legato"
    tied: bool = False
    sustained_by_pedal: bool = False
    onset_offset_sec: float = 0.0


@dataclass
class PedalState:
    """Current state of the damper (sustain) and una corda (soft) pedals."""

    sustain: bool = False
    soft: bool = False


@dataclass
class DecisionTraceEntry:
    """One recorded decision step from the System One decision model."""

    step_id: int
    stage: str
    question: str
    choice: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    detail: str = ""


@dataclass
class PianoStateSnapshot:
    """Complete immutable-by-convention UI/observer snapshot of piano state."""

    status: str = "idle"
    instrument: str = DEFAULT_INSTRUMENT_ID
    key_signature: str = "C major"
    time_signature: str = "4/4"
    bpm: int = 0
    measure: int = 1
    beat: float = 1.0
    subdivision_index: int = 0
    subdivision_label: str = "1"
    playhead_tick: int = 0
    active_notes: list[ActiveNote] = field(default_factory=list)
    scroll_notes: list[ScrollNote] = field(default_factory=list)
    abc_score: str = ""
    pedals: PedalState = field(default_factory=PedalState)
    v1_active_count: int = 0
    v2_active_count: int = 0
    v1_max_notes: int = MAX_NOTES_PER_VOICE
    v2_max_notes: int = MAX_NOTES_PER_VOICE
    v1_clef: str = "Treble"
    v2_clef: str = "Bass"
    v1_style: str = "idle"
    v2_style: str = "idle"
    opening_dynamic: str = "mp"
    pickup_measure: bool = False
    queued_events: int = 0
    prebuffer_target: int = 8
    current_stage: str = "Idle"
    last_decision: DecisionTraceEntry | None = None
    error_message: str | None = None
    superposition_score: float = 0.0
    composition_beats_count: int = 0
    unresolved_tension_beats: int = 0
    superposition_retries: int = 0
    sound_good_verdict: str = ""


@dataclass
class ScheduledEvent:
    """Pre-planned musical event passed from the decision producer to the playback consumer."""

    event_index: int = 0
    tick_index: int = 0
    instrument: str = DEFAULT_INSTRUMENT_ID
    key_signature: str = "C major"
    time_signature: str = "4/4"
    bpm: int = 100
    v1_clef: str = "Treble"
    v2_clef: str = "Bass"
    opening_dynamic: str = "mp"
    pickup_measure: bool = False
    measure: int = 1
    beat: float = 1.0
    subdivision_index: int = 0
    subdivision_label: str = "1"
    next_measure: int = 1
    next_beat: float = 1.0
    is_rest: bool = False
    step_beats: float = 0.25
    newly_struck: list[ActiveNote] = field(default_factory=list)
    active_notes_on_strike: list[ActiveNote] = field(default_factory=list)
    active_notes_after_release: list[ActiveNote] = field(default_factory=list)
    pedals: PedalState = field(default_factory=PedalState)
    v1_active_on_strike: int = 0
    v2_active_on_strike: int = 0
    v1_active_after_release: int = 0
    v2_active_after_release: int = 0
    is_ending: bool = False
    v1_style: str = "idle"
    v2_style: str = "idle"
    roll_frames: list[tuple[float, list[ActiveNote]]] = field(default_factory=list)
    superposition_score: float = 0.0
    composition_beats_count: int = 0
    unresolved_tension_beats: int = 0
    superposition_retries: int = 0
    sound_good_verdict: str = ""
