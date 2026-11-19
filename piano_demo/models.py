"""Core data models and 88-key piano pitch utilities for piano_demo."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

MIDI_MIN = 21  # A0
MIDI_MAX = 108  # C8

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
class ActiveNote:
    """A single currently sounding or finger-held piano note."""

    midi: int
    note_name: str
    hand: str  # "LH" or "RH"
    finger: int  # 1..5
    duration_beats: float
    remaining_beats: float
    velocity: int  # 1..127
    articulation: str
    tied: bool = False
    sustained_by_pedal: bool = False
    onset_offset_sec: float = 0.0


@dataclass
class PedalState:
    """Current state of the pianist's damper (sustain) and una corda (soft) pedals."""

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
    key_signature: str = "C major"
    time_signature: str = "4/4"
    bpm: int = 0
    measure: int = 1
    beat: float = 1.0
    subdivision_index: int = 0
    subdivision_label: str = "1"
    active_notes: list[ActiveNote] = field(default_factory=list)
    pedals: PedalState = field(default_factory=PedalState)
    lh_free_fingers: int = 5
    rh_free_fingers: int = 5
    current_stage: str = "Idle"
    last_decision: DecisionTraceEntry | None = None
    error_message: str | None = None
    lh_clef: str = "Bass"
    rh_clef: str = "Treble"
    opening_dynamic: str = "mp"
    pickup_measure: bool = False
    queued_events: int = 0
    prebuffer_target: int = 3
    lh_technique: str = "idle"
    rh_technique: str = "idle"
    superposition_score: float = 0.0
    composition_beats_count: int = 0
    unresolved_tension_beats: int = 0
    superposition_retries: int = 0
    sound_good_verdict: str = ""


@dataclass
class ScheduledEvent:
    """Pre-planned musical event passed from the decision producer to the playback consumer."""

    event_index: int = 0
    key_signature: str = "C major"
    time_signature: str = "4/4"
    bpm: int = 100
    lh_clef: str = "Bass"
    rh_clef: str = "Treble"
    opening_dynamic: str = "mp"
    pickup_measure: bool = False
    measure: int = 1
    beat: float = 1.0
    subdivision_index: int = 0
    subdivision_label: str = "1"
    next_measure: int = 1
    next_beat: float = 1.0
    is_rest: bool = False
    step_beats: float = 1.0
    newly_struck: list[ActiveNote] = field(default_factory=list)
    active_notes_on_strike: list[ActiveNote] = field(default_factory=list)
    active_notes_after_release: list[ActiveNote] = field(default_factory=list)
    pedals: PedalState = field(default_factory=PedalState)
    lh_free_on_strike: int = 5
    rh_free_on_strike: int = 5
    lh_free_after_release: int = 5
    rh_free_after_release: int = 5
    is_ending: bool = False
    lh_technique: str = "idle"
    rh_technique: str = "idle"
    roll_frames: list[tuple[float, list[ActiveNote]]] = field(default_factory=list)
    superposition_score: float = 0.0
    composition_beats_count: int = 0
    unresolved_tension_beats: int = 0
    superposition_retries: int = 0
    sound_good_verdict: str = ""
