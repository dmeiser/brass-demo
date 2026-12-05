"""Core data models, brass instrument specs, and pitch utilities for brass_demo."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import random
import re

MIDI_MIN = 21  # A0
MIDI_MAX = 108  # C8
MAX_NOTES_PER_VOICE = 1


class BrassInstrumentId(StrEnum):
    """Canonical identifiers for supported brass instruments."""

    TUBA = "tuba"
    EUPHONIUM = "euphonium"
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
    tessitura_min: int = 0
    tessitura_max: int = 0
    transpose_semitones: int = 0
    musicality_guidance: str = ""


BRASS_INSTRUMENTS: dict[str, InstrumentSpec] = {
    BrassInstrumentId.TUBA.value: InstrumentSpec(
        id=BrassInstrumentId.TUBA.value,
        display_name="Tuba",
        midi_min=28,
        midi_max=60,
        note_min="E1",
        note_max="C4",
        abc_min="E,,,",
        abc_max="C",
        default_clef="Bass",
        transposition="Concert pitch (C)",
        tessitura_min=34,
        tessitura_max=55,
        transpose_semitones=0,
        musicality_guidance=(
            "Foundational BBb contrabass role with bold half notes, pedal anchors, and warm "
            "walking or stepwise lines; breathe every 2-4 bars and keep fast passages in the "
            "comfortable mid-register."
        ),
    ),
    BrassInstrumentId.EUPHONIUM.value: InstrumentSpec(
        id=BrassInstrumentId.EUPHONIUM.value,
        display_name="Euphonium",
        midi_min=40,
        midi_max=70,
        note_min="E2",
        note_max="Bb4",
        abc_min="E,,",
        abc_max="_B",
        default_clef="Bass",
        transposition="Concert pitch (C)",
        tessitura_min=46,
        tessitura_max=65,
        transpose_semitones=0,
        musicality_guidance=(
            "Featured solo lyrical tenor/baritone voice with warm conical-bore tone, balancing "
            "expressive sustained tones with agile eighth and sixteenth-note phrases; take "
            "natural breathing pauses every 3-5 bars."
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
        transposition="Bb transposing (+M2 written; ABC written pitch)",
        tessitura_min=58,
        tessitura_max=79,
        transpose_semitones=-2,
        musicality_guidance=(
            "Agile, bright lead brass voice—favor fanfare motifs, lyrical melodies, syncopation, "
            "and crisp articulations; take natural breaths every 4-6 bars and rest after high "
            "register climaxes above G5."
        ),
    ),
}

BRASS_INSTRUMENT_LIST: tuple[InstrumentSpec, ...] = tuple(BRASS_INSTRUMENTS.values())

_INSTRUMENT_ALIASES: dict[str, str] = {
    "tuba": BrassInstrumentId.TUBA.value,
    "euphonium": BrassInstrumentId.EUPHONIUM.value,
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


class BrassStyleId(StrEnum):
    """Canonical identifiers for supported musical styles."""

    RANDOM = "random"
    BIG_BAND = "big_band"
    BRASS_FANFARE = "brass_fanfare"
    CLASSICAL_LYRICAL = "classical_lyrical"
    ROMANTIC_EXPRESSIVE = "romantic_expressive"
    JAZZ_SOLO = "jazz_solo"
    MINIMALIST_PULSE = "minimalist_pulse"


RANDOM_STYLE_ID = BrassStyleId.RANDOM.value
DEFAULT_STYLE_ID = RANDOM_STYLE_ID


@dataclass(frozen=True)
class StyleSpec:
    """Immutable specification for a selectable brass musical style."""

    id: str
    display_name: str
    guidance: str = ""
    key_pool: tuple[str, ...] = ()


BRASS_STYLES: dict[str, StyleSpec] = {
    BrassStyleId.BIG_BAND.value: StyleSpec(
        id=BrassStyleId.BIG_BAND.value,
        display_name="Big band",
        guidance=(
            "Swing-era big band brass solo: punchy syncopated horn kicks, swung eighth-note "
            "lines, call-and-response riffs, blues inflections, crisp accents/marcato, and "
            "driving shout-chorus energy."
        ),
        key_pool=(
            "Bb major",
            "Eb major",
            "F major",
            "Ab major",
            "C minor",
            "G minor",
            "F minor",
            "D minor",
            "C major",
        ),
    ),
    BrassStyleId.BRASS_FANFARE.value: StyleSpec(
        id=BrassStyleId.BRASS_FANFARE.value,
        display_name="Brass fanfare",
        guidance=(
            "Bold ceremonial brass fanfare: heroic fourths/fifths, triadic arpeggiations, "
            "dotted rhythms, crisp marcato/accented attacks, and resonant brass cadence."
        ),
        key_pool=(
            "Bb major",
            "Eb major",
            "F major",
            "C major",
            "G major",
            "D major",
            "Ab major",
        ),
    ),
    BrassStyleId.CLASSICAL_LYRICAL.value: StyleSpec(
        id=BrassStyleId.CLASSICAL_LYRICAL.value,
        display_name="Classical lyrical",
        guidance=(
            "Balanced classical solo: singable cantabile phrases, clear 4-bar antecedent/"
            "consequent arcs, diatonic passing motion, and clean legato/tenuto phrasing."
        ),
        key_pool=(
            "C major",
            "F major",
            "Bb major",
            "Eb major",
            "G major",
            "D major",
            "A minor",
            "D minor",
            "G minor",
        ),
    ),
    BrassStyleId.ROMANTIC_EXPRESSIVE.value: StyleSpec(
        id=BrassStyleId.ROMANTIC_EXPRESSIVE.value,
        display_name="Romantic expressive",
        guidance=(
            "Lush romantic brass solo: sweeping lyrical arcs, wide expressive dynamic swells, "
            "chromatic appoggiaturas, rubato-like rhythmic flexibility, and warm sustained climaxes."
        ),
        key_pool=(
            "Eb major",
            "Ab major",
            "Bb major",
            "F major",
            "Db major",
            "C minor",
            "G minor",
            "D minor",
            "F minor",
        ),
    ),
    BrassStyleId.JAZZ_SOLO.value: StyleSpec(
        id=BrassStyleId.JAZZ_SOLO.value,
        display_name="Jazz solo",
        guidance=(
            "Improvisatory jazz brass solo: syncopated phrasing, chord-tone/guide-tone lines, "
            "bebop chromatic enclosures, bluesy bends/turns, and dynamic conversational phrasing."
        ),
        key_pool=(
            "Bb major",
            "Eb major",
            "F major",
            "Ab major",
            "C minor",
            "G minor",
            "F minor",
            "D minor",
            "C major",
        ),
    ),
    BrassStyleId.MINIMALIST_PULSE.value: StyleSpec(
        id=BrassStyleId.MINIMALIST_PULSE.value,
        display_name="Minimalist pulse",
        guidance=(
            "Pulse-driven minimalist brass solo: steady rhythmic cells, gradual additive/subtractive "
            "motif shifts, crisp ostinato patterns, and subtle harmonic phase changes."
        ),
        key_pool=(
            "C major",
            "F major",
            "Bb major",
            "G major",
            "A minor",
            "D minor",
            "E minor",
            "G minor",
        ),
    ),
}

BRASS_STYLE_LIST: tuple[StyleSpec, ...] = tuple(BRASS_STYLES.values())

RANDOM_STYLE_SPEC = StyleSpec(
    id=RANDOM_STYLE_ID,
    display_name="Random",
    guidance="Randomly select one of the six brass musical styles at composition start.",
    key_pool=(),
)

BRASS_STYLE_OPTIONS: tuple[StyleSpec, ...] = (RANDOM_STYLE_SPEC, *BRASS_STYLE_LIST)

_STYLE_ALIASES: dict[str, str] = {
    "random": RANDOM_STYLE_ID,
    "big_band": BrassStyleId.BIG_BAND.value,
    "big band": BrassStyleId.BIG_BAND.value,
    "big-band": BrassStyleId.BIG_BAND.value,
    "brass_fanfare": BrassStyleId.BRASS_FANFARE.value,
    "brass fanfare": BrassStyleId.BRASS_FANFARE.value,
    "brass-fanfare": BrassStyleId.BRASS_FANFARE.value,
    "classical_lyrical": BrassStyleId.CLASSICAL_LYRICAL.value,
    "classical lyrical": BrassStyleId.CLASSICAL_LYRICAL.value,
    "classical-lyrical": BrassStyleId.CLASSICAL_LYRICAL.value,
    "romantic_expressive": BrassStyleId.ROMANTIC_EXPRESSIVE.value,
    "romantic expressive": BrassStyleId.ROMANTIC_EXPRESSIVE.value,
    "romantic-expressive": BrassStyleId.ROMANTIC_EXPRESSIVE.value,
    "jazz_solo": BrassStyleId.JAZZ_SOLO.value,
    "jazz solo": BrassStyleId.JAZZ_SOLO.value,
    "jazz-solo": BrassStyleId.JAZZ_SOLO.value,
    "minimalist_pulse": BrassStyleId.MINIMALIST_PULSE.value,
    "minimalist pulse": BrassStyleId.MINIMALIST_PULSE.value,
    "minimalist-pulse": BrassStyleId.MINIMALIST_PULSE.value,
}


def normalize_style_id(
    value: str | BrassStyleId | StyleSpec | None,
) -> str:
    """Normalize a style identifier, alias, or spec to a canonical style ID."""
    if value is None:
        return DEFAULT_STYLE_ID
    if isinstance(value, StyleSpec):
        return value.id
    if isinstance(value, BrassStyleId):
        return value.value
    if not isinstance(value, str):
        raise ValueError(f"Style must be a str or StyleSpec, got {type(value).__name__}")
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    if not cleaned:
        return DEFAULT_STYLE_ID
    canonical = _STYLE_ALIASES.get(cleaned)
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Unknown brass style {value!r}; expected one of {(RANDOM_STYLE_ID, *BRASS_STYLES)}"
    )


def get_style_spec(
    style_id: str | BrassStyleId | StyleSpec | None = None,
) -> StyleSpec:
    """Return the `StyleSpec` for the given style (defaults to `Random`)."""
    normalized = normalize_style_id(style_id)
    if normalized == RANDOM_STYLE_ID:
        return RANDOM_STYLE_SPEC
    return BRASS_STYLES[normalized]


def resolve_concrete_style_id(
    style_id: str | BrassStyleId | StyleSpec | None = None,
    rng: random.Random | None = None,
) -> str:
    """Resolve a user style (`'random'` or concrete) to one of the 6 concrete style IDs."""
    normalized = normalize_style_id(style_id)
    if normalized == RANDOM_STYLE_ID:
        chooser = rng.choice if rng is not None else random.choice
        return chooser(tuple(BRASS_STYLES.keys()))
    return normalized


def pick_key_for_style(
    style_id: str | BrassStyleId | StyleSpec | None = None,
    rng: random.Random | None = None,
) -> str:
    """Pick a brass-friendly key signature appropriate for the given style."""
    concrete_id = resolve_concrete_style_id(style_id, rng=rng)
    pool = BRASS_STYLES[concrete_id].key_pool or ("Bb major", "Eb major", "F major", "C major")
    chooser = rng.choice if rng is not None else random.choice
    return chooser(pool)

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
_NOTE_NAMES_FLAT = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "Gb",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_KEY_FIFTHS: dict[str, int] = {
    "c major": 0, "c": 0, "a minor": 0, "am": 0,
    "g major": 1, "g": 1, "e minor": 1, "em": 1,
    "d major": 2, "d": 2, "b minor": 2, "bm": 2,
    "a major": 3, "a": 3, "f# minor": 3, "f#m": 3,
    "e major": 4, "e": 4, "c# minor": 4, "c#m": 4,
    "b major": 5, "b": 5, "g# minor": 5, "g#m": 5,
    "f# major": 6, "f#": 6, "d# minor": 6, "d#m": 6,
    "c# major": 7, "c#": 7, "a# minor": 7, "a#m": 7,
    "f major": -1, "f": -1, "d minor": -1, "dm": -1,
    "bb major": -2, "bb": -2, "g minor": -2, "gm": -2,
    "eb major": -3, "eb": -3, "c minor": -3, "cm": -3,
    "ab major": -4, "ab": -4, "f minor": -4, "fm": -4,
    "db major": -5, "db": -5, "bb minor": -5, "bbm": -5,
    "gb major": -6, "gb": -6, "eb minor": -6, "ebm": -6,
    "cb major": -7, "cb": -7, "ab minor": -7, "abm": -7,
}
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


def _validate_midi(midi: int) -> None:
    if isinstance(midi, bool) or not isinstance(midi, int):
        raise ValueError(f"MIDI note must be an int, got {type(midi).__name__}")
    if midi < MIDI_MIN or midi > MIDI_MAX:
        raise ValueError(
            f"MIDI note {midi} out of supported MIDI range ({MIDI_MIN}..{MIDI_MAX})"
        )


def spell_midi_for_key(midi: int, key_signature: str | None = None) -> tuple[str, int, int]:
    """Spell a MIDI note as ``(letter, acc_offset, octave)`` fitting ``key_signature``."""
    _validate_midi(midi)
    norm_key = re.sub(r"\s+", " ", str(key_signature or "").strip().replace("♯", "#").replace("♭", "b").lower())
    fifths = _KEY_FIFTHS.get(norm_key, 0)
    acc_map: dict[str, int] = {}
    if fifths > 0:
        for letter in _SHARP_ORDER[:fifths]:
            acc_map[letter] = 1
    elif fifths < 0:
        for letter in _FLAT_ORDER[:-fifths]:
            acc_map[letter] = -1
    prefers_flats = fifths < 0

    pc = midi % 12
    for letter, base_pc in _LETTER_TO_PC.items():
        key_acc = acc_map.get(letter, 0)
        if (base_pc + key_acc) % 12 == pc:
            raw_octave = (midi // 12) - 1
            if letter == "C" and key_acc == -1:
                octave = raw_octave + 1
            elif letter == "B" and key_acc == 1:
                octave = raw_octave - 1
            else:
                octave = raw_octave
            return letter, key_acc, octave

    octave = (midi // 12) - 1
    name = _NOTE_NAMES_FLAT[pc] if prefers_flats else _NOTE_NAMES_SHARP[pc]
    if len(name) == 2 and name[1] == "b":
        return name[0], -1, octave
    if len(name) == 2 and name[1] == "#":
        return name[0], 1, octave
    return name[0], 0, octave


def midi_to_note_name(midi: int, key_signature: str | None = None) -> str:
    """Convert a MIDI note number (21..108) to scientific pitch name.

    When ``key_signature`` is provided, spells pitches diatonically for that key
    (e.g. ``Bb3``/``Eb4``/``Ab4`` in flat keys instead of ``A#3``/``D#4``/``G#4``).
    """
    _validate_midi(midi)
    if key_signature:
        letter, acc_offset, octave = spell_midi_for_key(midi, key_signature)
        acc_str = "#" * acc_offset if acc_offset > 0 else ("b" * (-acc_offset) if acc_offset < 0 else "")
        return f"{letter}{acc_str}{octave}"
    octave = (midi // 12) - 1
    pc = midi % 12
    return f"{_NOTE_NAMES_SHARP[pc]}{octave}"


def note_name_to_midi(name: str) -> int:
    """Parse a note name (e.g. 'C4', 'C#4', 'Bb3') into a MIDI number (21..108)."""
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
    _validate_midi(midi)
    return midi


def midi_to_freq(midi: int) -> float:
    """Convert a MIDI note number to equal-temperament frequency in Hz."""
    _validate_midi(midi)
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
    voice: str = "V1"
    measure: int = 1
    articulation: str = "legato"


@dataclass
class ActiveNote:
    """A single currently sounding monophonic brass note."""

    midi: int
    note_name: str
    voice: str = "V1"
    duration_beats: float = 0.25
    remaining_beats: float = 0.25
    velocity: int = 80  # 1..127
    articulation: str = "legato"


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
class BrassStateSnapshot:
    """Complete immutable-by-convention UI/observer snapshot of brass performance state."""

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
    v1_active_count: int = 0
    v1_max_notes: int = MAX_NOTES_PER_VOICE
    v1_clef: str = "Bass"
    v1_style: str = "idle"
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
    beats_since_last_breath: float = 0.0
    air_remaining: float = 1.0
    style: str = DEFAULT_STYLE_ID
    musical_style: str = ""


@dataclass
class ScheduledEvent:
    """Pre-planned musical event passed from the decision producer to the playback consumer."""

    event_index: int = 0
    tick_index: int = 0
    instrument: str = DEFAULT_INSTRUMENT_ID
    key_signature: str = "C major"
    time_signature: str = "4/4"
    bpm: int = 100
    v1_clef: str = "Bass"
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
    v1_active_on_strike: int = 0
    v1_active_after_release: int = 0
    is_ending: bool = False
    v1_style: str = "idle"
    superposition_score: float = 0.0
    composition_beats_count: int = 0
    unresolved_tension_beats: int = 0
    superposition_retries: int = 0
    sound_good_verdict: str = ""
    beats_since_last_breath: float = 0.0
    air_remaining: float = 1.0
    style: str = DEFAULT_STYLE_ID
    musical_style: str = ""
