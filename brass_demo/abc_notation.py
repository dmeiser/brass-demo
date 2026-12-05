"""Standard ABC 2.1 notation encoder for the 16th-note monophonic brass composition engine.

Uses only the Python standard library and targets ``L:1/16`` unit length with
a single monophonic voice (``V:1``).
"""

from __future__ import annotations

import re
from typing import Any

from brass_demo.models import get_instrument_spec, spell_midi_for_key

# Circle-of-fifths sharp/flat order
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")

# Canonical ABC key name -> (sharp/flat signed count, prefers_flats)
# Positive count = sharps, negative count = flats.
_ABC_KEY_SIGNATURES: dict[str, int] = {
    # Major keys (circle of fifths)
    "C": 0,
    "G": 1,
    "D": 2,
    "A": 3,
    "E": 4,
    "B": 5,
    "F#": 6,
    "C#": 7,
    "F": -1,
    "Bb": -2,
    "Eb": -3,
    "Ab": -4,
    "Db": -5,
    "Gb": -6,
    "Cb": -7,
    # Minor keys (relative minors)
    "Am": 0,
    "Em": 1,
    "Bm": 2,
    "F#m": 3,
    "C#m": 4,
    "G#m": 5,
    "D#m": 6,
    "A#m": 7,
    "Dm": -1,
    "Gm": -2,
    "Cm": -3,
    "Fm": -4,
    "Bbm": -5,
    "Ebm": -6,
    "Abm": -7,
}

# Explicit lookup table for all 24 canonical major/minor keys + enharmonic variants
_KEY_NAME_TO_ABC: dict[str, str] = {
    # 12 canonical major keys
    "c major": "C",
    "g major": "G",
    "d major": "D",
    "a major": "A",
    "e major": "E",
    "b major": "B",
    "f# major": "F#",
    "db major": "Db",
    "ab major": "Ab",
    "eb major": "Eb",
    "bb major": "Bb",
    "f major": "F",
    # Enharmonic major keys
    "c# major": "C#",
    "gb major": "Gb",
    "cb major": "Cb",
    # 12 canonical minor keys
    "a minor": "Am",
    "e minor": "Em",
    "b minor": "Bm",
    "f# minor": "F#m",
    "c# minor": "C#m",
    "g# minor": "G#m",
    "eb minor": "Ebm",
    "bb minor": "Bbm",
    "f minor": "Fm",
    "c minor": "Cm",
    "g minor": "Gm",
    "d minor": "Dm",
    # Enharmonic minor keys
    "d# minor": "D#m",
    "a# minor": "A#m",
    "ab minor": "Abm",
}

_LETTER_TO_PC: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_ACCIDENTAL_TO_OFFSET: dict[str, int] = {
    "": 0,
    "=": 0,
    "#": 1,
    "♯": 1,
    "##": 2,
    "x": 2,
    "b": -1,
    "♭": -1,
    "bb": -2,
}

_OFFSET_TO_ABC_ACC: dict[int, str] = {
    -2: "__",
    -1: "_",
    0: "=",
    1: "^",
    2: "^^",
}

_SHARP_PC_SPELLINGS: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)

_FLAT_PC_SPELLINGS: tuple[tuple[str, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)

_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#♯b♭x=]{0,2})(-?\d+)\s*$")
_KEY_RE = re.compile(
    r"^\s*([A-Ga-g])\s*([#♯b♭]?)\s*(major|maj|minor|min|m)?\s*$",
    re.IGNORECASE,
)
_TIME_SIG_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")

_ANCHOR_TICKS = 16  # Opening 4 beats at L:1/16


def key_signature_to_abc(key_signature: str) -> str:
    """Convert a human-readable key signature (e.g. ``'F# minor'``) to ABC ``K:`` value."""
    if not isinstance(key_signature, str) or not key_signature.strip():
        return "C"

    normalized = key_signature.strip().replace("♯", "#").replace("♭", "b")
    lowered = re.sub(r"\s+", " ", normalized.lower())
    if lowered in _KEY_NAME_TO_ABC:
        return _KEY_NAME_TO_ABC[lowered]

    # Check if already in ABC form (e.g. "C", "Am", "F#m", "Bb")
    match = _KEY_RE.match(normalized)
    if match:
        letter, acc, quality = match.groups()
        tonic = f"{letter.upper()}{acc}"
        is_minor = bool(quality and quality.lower().startswith("m") and quality.lower() != "maj" and quality.lower() != "major")
        candidate = f"{tonic}m" if is_minor else tonic
        if candidate in _ABC_KEY_SIGNATURES:
            return candidate

    return "C"


def _key_accidental_map(key_signature: str) -> tuple[dict[str, int], bool]:
    """Return ``(letter -> accidental offset, prefers_flats)`` for a key signature."""
    abc_key = key_signature_to_abc(key_signature)
    fifth_count = _ABC_KEY_SIGNATURES.get(abc_key, 0)
    acc_map: dict[str, int] = {}
    if fifth_count > 0:
        for letter in _SHARP_ORDER[:fifth_count]:
            acc_map[letter] = 1
        return acc_map, False
    if fifth_count < 0:
        for letter in _FLAT_ORDER[:-fifth_count]:
            acc_map[letter] = -1
        return acc_map, True
    return acc_map, False


def _parse_note_name(note_name: str) -> tuple[str, int, int, int]:
    """Parse scientific pitch name into ``(letter, acc_offset, octave, midi)``."""
    if not isinstance(note_name, str):
        raise ValueError(f"Note name must be a str, got {type(note_name).__name__}")
    match = _NOTE_RE.match(note_name)
    if not match:
        raise ValueError(f"Invalid note name: {note_name!r}")

    letter_raw, acc_raw, octave_str = match.groups()
    letter = letter_raw.upper()
    acc_key = acc_raw.lower() if acc_raw in ("x", "X") else acc_raw
    if acc_key not in _ACCIDENTAL_TO_OFFSET:
        raise ValueError(f"Unsupported accidental in note name: {note_name!r}")

    acc_offset = _ACCIDENTAL_TO_OFFSET[acc_key]
    octave = int(octave_str)
    midi = (octave + 1) * 12 + _LETTER_TO_PC[letter] + acc_offset
    return letter, acc_offset, octave, midi


_TRANSPOSITION_MAJOR_KEYS: tuple[str, ...] = (
    "C major",
    "Db major",
    "D major",
    "Eb major",
    "E major",
    "F major",
    "Gb major",
    "G major",
    "Ab major",
    "A major",
    "Bb major",
    "B major",
)
_TRANSPOSITION_MINOR_KEYS: tuple[str, ...] = (
    "C minor",
    "C# minor",
    "D minor",
    "Eb minor",
    "E minor",
    "F minor",
    "F# minor",
    "G minor",
    "G# minor",
    "A minor",
    "Bb minor",
    "B minor",
)
_ABC_KEY_TO_PC: dict[str, tuple[int, bool]] = {
    "C": (0, False), "Db": (1, False), "C#": (1, False), "D": (2, False),
    "Eb": (3, False), "E": (4, False), "F": (5, False), "F#": (6, False),
    "Gb": (6, False), "G": (7, False), "Ab": (8, False), "A": (9, False),
    "Bb": (10, False), "B": (11, False), "Cb": (11, False),
    "Cm": (0, True), "C#m": (1, True), "Dm": (2, True), "D#m": (3, True),
    "Ebm": (3, True), "Em": (4, True), "Fm": (5, True), "F#m": (6, True),
    "Gm": (7, True), "G#m": (8, True), "Abm": (8, True), "Am": (9, True),
    "A#m": (10, True), "Bbm": (10, True), "Bm": (11, True),
}


def transpose_key_signature(key_signature: str, semitones: int) -> str:
    """Transpose a human-readable key signature by ``semitones`` (e.g. +2 for Bb written)."""
    if semitones == 0:
        return key_signature
    abc_key = key_signature_to_abc(key_signature)
    pc, is_minor = _ABC_KEY_TO_PC.get(abc_key, (0, False))
    new_pc = (pc + semitones) % 12
    table = _TRANSPOSITION_MINOR_KEYS if is_minor else _TRANSPOSITION_MAJOR_KEYS
    return table[new_pc]


def _spell_midi_for_key(midi: int, key_signature: str) -> tuple[str, int, int]:
    """Spell a MIDI note number as ``(letter, acc_offset, octave)`` fitting the key."""
    return spell_midi_for_key(midi, key_signature)


def _format_abc_pitch(
    letter: str,
    acc_offset: int,
    octave: int,
    key_acc_map: dict[str, int],
    bar_acc_map: dict[tuple[str, int], int] | None = None,
) -> str:
    """Format an ABC 2.1 pitch token given key and optional per-bar accidentals."""
    if octave <= 4:
        base = letter.upper() + ("," * (4 - octave))
    else:
        base = letter.lower() + ("'" * (octave - 5))

    key_default = key_acc_map.get(letter, 0)
    bar_current = (
        bar_acc_map.get((letter, octave), key_default)
        if bar_acc_map is not None
        else key_default
    )

    if acc_offset != key_default or acc_offset != bar_current:
        prefix = _OFFSET_TO_ABC_ACC[acc_offset]
        if bar_acc_map is not None:
            bar_acc_map[(letter, octave)] = acc_offset
    else:
        prefix = ""

    return f"{prefix}{base}"


def note_name_to_abc(note_name: str, key_signature: str = "C major") -> str:
    """Convert scientific pitch name (e.g. ``'C4'``, ``'F#4'``) to ABC 2.1 pitch.

    Follows standard ABC 2.1 octave notation (``C4 -> 'C'``, ``C5 -> 'c'``,
    ``C3 -> 'C,'``, ``A0 -> 'A,,,,'``, ``C8 -> "c'''"``) and omits accidentals
    that match the active ``key_signature``.
    """
    letter, acc_offset, octave, _ = _parse_note_name(note_name)
    key_acc_map, _ = _key_accidental_map(key_signature)
    return _format_abc_pitch(letter, acc_offset, octave, key_acc_map)


def duration_beats_to_abc_units(duration_beats: float) -> int:
    """Convert beat duration to integer ``L:1/16`` units (clamped ``>= 1``)."""
    units = int(round(float(duration_beats) * 4.0))
    return max(1, units)


_RATIONAL_ABC_DURATIONS: tuple[tuple[float, str], ...] = (
    (0.125, "/2"),         # 32nd note (1/2 of L:1/16)
    (1.0 / 6.0, "2/3"),    # 16th-note triplet (2/3 of L:1/16)
    (1.0 / 3.0, "4/3"),    # 8th-note triplet (4/3 of L:1/16)
    (2.0 / 3.0, "8/3"),    # quarter-note triplet (8/3 of L:1/16)
)


def _format_duration_suffix(units: int, duration_beats: float | None = None) -> str:
    if duration_beats is not None:
        val = float(duration_beats)
        for target_beats, suffix in _RATIONAL_ABC_DURATIONS:
            if abs(val - target_beats) < 1e-4:
                return suffix
    return "" if units == 1 else str(units)


_ARTICULATION_TO_ABC: dict[str, str] = {
    "staccato": ".",
    "tenuto": "!tenuto!",
    "accent": "!accent!",
    "marcato": "!marcato!",
}
_VALID_DYNAMICS = frozenset({"pp", "p", "mp", "mf", "f", "ff"})


def _extract_note_info(
    note: dict[str, Any],
    key_signature: str,
    transpose_semitones: int = 0,
) -> tuple[str, int, int, int, int, str, float | None, str, bool]:
    """Extract ``(letter, acc_offset, octave, midi, units, articulation, duration_beats, dynamic, breath_after)``."""
    raw_name = note.get("note_name")
    raw_midi = note.get("midi")
    if isinstance(raw_midi, int) and not isinstance(raw_midi, bool):
        midi = raw_midi
        written_midi = midi - transpose_semitones
        letter, acc_offset, octave = _spell_midi_for_key(written_midi, key_signature)
    elif isinstance(raw_name, str) and raw_name.strip():
        letter, acc_offset, octave, parsed_midi = _parse_note_name(raw_name)
        midi = parsed_midi
        if transpose_semitones != 0:
            written_midi = midi - transpose_semitones
            letter, acc_offset, octave = _spell_midi_for_key(written_midi, key_signature)
    else:
        raise ValueError(f"Note dict must include 'note_name' or 'midi': {note!r}")

    raw_dur = note.get("duration_beats", 0.25)
    dur_float = float(raw_dur) if raw_dur is not None else None
    units = duration_beats_to_abc_units(float(raw_dur))
    articulation = str(note.get("articulation", "") or "").strip().lower()
    raw_dyn = str(note.get("dynamic", "") or "").strip().lower()
    dynamic = raw_dyn if raw_dyn in _VALID_DYNAMICS else ""
    breath_after = bool(note.get("breath_after", False))
    return letter, acc_offset, octave, midi, units, articulation, dur_float, dynamic, breath_after


def _format_event_tokens(
    resolved_notes: list[tuple[str, int, int, int, int, str, float | None, str, bool]],
    key_acc_map: dict[str, int],
    bar_acc_map: dict[tuple[str, int], int] | None = None,
    rest_units: int = 1,
    tie_flags: list[bool] | None = None,
    slur_start: bool = False,
    slur_end: bool = False,
    emit_dynamic: str = "",
) -> str:
    """Format resolved notes (or a rest if empty) into an ABC event token."""
    if not resolved_notes:
        clamped_rest = max(1, int(rest_units))
        return "z" if clamped_rest == 1 else f"z{clamped_rest}"

    indexed = list(enumerate(resolved_notes))
    indexed.sort(key=lambda item: (item[1][3], item[1][0], item[1][2]))

    if len(indexed) == 1:
        idx, (letter, acc_offset, octave, _, units, artic, dur_beats, _, breath_after) = indexed[0]
        pitch = _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
        tie = "-" if tie_flags and tie_flags[idx] else ""
        slur_pre = "(" if slur_start else ""
        slur_post = ")" if slur_end else ""
        dyn_pre = f"!{emit_dynamic}!" if emit_dynamic else ""
        artic_pre = _ARTICULATION_TO_ABC.get(artic, "")
        breath_post = "!breath!" if breath_after and not tie else ""
        return f"{slur_pre}{dyn_pre}{artic_pre}{pitch}{_format_duration_suffix(units, dur_beats)}{tie}{slur_post}{breath_post}"

    suffixes = {
        _format_duration_suffix(item[1][4], item[1][6]) for item in indexed
    }
    any_tie = bool(tie_flags and any(tie_flags[idx] for idx, _ in indexed))
    all_tie = bool(tie_flags and all(tie_flags[idx] for idx, _ in indexed))

    if len(suffixes) == 1 and (not any_tie or all_tie):
        common_suffix = _format_duration_suffix(indexed[0][1][4], indexed[0][1][6])
        pitches = "".join(
            _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
            for _, (letter, acc_offset, octave, _, _, _, _, _, _) in indexed
        )
        tie = "-" if all_tie else ""
        return f"[{pitches}]{common_suffix}{tie}"

    inner_parts: list[str] = []
    for idx, (letter, acc_offset, octave, _, units, _, dur_beats, _, _) in indexed:
        pitch = _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
        tie = "-" if tie_flags and tie_flags[idx] else ""
        inner_parts.append(f"{pitch}{_format_duration_suffix(units, dur_beats)}{tie}")
    return f"[{''.join(inner_parts)}]"


def format_abc_event(
    notes: list[dict[str, Any]],
    key_signature: str = "C major",
    rest_units: int = 1,
) -> str:
    """Format a single simultaneous note list (or rest if empty) as an ABC 2.1 event."""
    key_acc_map, _ = _key_accidental_map(key_signature)
    if not notes:
        return _format_event_tokens([], key_acc_map, rest_units=rest_units)

    resolved = [_extract_note_info(note, key_signature) for note in notes]
    return _format_event_tokens(resolved, key_acc_map, rest_units=rest_units)


def format_candidate_abc_snippet(
    v1_notes: list[dict[str, Any]] | None = None,
    key_signature: str = "C major",
    v1_clef: str = "Bass",
) -> str:
    """Format a concise monophonic ABC preview of a proposed tick/bar for Super-Positioning."""
    del v1_clef  # Preserved in signature for caller context
    resolved_v1 = list(v1_notes or [])[:1]
    v1_abc = format_abc_event(resolved_v1, key_signature=key_signature)
    return f"V:1: {v1_abc}"


def _parse_time_sig_units(time_signature: str) -> int:
    """Return number of 16th-note units per full measure for ``time_signature``."""
    match = _TIME_SIG_RE.match(str(time_signature or "4/4"))
    if not match:
        return 16
    num = int(match.group(1))
    den = int(match.group(2))
    if num <= 0 or den <= 0:
        return 16
    return max(1, int(round(num * (16.0 / den))))


def _normalize_clef(clef: Any, default: str) -> str:
    cleaned = str(clef or default).strip().lower()
    if cleaned in ("treble", "bass", "alto", "tenor"):
        return cleaned
    return default


def _split_into_measure_chunks(
    ticks: list[dict[str, Any]],
    units_per_measure: int,
) -> list[list[dict[str, Any]]]:
    """Group ticks into contiguous measure chunks without exceeding ``units_per_measure``."""
    if not ticks:
        return []

    chunks: list[list[dict[str, Any]]] = []
    current_chunk: list[dict[str, Any]] = []
    current_measure: int | None = None

    for idx, tick in enumerate(ticks):
        raw_measure = tick.get("measure")
        measure_num = (
            int(raw_measure)
            if isinstance(raw_measure, int) and not isinstance(raw_measure, bool)
            else (idx // units_per_measure) + 1
        )
        if current_chunk and (
            measure_num != current_measure or len(current_chunk) >= units_per_measure
        ):
            chunks.append(current_chunk)
            current_chunk = []
        current_measure = measure_num
        current_chunk.append(tick)

    if current_chunk:
        chunks.append(current_chunk)
    return chunks


# (letter, acc_offset, octave, midi, units, articulation, tie_out, emit_dynamic, slur_start, slur_end, breath_after)
_BarNote = tuple[str, int, int, int, int, str, bool, str, bool, bool, bool]


def _render_single_bar_voice(
    slot_notes: list[list[_BarNote]],
    bar_len: int,
    key_acc_map: dict[str, int],
) -> str:
    """Render one bar of a monophonic voice into ABC tokens whose durations sum to ``bar_len``."""
    next_strike = [bar_len] * bar_len
    last_seen = bar_len
    for t in range(bar_len - 1, -1, -1):
        next_strike[t] = last_seen
        if slot_notes[t]:
            last_seen = t

    items: list[tuple[int, int, _BarNote]] = []
    for t in range(bar_len):
        notes_here = slot_notes[t]
        if not notes_here:
            continue
        letter, acc, octv, midi, units, artic, tie_out, emit_dyn, slur_s, slur_e, breath_after = notes_here[0]
        max_advance = next_strike[t] - t
        advance_d = min(units, max_advance)
        if advance_d < units:
            tie_out = False
        items.append(
            (t, advance_d, (letter, acc, octv, midi, advance_d, artic, tie_out, emit_dyn, slur_s, slur_e, breath_after))
        )

    if not items:
        return _format_event_tokens([], key_acc_map, rest_units=bar_len)

    bar_acc_map: dict[tuple[str, int], int] = {}
    tokens: list[str] = []
    cursor = 0
    for start_t, advance_d, note_item in items:
        if start_t > cursor:
            tokens.append(
                _format_event_tokens([], key_acc_map, rest_units=start_t - cursor)
            )
        letter, acc, octv, midi, units, artic, tie_out, emit_dyn, slur_s, slur_e, breath_after = note_item
        resolved = [(letter, acc, octv, midi, units, artic, None, emit_dyn, breath_after)]
        tokens.append(
            _format_event_tokens(
                resolved,
                key_acc_map,
                bar_acc_map=bar_acc_map,
                tie_flags=[tie_out],
                slur_start=slur_s,
                slur_end=slur_e,
                emit_dynamic=emit_dyn,
            )
        )
        cursor = start_t + advance_d
    if cursor < bar_len:
        tokens.append(
            _format_event_tokens([], key_acc_map, rest_units=bar_len - cursor)
        )
    return " ".join(tokens)


def _render_voice_bars(
    chunks: list[list[dict[str, Any]]],
    voice_key: str,
    fallback_key: str,
    key_signature: str,
    key_acc_map: dict[str, int],
    transpose_semitones: int = 0,
) -> list[str]:
    """Render all measure chunks for one voice with global monophonic clamping."""
    if not chunks:
        return []

    # Flatten chunks to global tick coordinates so monophonic durations are clamped
    # across barlines before splitting into bars (prevents ghost carried notes & dropped beat-1 notes).
    flat_refs: list[tuple[int, int, dict[str, Any]]] = []
    for chunk_idx, chunk in enumerate(chunks):
        for t, tick in enumerate(chunk):
            flat_refs.append((chunk_idx, t, tick))

    total_ticks = len(flat_refs)
    extracted: list[tuple[int, str, int, int, int, int, str, str, bool]] = []
    for g_idx, (_, _, tick) in enumerate(flat_refs):
        raw_notes = (
            tick[voice_key]
            if voice_key in tick and tick[voice_key] is not None
            else tick.get(fallback_key)
        ) or []
        if not raw_notes:
            continue
        letter, acc, octv, midi, units, artic, _, dyn, breath_after = _extract_note_info(
            raw_notes[0], key_signature, transpose_semitones=transpose_semitones
        )
        extracted.append((g_idx, letter, acc, octv, midi, units, artic, dyn, breath_after))

    # Clamp each note's duration to <= next global onset - g_idx
    clamped_events: list[list[Any]] = []
    for idx, item in enumerate(extracted):
        g_idx, letter, acc, octv, midi, units, artic, dyn, breath_after = item
        next_g = extracted[idx + 1][0] if idx + 1 < len(extracted) else total_ticks
        clamped_units = max(1, min(units, next_g - g_idx))
        clamped_events.append([g_idx, letter, acc, octv, midi, clamped_units, artic, dyn, breath_after, False, False, ""])

    # Compute slur spans (2+ consecutive legato notes without rest or breath) & dynamic changes
    last_dyn = ""
    run_start: int | None = None
    for idx, ev in enumerate(clamped_events):
        dyn = ev[7]
        if dyn and dyn != last_dyn:
            ev[11] = dyn
            last_dyn = dyn

        is_legato = ev[6] == "legato"
        if is_legato:
            if run_start is None:
                run_start = idx
            continues = (
                idx + 1 < len(clamped_events)
                and clamped_events[idx + 1][6] == "legato"
                and not ev[8]  # no breath_after breaking the slur
                and (ev[0] + ev[5] == clamped_events[idx + 1][0])
            )
            if not continues:
                if idx > run_start:
                    clamped_events[run_start][9] = True   # slur_start
                    clamped_events[idx][10] = True        # slur_end
                run_start = None
        else:
            run_start = None

    # Map global tick index -> (chunk_idx, t)
    chunk_slots: list[list[list[_BarNote]]] = [
        [[] for _ in range(len(chunk))] for chunk in chunks
    ]
    chunk_offsets: list[int] = []
    running = 0
    for chunk in chunks:
        chunk_offsets.append(running)
        running += len(chunk)

    def _global_to_chunk_t(g_idx: int) -> tuple[int, int]:
        for c_idx in range(len(chunks) - 1, -1, -1):
            if g_idx >= chunk_offsets[c_idx]:
                return c_idx, g_idx - chunk_offsets[c_idx]
        return 0, 0

    for ev in clamped_events:
        g_idx, letter, acc, octv, midi, rem_units, artic, _, breath_after, slur_s, slur_e, emit_dyn = ev
        c_idx, t = _global_to_chunk_t(g_idx)
        first_piece = True
        while rem_units > 0 and c_idx < len(chunks):
            bar_len = len(chunks[c_idx])
            avail = bar_len - t
            in_bar = min(rem_units, avail)
            rem_units -= in_bar
            has_next_bar = c_idx + 1 < len(chunks)
            tie_out = rem_units > 0 and has_next_bar
            piece_slur_s = slur_s if first_piece else False
            piece_slur_e = slur_e if not tie_out else False
            piece_dyn = emit_dyn if first_piece else ""
            piece_breath = breath_after if not tie_out else False
            chunk_slots[c_idx][t].append(
                (letter, acc, octv, midi, in_bar, artic, tie_out, piece_dyn, piece_slur_s, piece_slur_e, piece_breath)
            )
            first_piece = False
            c_idx += 1
            t = 0

    return [
        _render_single_bar_voice(chunk_slots[c_idx], len(chunks[c_idx]), key_acc_map)
        for c_idx in range(len(chunks))
    ]


def _render_section_lines(
    ticks: list[dict[str, Any]],
    key_signature: str,
    key_acc_map: dict[str, int],
    units_per_measure: int,
    bars_per_system: int = 4,
    transpose_semitones: int = 0,
) -> list[str]:
    """Render a contiguous tick slice into ``[V:1]`` monophonic lines."""
    if not ticks:
        return []
    chunks = _split_into_measure_chunks(ticks, units_per_measure)
    v1_bars = _render_voice_bars(
        chunks,
        "v1_notes",
        "v1_notes",
        key_signature,
        key_acc_map,
        transpose_semitones=transpose_semitones,
    )

    lines: list[str] = []
    for start in range(0, len(chunks), bars_per_system):
        end = start + bars_per_system
        v1_sys = " | ".join(v1_bars[start:end]) + " |"
        lines.append(f"[V:1] {v1_sys}")
    return lines


def _build_header_lines(header: dict[str, Any]) -> list[str]:
    key_sig = str(header.get("key_signature") or "C major")
    time_sig = str(header.get("time_signature") or "4/4").strip() or "4/4"
    bpm_val = header.get("bpm", 0)
    try:
        bpm = int(round(float(bpm_val)))
    except (TypeError, ValueError):
        bpm = 0

    spec = get_instrument_spec(str(header["instrument"])) if header.get("instrument") else None
    default_clef = spec.default_clef.lower() if spec is not None else "bass"
    v1_clef = _normalize_clef(header.get("v1_clef"), default_clef)
    transpose_semitones = spec.transpose_semitones if spec is not None else 0
    written_key_sig = (
        transpose_key_signature(key_sig, -transpose_semitones)
        if transpose_semitones != 0
        else key_sig
    )
    musical_style = str(header.get("musical_style") or "").strip()

    lines = ["X:1"]
    if spec is not None:
        lines.append(f"% Instrument: {spec.display_name} ({spec.note_min}-{spec.note_max})")
    if musical_style:
        lines.append(f"% Style: {musical_style}")
    lines.append(f"M:{time_sig}")
    lines.append("L:1/16")
    if bpm > 0:
        lines.append(f"Q:1/4={bpm}")
    lines.append(f"K:{key_signature_to_abc(written_key_sig)}")
    transpose_part = f" transpose={transpose_semitones}" if transpose_semitones != 0 else ""
    lines.append(f'V:1 clef={v1_clef}{transpose_part} name="V1"')
    return lines


def render_abc_score(
    header: dict[str, Any],
    ticks: list[dict[str, Any]],
    max_beats: int = 64,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Render a 16th-note timeline into a bounded, valid ABC 2.1 monophonic score.

    Enforces both ``max_beats`` (``max_beats * 4`` ticks) and ``max_chars``.
    When truncated, preserves the opening 4 beats (16 ticks) as a motif anchor,
    inserts an ABC ``% ...`` omission comment, and keeps the most recent ticks.
    """
    header = header or {}
    ticks = list(ticks or [])
    total_ticks = len(ticks)
    total_beats = (total_ticks + 3) // 4

    spec = get_instrument_spec(str(header["instrument"])) if header.get("instrument") else None
    transpose_semitones = spec.transpose_semitones if spec is not None else 0
    concert_key_sig = str(header.get("key_signature") or "C major")
    written_key_sig = (
        transpose_key_signature(concert_key_sig, -transpose_semitones)
        if transpose_semitones != 0
        else concert_key_sig
    )
    key_acc_map, _ = _key_accidental_map(written_key_sig)
    time_sig = str(header.get("time_signature") or "4/4").strip() or "4/4"
    units_per_measure = _parse_time_sig_units(time_sig)
    header_lines = _build_header_lines(header)

    if total_ticks == 0:
        abc = "\n".join(header_lines + ["[V:1] z |"])
        truncated = len(abc) > max_chars
        if truncated:
            abc = abc[: max(0, max_chars)]
        return {
            "abc": abc,
            "total_ticks": 0,
            "included_ticks": 0,
            "total_beats": 0,
            "truncated": truncated,
        }

    max_ticks = max(1, int(max_beats) * 4)

    def _assemble(anchor_n: int, tail_n: int) -> str:
        body_lines: list[str] = []
        omitted = total_ticks - anchor_n - tail_n
        if anchor_n > 0:
            body_lines.extend(
                _render_section_lines(
                    ticks[:anchor_n],
                    written_key_sig,
                    key_acc_map,
                    units_per_measure,
                    transpose_semitones=transpose_semitones,
                )
            )
        if omitted > 0:
            omitted_beats = omitted / 4.0
            beats_label = (
                f"{int(omitted_beats)}"
                if omitted % 4 == 0
                else f"{omitted_beats:.2f}".rstrip("0").rstrip(".")
            )
            body_lines.append(
                f"% ... omitted {omitted} ticks ({beats_label} beats) ..."
            )
        if tail_n > 0:
            body_lines.extend(
                _render_section_lines(
                    ticks[total_ticks - tail_n :],
                    written_key_sig,
                    key_acc_map,
                    units_per_measure,
                    transpose_semitones=transpose_semitones,
                )
            )
        return "\n".join(header_lines + body_lines)

    # Fast path: fits within max_ticks and max_chars without truncation
    if total_ticks <= max_ticks:
        full_abc = "\n".join(
            header_lines
            + _render_section_lines(
                ticks,
                written_key_sig,
                key_acc_map,
                units_per_measure,
                transpose_semitones=transpose_semitones,
            )
        )
        if len(full_abc) <= max_chars:
            return {
                "abc": full_abc,
                "total_ticks": total_ticks,
                "included_ticks": total_ticks,
                "total_beats": total_beats,
                "truncated": False,
            }

    # Truncated path: determine anchor size (opening 4 beats = 16 ticks when possible)
    tick_budget = min(total_ticks - 1, max_ticks)
    if tick_budget > _ANCHOR_TICKS:
        anchor_n = _ANCHOR_TICKS
    elif tick_budget >= 2:
        anchor_n = min(_ANCHOR_TICKS, tick_budget // 2)
    else:
        anchor_n = 0

    max_tail = min(total_ticks - anchor_n - 1, tick_budget - anchor_n)
    max_tail = max(0, max_tail)

    # If header + anchor + comment already exceeds max_chars, shrink anchor gracefully
    if anchor_n > 0 and len(_assemble(anchor_n, 0)) > max_chars:
        lo_a, hi_a, best_a = 0, anchor_n, 0
        while lo_a <= hi_a:
            mid_a = (lo_a + hi_a) // 2
            if len(_assemble(mid_a, 0)) <= max_chars:
                best_a = mid_a
                lo_a = mid_a + 1
            else:
                hi_a = mid_a - 1
        anchor_n = best_a
        max_tail = min(total_ticks - anchor_n - 1, tick_budget - anchor_n)
        max_tail = max(0, max_tail)

    # Binary search for the largest tail slice (most recent ticks) fitting max_chars
    lo, hi, best_tail = 0, max_tail, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _assemble(anchor_n, mid)
        if len(candidate) <= max_chars:
            best_tail = mid
            lo = mid + 1
        else:
            hi = mid - 1

    abc = _assemble(anchor_n, best_tail)
    included_ticks = anchor_n + best_tail
    if len(abc) > max_chars:
        abc = abc[: max(0, max_chars)]
        included_ticks = 0

    return {
        "abc": abc,
        "total_ticks": total_ticks,
        "included_ticks": included_ticks,
        "total_beats": total_beats,
        "truncated": True,
    }


__all__ = [
    "key_signature_to_abc",
    "note_name_to_abc",
    "duration_beats_to_abc_units",
    "format_abc_event",
    "format_candidate_abc_snippet",
    "render_abc_score",
]
