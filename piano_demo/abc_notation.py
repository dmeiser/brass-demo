"""Standard ABC 2.1 notation encoder for the 16th-note piano composition engine.

Uses only the Python standard library and targets ``L:1/16`` unit length with
two grand-staff voices (``V:1`` and ``V:2``).
"""

from __future__ import annotations

import re
from typing import Any

from piano_demo.models import get_instrument_spec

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


def _spell_midi_for_key(midi: int, key_signature: str) -> tuple[str, int, int]:
    """Spell a MIDI note number as ``(letter, acc_offset, octave)`` fitting the key."""
    acc_map, prefers_flats = _key_accidental_map(key_signature)
    pc = midi % 12
    # Prefer diatonic spelling in the active key signature when available.
    for letter, base_pc in _LETTER_TO_PC.items():
        key_acc = acc_map.get(letter, 0)
        if (base_pc + key_acc) % 12 == pc:
            # Handle octave wrap for Cb (pc=11 -> octave+1) and B# / E# (B# -> pc=0 -> octave-1)
            raw_octave = (midi // 12) - 1
            if letter == "C" and key_acc == -1:
                octave = raw_octave + 1
            elif letter == "B" and key_acc == 1:
                octave = raw_octave - 1
            else:
                octave = raw_octave
            return letter, key_acc, octave

    spellings = _FLAT_PC_SPELLINGS if prefers_flats else _SHARP_PC_SPELLINGS
    letter, acc_offset = spellings[pc]
    octave = (midi // 12) - 1
    return letter, acc_offset, octave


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


def _extract_note_info(
    note: dict[str, Any],
    key_signature: str,
) -> tuple[str, int, int, int, int, str, float | None]:
    """Extract ``(letter, acc_offset, octave, midi, units, articulation, duration_beats)`` from a note dict."""
    raw_name = note.get("note_name")
    raw_midi = note.get("midi")
    if isinstance(raw_name, str) and raw_name.strip():
        letter, acc_offset, octave, parsed_midi = _parse_note_name(raw_name)
        midi = int(raw_midi) if isinstance(raw_midi, int) and not isinstance(raw_midi, bool) else parsed_midi
    elif isinstance(raw_midi, int) and not isinstance(raw_midi, bool):
        midi = raw_midi
        letter, acc_offset, octave = _spell_midi_for_key(midi, key_signature)
    else:
        raise ValueError(f"Note dict must include 'note_name' or 'midi': {note!r}")

    raw_dur = note.get("duration_beats", 0.25)
    dur_float = float(raw_dur) if raw_dur is not None else None
    units = duration_beats_to_abc_units(float(raw_dur))
    articulation = str(note.get("articulation", "") or "")
    return letter, acc_offset, octave, midi, units, articulation, dur_float


def _format_event_tokens(
    resolved_notes: list[tuple[str, int, int, int, int, str, float | None]],
    key_acc_map: dict[str, int],
    bar_acc_map: dict[tuple[str, int], int] | None = None,
    rest_units: int = 1,
    tie_flags: list[bool] | None = None,
) -> str:
    """Format resolved notes (or a rest if empty) into an ABC event token."""
    if not resolved_notes:
        clamped_rest = max(1, int(rest_units))
        return "z" if clamped_rest == 1 else f"z{clamped_rest}"

    indexed = list(enumerate(resolved_notes))
    indexed.sort(key=lambda item: (item[1][3], item[1][0], item[1][2]))

    if len(indexed) == 1:
        idx, (letter, acc_offset, octave, _, units, _, dur_beats) = indexed[0]
        pitch = _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
        tie = "-" if tie_flags and tie_flags[idx] else ""
        return f"{pitch}{_format_duration_suffix(units, dur_beats)}{tie}"

    is_rolled = any("rolled" in item[1][5].lower() for item in indexed)
    roll_prefix = "~" if is_rolled else ""

    suffixes = {
        _format_duration_suffix(item[1][4], item[1][6]) for item in indexed
    }
    any_tie = bool(tie_flags and any(tie_flags[idx] for idx, _ in indexed))
    all_tie = bool(tie_flags and all(tie_flags[idx] for idx, _ in indexed))

    if len(suffixes) == 1 and (not any_tie or all_tie):
        common_suffix = _format_duration_suffix(indexed[0][1][4], indexed[0][1][6])
        pitches = "".join(
            _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
            for _, (letter, acc_offset, octave, _, _, _, _) in indexed
        )
        tie = "-" if all_tie else ""
        return f"{roll_prefix}[{pitches}]{common_suffix}{tie}"

    inner_parts: list[str] = []
    for idx, (letter, acc_offset, octave, _, units, _, dur_beats) in indexed:
        pitch = _format_abc_pitch(letter, acc_offset, octave, key_acc_map, bar_acc_map)
        tie = "-" if tie_flags and tie_flags[idx] else ""
        inner_parts.append(f"{pitch}{_format_duration_suffix(units, dur_beats)}{tie}")
    return f"{roll_prefix}[{''.join(inner_parts)}]"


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
    v2_notes: list[dict[str, Any]] | None = None,
    key_signature: str = "C major",
    v1_clef: str = "Treble",
    v2_clef: str = "Bass",
    pedals: dict[str, bool] | None = None,
    *,
    rh_notes: list[dict[str, Any]] | None = None,
    lh_notes: list[dict[str, Any]] | None = None,
    rh_clef: str | None = None,
    lh_clef: str | None = None,
) -> str:
    """Format a concise two-voice ABC preview of a proposed tick/bar for Super-Positioning."""
    del v1_clef, v2_clef, rh_clef, lh_clef  # Preserved in signature for caller symmetry
    resolved_v1 = v1_notes if v1_notes is not None else (rh_notes or [])
    resolved_v2 = v2_notes if v2_notes is not None else (lh_notes or [])
    v1_abc = format_abc_event(resolved_v1, key_signature=key_signature)
    v2_abc = format_abc_event(resolved_v2, key_signature=key_signature)
    snippet = f"V:1: {v1_abc} | V:2: {v2_abc}"

    if pedals is not None:
        sustain = (
            bool(pedals.get("sustain", False))
            if isinstance(pedals, dict)
            else bool(getattr(pedals, "sustain", False))
        )
        soft = (
            bool(pedals.get("soft", False))
            if isinstance(pedals, dict)
            else bool(getattr(pedals, "soft", False))
        )
        if sustain and soft:
            snippet += " | Ped. (una corda)"
        elif sustain:
            snippet += " | Ped."
        elif soft:
            snippet += " | una corda"

    return snippet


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


# A scheduled item in a single bar: (letter, acc_offset, octave, midi, units, articulation, tie_out)
_BarNote = tuple[str, int, int, int, int, str, bool]


def _render_single_bar_voice(
    slot_notes: list[list[_BarNote]],
    bar_len: int,
    key_acc_map: dict[str, int],
) -> str:
    """Render one bar of one voice into ABC tokens whose durations sum to ``bar_len``.

    Uses ABC 2.1 ``&`` voice overlays only when independent lines overlap
    mid-hold, keeping simple sequential bars free of overlays.
    """
    # Each lane is (free_at, list of (start_tick, advance_dur, list[_BarNote]))
    lanes: list[tuple[int, list[tuple[int, int, list[_BarNote]]]]] = []

    def _add_to_lane(start_t: int, advance_d: int, notes_group: list[_BarNote]) -> None:
        for lane_idx, (free_at, items) in enumerate(lanes):
            if free_at <= start_t:
                items.append((start_t, advance_d, notes_group))
                lanes[lane_idx] = (start_t + advance_d, items)
                return
        lanes.append((start_t + advance_d, [(start_t, advance_d, notes_group)]))

    # Precompute next non-empty slot index after each tick
    next_strike = [bar_len] * bar_len
    last_seen = bar_len
    for t in range(bar_len - 1, -1, -1):
        next_strike[t] = last_seen
        if slot_notes[t]:
            last_seen = t

    for t in range(bar_len):
        notes_here = slot_notes[t]
        if not notes_here:
            continue

        # Sort ascending by MIDI for deterministic chord ordering
        ordered = sorted(notes_here, key=lambda n: (n[3], n[0], n[2]))
        max_d = max(n[4] for n in ordered)
        first_d = ordered[0][4]
        no_mid_hold = next_strike[t] >= t + max_d

        # If no mid-hold strikes occur and either all durations match or the lowest
        # (first) note in the chord carries the longest duration, emit one clean chord.
        if no_mid_hold and first_d == max_d:
            _add_to_lane(t, max_d, ordered)
            continue

        # Otherwise split by duration so every lane preserves exact ABC timing.
        by_duration: dict[int, list[_BarNote]] = {}
        for note in ordered:
            by_duration.setdefault(note[4], []).append(note)

        for dur in sorted(by_duration):
            _add_to_lane(t, dur, by_duration[dur])

    if not lanes:
        return _format_event_tokens([], key_acc_map, rest_units=bar_len)

    lane_strings: list[str] = []
    for _, items in lanes:
        bar_acc_map: dict[tuple[str, int], int] = {}
        tokens: list[str] = []
        cursor = 0
        for start_t, advance_d, notes_group in items:
            if start_t > cursor:
                tokens.append(
                    _format_event_tokens([], key_acc_map, rest_units=start_t - cursor)
                )
            resolved = [
                (letter, acc, octv, midi, units, artic, None)
                for letter, acc, octv, midi, units, artic, _ in notes_group
            ]
            tie_flags = [tie_out for _, _, _, _, _, _, tie_out in notes_group]
            tokens.append(
                _format_event_tokens(
                    resolved,
                    key_acc_map,
                    bar_acc_map=bar_acc_map,
                    tie_flags=tie_flags,
                )
            )
            cursor = start_t + advance_d
        if cursor < bar_len:
            tokens.append(
                _format_event_tokens([], key_acc_map, rest_units=bar_len - cursor)
            )
        lane_strings.append(" ".join(tokens))

    return " & ".join(lane_strings)


def _render_voice_bars(
    chunks: list[list[dict[str, Any]]],
    voice_key: str,
    fallback_key: str,
    key_signature: str,
    key_acc_map: dict[str, int],
) -> list[str]:
    """Render all measure chunks for one voice, carrying cross-bar ties cleanly."""
    bars: list[str] = []
    # Pending ties carried from the previous contiguous measure: (letter, acc, octave, midi, remaining_units, artic)
    carried: list[tuple[str, int, int, int, int, str]] = []

    for chunk_idx, chunk in enumerate(chunks):
        bar_len = len(chunk)
        has_next_bar = chunk_idx + 1 < len(chunks)
        slot_notes: list[list[_BarNote]] = [[] for _ in range(bar_len)]
        next_carried: list[tuple[str, int, int, int, int, str]] = []

        # Place carried ties at tick 0 of this bar
        for letter, acc, octv, midi, rem_units, artic in carried:
            in_bar = min(rem_units, bar_len)
            overflow = rem_units - in_bar
            tie_out = overflow > 0 and has_next_bar
            slot_notes[0].append((letter, acc, octv, midi, in_bar, artic, tie_out))
            if tie_out:
                next_carried.append((letter, acc, octv, midi, overflow, artic))

        # Place newly struck notes in this bar
        for t, tick in enumerate(chunk):
            raw_notes = (
                tick[voice_key]
                if voice_key in tick and tick[voice_key] is not None
                else tick.get(fallback_key)
            ) or []
            remaining_in_bar = bar_len - t
            for note in raw_notes:
                letter, acc, octv, midi, units, artic, _ = _extract_note_info(
                    note, key_signature
                )
                in_bar = min(units, remaining_in_bar)
                overflow = units - in_bar
                tie_out = overflow > 0 and has_next_bar
                slot_notes[t].append((letter, acc, octv, midi, in_bar, artic, tie_out))
                if tie_out:
                    next_carried.append((letter, acc, octv, midi, overflow, artic))

        bars.append(_render_single_bar_voice(slot_notes, bar_len, key_acc_map))
        carried = next_carried

    return bars


def _render_section_lines(
    ticks: list[dict[str, Any]],
    key_signature: str,
    key_acc_map: dict[str, int],
    units_per_measure: int,
    bars_per_system: int = 4,
) -> list[str]:
    """Render a contiguous tick slice into interleaved ``[V:1]`` / ``[V:2]`` lines."""
    if not ticks:
        return []
    chunks = _split_into_measure_chunks(ticks, units_per_measure)
    v1_bars = _render_voice_bars(chunks, "v1_notes", "rh_notes", key_signature, key_acc_map)
    v2_bars = _render_voice_bars(chunks, "v2_notes", "lh_notes", key_signature, key_acc_map)

    lines: list[str] = []
    for start in range(0, len(chunks), bars_per_system):
        end = start + bars_per_system
        v1_sys = " | ".join(v1_bars[start:end]) + " |"
        v2_sys = " | ".join(v2_bars[start:end]) + " |"
        lines.append(f"[V:1] {v1_sys}")
        lines.append(f"[V:2] {v2_sys}")
    return lines


def _build_header_lines(header: dict[str, Any]) -> list[str]:
    key_sig = str(header.get("key_signature") or "C major")
    time_sig = str(header.get("time_signature") or "4/4").strip() or "4/4"
    bpm_val = header.get("bpm", 0)
    try:
        bpm = int(round(float(bpm_val)))
    except (TypeError, ValueError):
        bpm = 0
    raw_v1_clef = header.get("v1_clef") if header.get("v1_clef") is not None else header.get("rh_clef")
    raw_v2_clef = header.get("v2_clef") if header.get("v2_clef") is not None else header.get("lh_clef")
    v1_clef = _normalize_clef(raw_v1_clef, "treble")
    v2_clef = _normalize_clef(raw_v2_clef, "bass")
    musical_style = str(header.get("musical_style") or "").strip()

    lines = ["X:1"]
    if header.get("instrument"):
        spec = get_instrument_spec(str(header["instrument"]))
        lines.append(f"% Instrument: {spec.display_name} ({spec.note_min}-{spec.note_max})")
    if musical_style:
        lines.append(f"% Style: {musical_style}")
    lines.append(f"M:{time_sig}")
    lines.append("L:1/16")
    if bpm > 0:
        lines.append(f"Q:1/4={bpm}")
    lines.append(f"K:{key_signature_to_abc(key_sig)}")
    lines.append(f'V:1 clef={v1_clef} name="V1"')
    lines.append(f'V:2 clef={v2_clef} name="V2"')
    return lines


def render_abc_score(
    header: dict[str, Any],
    ticks: list[dict[str, Any]],
    max_beats: int = 64,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Render a 16th-note timeline into a bounded, valid ABC 2.1 two-voice score.

    Enforces both ``max_beats`` (``max_beats * 4`` ticks) and ``max_chars``.
    When truncated, preserves the opening 4 beats (16 ticks) as a motif anchor,
    inserts an ABC ``% ...`` omission comment, and keeps the most recent ticks.
    """
    header = header or {}
    ticks = list(ticks or [])
    total_ticks = len(ticks)
    total_beats = (total_ticks + 3) // 4

    key_sig = str(header.get("key_signature") or "C major")
    key_acc_map, _ = _key_accidental_map(key_sig)
    time_sig = str(header.get("time_signature") or "4/4").strip() or "4/4"
    units_per_measure = _parse_time_sig_units(time_sig)
    header_lines = _build_header_lines(header)

    if total_ticks == 0:
        abc = "\n".join(header_lines + ["[V:1] z |", "[V:2] z |"])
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
                    ticks[:anchor_n], key_sig, key_acc_map, units_per_measure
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
                    key_sig,
                    key_acc_map,
                    units_per_measure,
                )
            )
        return "\n".join(header_lines + body_lines)

    # Fast path: fits within max_ticks and max_chars without truncation
    if total_ticks <= max_ticks:
        full_abc = "\n".join(
            header_lines
            + _render_section_lines(ticks, key_sig, key_acc_map, units_per_measure)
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
