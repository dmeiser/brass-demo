"""Pure Cairo brass instrument graphic, valve-fingering & register renderer, and GTK4 DrawingArea."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from piano_demo.models import (
    ActiveNote,
    MAX_NOTES_PER_VOICE,
    PedalState,
    PianoStateSnapshot,
    midi_to_note_name,
)

try:
    from piano_demo.models import (
        BRASS_INSTRUMENT_LIST as _MODELS_BRASS_LIST,
        DEFAULT_INSTRUMENT_ID as _MODELS_DEFAULT_INSTRUMENT_ID,
        get_instrument_spec as _models_get_instrument_spec,
        normalize_instrument_id as _models_normalize_instrument_id,
    )
except ImportError:
    _MODELS_BRASS_LIST = None
    _MODELS_DEFAULT_INSTRUMENT_ID = "tuba"
    _MODELS_GET_SPEC = None
    _MODELS_NORM_ID = None
else:
    _MODELS_GET_SPEC = _models_get_instrument_spec
    _MODELS_NORM_ID = _models_normalize_instrument_id


@dataclass(frozen=True)
class BrassInstrumentInfo:
    """UI-facing brass instrument metadata (mirrors backend InstrumentSpec)."""

    id: str
    display_name: str
    midi_min: int
    midi_max: int
    note_min: str
    note_max: str
    abc_min: str
    abc_max: str
    default_clef: str
    transposition: str = "C"


DEFAULT_BRASS_INSTRUMENT_ID = _MODELS_DEFAULT_INSTRUMENT_ID

_FALLBACK_BRASS_LIST: Tuple[BrassInstrumentInfo, ...] = (
    BrassInstrumentInfo(
        id="tuba",
        display_name="Tuba",
        midi_min=28,
        midi_max=65,
        note_min="E1",
        note_max="F4",
        abc_min="E,,,",
        abc_max="F",
        default_clef="Bass",
        transposition="C",
    ),
    BrassInstrumentInfo(
        id="baritone_euphonium",
        display_name="Baritone or Euphonium",
        midi_min=40,
        midi_max=70,
        note_min="E2",
        note_max="Bb4",
        abc_min="E,,",
        abc_max="_B",
        default_clef="Bass",
        transposition="C",
    ),
    BrassInstrumentInfo(
        id="trumpet",
        display_name="Trumpet",
        midi_min=52,
        midi_max=84,
        note_min="E3",
        note_max="C6",
        abc_min="E,",
        abc_max="c'",
        default_clef="Treble",
        transposition="Bb",
    ),
)

_FALLBACK_BRASS_BY_ID: Dict[str, BrassInstrumentInfo] = {
    spec.id: spec for spec in _FALLBACK_BRASS_LIST
}


def list_brass_instruments() -> Tuple[Any, ...]:
    """Return all supported brass instrument specs in selector order."""
    if _MODELS_BRASS_LIST is not None:
        return tuple(_MODELS_BRASS_LIST)
    return _FALLBACK_BRASS_LIST


def normalize_brass_instrument_id(value: Optional[str]) -> str:
    """Normalize a brass instrument id or display name to a canonical id."""
    if _MODELS_NORM_ID is not None:
        return str(_MODELS_NORM_ID(value))
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in _FALLBACK_BRASS_BY_ID:
        return raw
    if "tuba" in raw:
        return "tuba"
    if "baritone" in raw or "euphonium" in raw:
        return "baritone_euphonium"
    if "trumpet" in raw:
        return "trumpet"
    return DEFAULT_BRASS_INSTRUMENT_ID


def get_brass_instrument_spec(instrument_id: Optional[str] = None) -> Any:
    """Return the InstrumentSpec for `instrument_id` (defaulting to Tuba)."""
    if _MODELS_GET_SPEC is not None:
        return _MODELS_GET_SPEC(instrument_id)
    return _FALLBACK_BRASS_BY_ID[normalize_brass_instrument_id(instrument_id)]


def format_instrument_range_text(instrument_id: Optional[str] = None) -> str:
    """Format a concise brass instrument + pitch range label."""
    spec = get_brass_instrument_spec(instrument_id)
    return f"{spec.display_name} ({spec.note_min}–{spec.note_max})"


# Studio color palette (RGB tuples in 0..1)
BG_COLOR = (0.067, 0.082, 0.114)
CHASSIS_COLOR = (0.043, 0.051, 0.075)
CHASSIS_BORDER = (0.153, 0.188, 0.263)
FELT_DARK = (0.35, 0.05, 0.07)
FELT_MAIN = (0.62, 0.11, 0.14)
FELT_HIGHLIGHT = (0.85, 0.22, 0.24)

# V1 (Lead voice): warm amber
V1_LIGHT = (0.984, 0.573, 0.235)   # #fb923c
V1_DARK = (0.918, 0.345, 0.047)    # #ea580c
V1_BORDER = (0.996, 0.843, 0.667)  # #fed7aa
V1_BG = (0.20, 0.11, 0.06)

# V2 (Harmony/Bass voice): cool blue
V2_LIGHT = (0.376, 0.647, 0.980)   # #60a5fa
V2_DARK = (0.145, 0.388, 0.922)    # #2563eb
V2_BORDER = (0.576, 0.773, 0.992)  # #93c5fd
V2_BG = (0.07, 0.13, 0.25)

SUSTAIN_TEAL = (0.176, 0.831, 0.749)       # #2dd4bf
SUSTAIN_TEAL_DARK = (0.059, 0.463, 0.431)  # #0f766e
SOFT_VIOLET = (0.506, 0.549, 0.973)        # #818cf8
BRASS_GOLD = (0.961, 0.741, 0.259)         # #f5bd42
BRASS_GOLD_DARK = (0.659, 0.447, 0.094)    # #a87218
BRASS_BG = (0.19, 0.14, 0.05)

# Rich metallic brass tones for vector instrument rendering
BRASS_SHINE = (0.996, 0.922, 0.635)
BRASS_LIGHT = (0.953, 0.761, 0.294)
BRASS_MID = (0.816, 0.565, 0.145)
BRASS_SHADOW = (0.471, 0.298, 0.059)
BRASS_DEEP = (0.255, 0.153, 0.027)
SILVER_LIGHT = (0.910, 0.933, 0.965)
SILVER_MID = (0.650, 0.695, 0.765)
SILVER_DARK = (0.340, 0.380, 0.450)

_STYLE_LABELS: Dict[str, Tuple[str, str]] = {
    "single_note": ("Melody", "Note"),
    "chord_block": ("Block Chord", "Chord"),
    "chord_roll": ("Roll", "Roll"),
    "chord": ("Chord", "Chord"),
    "free_voicing": ("Free Voicing", "Free"),
    "holding": ("Hold", "Hold"),
    "hold_or_rest": ("Hold/Rest", "Hold/Rest"),
    "rest": ("Rest", "Rest"),
    "idle": ("Idle", "Idle"),
}

_SEMITONE_VALVE_COMBOS_3: Dict[int, Tuple[int, ...]] = {
    0: (),
    1: (2,),
    2: (1,),
    3: (1, 2),
    4: (2, 3),
    5: (1, 3),
    6: (1, 2, 3),
}

_SEMITONE_VALVE_COMBOS_4: Dict[int, Tuple[int, ...]] = {
    0: (),
    1: (2,),
    2: (1,),
    3: (1, 2),
    4: (2, 3),
    5: (4,),
    6: (2, 4),
    7: (1, 4),
    8: (1, 2, 4),
    9: (2, 3, 4),
    10: (1, 3, 4),
    11: (1, 2, 3, 4),
}

_OPEN_HARMONICS: Dict[str, Tuple[int, ...]] = {
    "tuba": (22, 34, 41, 46, 50, 53, 58, 62, 65, 70),
    "baritone_euphonium": (34, 46, 53, 58, 62, 65, 68, 70, 74),
    "trumpet": (58, 65, 70, 74, 77, 82, 86),  # Concert pitches for written Bb trumpet C4..E6
}


def get_brass_valve_fingering(
    instrument_id: Optional[str],
    midi: int,
) -> Tuple[Tuple[int, ...], str]:
    """Return `(pressed_valves, label)` for `midi` on the selected brass instrument."""
    norm_id = normalize_brass_instrument_id(instrument_id)
    harmonics = _OPEN_HARMONICS.get(norm_id, _OPEN_HARMONICS["tuba"])
    use_4_valves = norm_id in {"tuba", "baritone_euphonium"}
    combo_map = _SEMITONE_VALVE_COMBOS_4 if use_4_valves else _SEMITONE_VALVE_COMBOS_3
    max_drop = 11 if use_4_valves else 6

    chosen_drop = 0
    for harmonic in harmonics:
        if harmonic >= midi:
            drop = harmonic - midi
            if drop <= max_drop:
                chosen_drop = drop
                break
            chosen_drop = max_drop
            break
    else:
        chosen_drop = 0

    valves = combo_map.get(chosen_drop, ())
    if not valves:
        return (), "Open"
    return valves, "+".join(str(v) for v in valves)


def format_style_label(style: Optional[str], compact: bool = False) -> str:
    """Format an internal voice style identifier for UI or canvas display."""
    norm = (style or "idle").strip().lower() or "idle"
    if norm in _STYLE_LABELS:
        full_lbl, compact_lbl = _STYLE_LABELS[norm]
        return compact_lbl if compact else full_lbl
    return norm.replace("_", " ").title()


def _normalize_voice(voice: Optional[str]) -> str:
    return "V2" if (voice or "V1").strip().upper() == "V2" else "V1"


def _voice_palette(
    voice: str,
) -> Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
]:
    if _normalize_voice(voice) == "V2":
        return V2_LIGHT, V2_DARK, V2_BORDER, V2_BG
    return V1_LIGHT, V1_DARK, V1_BORDER, V1_BG


def _rounded_rect(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    radius: float,
) -> None:
    """Trace a pill/rounded rectangle."""
    r = max(0.0, min(radius, w / 2.0, h / 2.0))
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    ctx.arc(x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    ctx.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def _draw_centered_text(
    ctx: cairo.Context,
    text: str,
    cx: float,
    cy: float,
    font_size: float,
    color: Tuple[float, float, float, float] | Tuple[float, float, float],
    bold: bool = False,
) -> None:
    """Draw text centered horizontally and vertically around (cx, cy)."""
    ctx.save()
    ctx.select_font_face(
        "Sans",
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(font_size)
    ext = ctx.text_extents(text)
    if len(color) == 4:
        ctx.set_source_rgba(*color)
    else:
        ctx.set_source_rgb(*color)
    tx = cx - (ext.width / 2.0 + ext.x_bearing)
    ty = cy - (ext.height / 2.0 + ext.y_bearing)
    ctx.move_to(tx, ty)
    ctx.show_text(text)
    ctx.restore()


def _draw_left_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    cy: float,
    font_size: float,
    color: Tuple[float, float, float, float] | Tuple[float, float, float],
    bold: bool = False,
) -> float:
    """Draw text left-aligned at `x`, vertically centered at `cy`. Returns text width."""
    ctx.save()
    ctx.select_font_face(
        "Sans",
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(font_size)
    ext = ctx.text_extents(text)
    if len(color) == 4:
        ctx.set_source_rgba(*color)
    else:
        ctx.set_source_rgb(*color)
    ty = cy - (ext.height / 2.0 + ext.y_bearing)
    ctx.move_to(x, ty)
    ctx.show_text(text)
    ctx.restore()
    return ext.width


def _collect_active_notes(snapshot: PianoStateSnapshot) -> Dict[int, ActiveNote]:
    """Map MIDI pitch to the highest-priority ActiveNote (struck beats pedal-only)."""
    active: Dict[int, ActiveNote] = {}
    for note in snapshot.active_notes:
        existing = active.get(note.midi)
        if existing is None or (existing.sustained_by_pedal and not note.sustained_by_pedal):
            active[note.midi] = note
    return active


def _voice_counts_from_snapshot(snapshot: PianoStateSnapshot) -> Tuple[int, int, int, int]:
    """Return `(v1_count, v1_max, v2_count, v2_max)` cleanly from snapshot or active notes."""
    v1_struck = sum(
        1
        for n in snapshot.active_notes
        if not n.sustained_by_pedal and _normalize_voice(getattr(n, "voice", "V1")) == "V1"
    )
    v2_struck = sum(
        1
        for n in snapshot.active_notes
        if not n.sustained_by_pedal and _normalize_voice(getattr(n, "voice", "V1")) == "V2"
    )
    raw_v1 = getattr(snapshot, "v1_active_count", 0)
    raw_v2 = getattr(snapshot, "v2_active_count", 0)
    v1_count = max(0 if raw_v1 is None else int(raw_v1), v1_struck)
    v2_count = max(0 if raw_v2 is None else int(raw_v2), v2_struck)
    v1_max = max(1, int(getattr(snapshot, "v1_max_notes", MAX_NOTES_PER_VOICE) or MAX_NOTES_PER_VOICE))
    v2_max = max(1, int(getattr(snapshot, "v2_max_notes", MAX_NOTES_PER_VOICE) or MAX_NOTES_PER_VOICE))
    return v1_count, v1_max, v2_count, v2_max


def _draw_voice_polyphony_pill(
    ctx: cairo.Context,
    right_x: float,
    min_left_x: float,
    cy: float,
    pill_h: float,
    voice: str,
    active_count: int,
    max_notes: int,
    style_text: Optional[str] = None,
) -> float:
    """Draw a compact `V1 N/4` (or `V1 N/4 · Style`) voice badge right-aligned at `right_x`."""
    norm_v = _normalize_voice(voice)
    light_rgb, _dark_rgb, border_rgb, bg_rgb = _voice_palette(norm_v)
    count_str = f"{norm_v} {max(0, active_count)}/{max(1, max_notes)}"
    text = f"{count_str} · {style_text}" if style_text else count_str
    is_active = active_count > 0 or bool(style_text and style_text.lower() not in {"idle", "rest"})

    font_sz = max(8.2, min(10.2, pill_h * 0.40))
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(font_sz)
    ext = ctx.text_extents(text)
    ctx.restore()

    pill_w = ext.width + 16.0
    pill_x = right_x - pill_w
    if pill_x < min_left_x:
        return right_x

    pill_y = cy - pill_h / 2.0
    _rounded_rect(ctx, pill_x, pill_y, pill_w, pill_h, 5.0)
    if is_active:
        ctx.set_source_rgb(*bg_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgba(light_rgb[0], light_rgb[1], light_rgb[2], 0.85)
        ctx.set_line_width(1.1)
        ctx.stroke()
        fg = border_rgb if active_count > 0 else light_rgb
    else:
        ctx.set_source_rgb(0.09, 0.11, 0.16)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.21, 0.25, 0.33)
        ctx.set_line_width(1.0)
        ctx.stroke()
        fg = (0.52, 0.58, 0.68)

    _draw_centered_text(
        ctx,
        text,
        pill_x + pill_w / 2.0,
        cy,
        font_sz,
        fg,
        bold=True,
    )
    return pill_x - 6.0


SUBDIVISION_PIPS: Tuple[str, ...] = ("1", "e", "&", "a")


def _draw_subdivision_grid_pill(
    ctx: cairo.Context,
    left_edge: float,
    right_edge: float,
    cy: float,
    pill_h: float,
    snapshot: PianoStateSnapshot,
) -> None:
    """Draw a compact 16th-note (1 e & a) subdivision indicator centered in available HUD space."""
    avail_w = right_edge - left_edge
    if avail_w <= 60.0:
        return

    status = str(getattr(snapshot, "status", "idle") or "idle").strip().lower()
    is_playing = status == "playing"
    try:
        raw_idx = int(getattr(snapshot, "subdivision_index", 0) or 0)
    except (TypeError, ValueError):
        raw_idx = 0
    sub_idx = max(0, min(3, raw_idx))

    cell_w = max(14.0, min(18.0, pill_h * 0.68))
    cell_h = max(12.0, pill_h - 5.0)
    cell_gap = 3.0
    cells_total_w = len(SUBDIVISION_PIPS) * cell_w + (len(SUBDIVISION_PIPS) - 1) * cell_gap

    prefix_text = "16TH"
    prefix_font = max(7.5, min(9.2, pill_h * 0.36))
    pip_font = max(8.5, min(10.5, pill_h * 0.43))

    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(prefix_font)
    prefix_ext = ctx.text_extents(prefix_text)
    ctx.restore()

    full_pill_w = 8.0 + prefix_ext.width + 6.0 + cells_total_w + 8.0
    compact_pill_w = 7.0 + cells_total_w + 7.0
    if avail_w >= full_pill_w + 4.0:
        show_prefix = True
        pill_w = full_pill_w
    elif avail_w >= compact_pill_w + 2.0:
        show_prefix = False
        pill_w = compact_pill_w
    else:
        return

    pill_x = left_edge + (avail_w - pill_w) / 2.0
    pill_y = cy - pill_h / 2.0

    _rounded_rect(ctx, pill_x, pill_y, pill_w, pill_h, 5.5)
    if is_playing:
        ctx.set_source_rgb(0.05, 0.12, 0.17)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.133, 0.827, 0.933, 0.65)
        ctx.set_line_width(1.1)
        ctx.stroke()
    else:
        ctx.set_source_rgb(0.09, 0.11, 0.16)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.21, 0.25, 0.33)
        ctx.set_line_width(1.0)
        ctx.stroke()

    cursor_x = pill_x + (8.0 if show_prefix else 7.0)
    if show_prefix:
        _draw_centered_text(
            ctx,
            prefix_text,
            cursor_x + prefix_ext.width / 2.0,
            cy,
            prefix_font,
            (0.40, 0.88, 0.96) if is_playing else (0.52, 0.58, 0.68),
            bold=True,
        )
        cursor_x += prefix_ext.width + 6.0

    cell_y = cy - cell_h / 2.0
    for idx, sym in enumerate(SUBDIVISION_PIPS):
        is_active = is_playing and idx == sub_idx
        _rounded_rect(ctx, cursor_x, cell_y, cell_w, cell_h, 3.2)
        if is_active:
            grad = cairo.LinearGradient(0.0, cell_y, 0.0, cell_y + cell_h)
            if idx == 0:
                grad.add_color_stop_rgb(0.0, 0.984, 0.780, 0.180)
                grad.add_color_stop_rgb(1.0, 0.851, 0.530, 0.035)
                border_rgb = (1.0, 0.918, 0.600)
                txt_rgb = (0.05, 0.07, 0.11)
            else:
                grad.add_color_stop_rgb(0.0, 0.090, 0.780, 0.900)
                grad.add_color_stop_rgb(1.0, 0.025, 0.480, 0.620)
                border_rgb = (0.620, 0.960, 1.0)
                txt_rgb = (1.0, 1.0, 1.0)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(*border_rgb)
            ctx.set_line_width(1.1)
            ctx.stroke()
        else:
            ctx.set_source_rgb(0.11, 0.14, 0.20)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.22, 0.27, 0.36)
            ctx.set_line_width(0.85)
            ctx.stroke()
            txt_rgb = (0.46, 0.52, 0.62)

        _draw_centered_text(
            ctx,
            sym,
            cursor_x + cell_w / 2.0,
            cy,
            pip_font,
            txt_rgb,
            bold=is_active,
        )
        cursor_x += cell_w + cell_gap


def _draw_top_hud(
    ctx: cairo.Context,
    width: float,
    header_h: float,
    snapshot: PianoStateSnapshot,
) -> None:
    """Render brass instrument range badge, voice color legend, 16th-note grid, and voice pills."""
    cy = header_h * 0.52
    font_sz = max(9.0, min(11.2, header_h * 0.31))
    spec = get_brass_instrument_spec(getattr(snapshot, "instrument", DEFAULT_BRASS_INSTRUMENT_ID))

    x = 14.0
    compact_legend = width < 960.0
    pill_h = min(24.0, max(19.0, header_h - 8.0))
    pill_y = cy - pill_h / 2.0

    inst_text = (
        f"{spec.display_name} · {spec.note_min}–{spec.note_max}"
        if not compact_legend
        else f"{spec.display_name.split()[0]} {spec.note_min}–{spec.note_max}"
    )
    inst_font = max(8.4, min(10.2, font_sz - 0.3))
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(inst_font)
    inst_ext = ctx.text_extents(inst_text)
    ctx.restore()
    inst_w = inst_ext.width + 14.0
    _rounded_rect(ctx, x, pill_y, inst_w, pill_h, 5.0)
    ctx.set_source_rgb(*BRASS_BG)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_GOLD)
    ctx.set_line_width(1.1)
    ctx.stroke()
    _draw_centered_text(
        ctx,
        inst_text,
        x + inst_w / 2.0,
        cy,
        inst_font,
        (0.99, 0.92, 0.72),
        bold=True,
    )
    x += inst_w + (8.0 if compact_legend else 12.0)

    legend_items = [
        (V1_LIGHT, False, "V1" if compact_legend else "V1 Lead"),
        (V2_LIGHT, False, "V2" if compact_legend else "V2 Harmony"),
        (SUSTAIN_TEAL, True, "Hold" if compact_legend else "Phrase Hold"),
    ]
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(font_sz)
    for color, is_outline, label in legend_items:
        swatch_sz = 9.5
        _rounded_rect(ctx, x, cy - swatch_sz / 2.0, swatch_sz, swatch_sz, 2.5)
        if is_outline:
            ctx.set_source_rgba(color[0], color[1], color[2], 0.18)
            ctx.fill_preserve()
            ctx.set_source_rgb(*color)
            ctx.set_line_width(1.6)
            ctx.stroke()
        else:
            ctx.set_source_rgb(*color)
            ctx.fill()
        x += swatch_sz + 5.0
        ext = ctx.text_extents(label)
        ctx.set_source_rgb(0.80, 0.84, 0.90)
        ctx.move_to(x, cy - (ext.height / 2.0 + ext.y_bearing))
        ctx.show_text(label)
        x += ext.width + (8.0 if compact_legend else 12.0)
    ctx.restore()

    pedals = snapshot.pedals or PedalState()
    right_x = width - 14.0
    min_left_x = x + 6.0

    pedal_badges = []
    if pedals.sustain:
        pedal_badges.append(("HOLD ON", True, SUSTAIN_TEAL, (0.05, 0.25, 0.24)))
    if pedals.soft:
        pedal_badges.append(("SOFT ON", True, SOFT_VIOLET, (0.14, 0.16, 0.32)))

    badge_font = max(8.2, min(10.2, font_sz - 0.5))
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(badge_font)
    for text, is_active, accent, active_bg in pedal_badges:
        ext = ctx.text_extents(text)
        pill_w = ext.width + 14.0
        right_x -= pill_w
        if right_x < min_left_x:
            right_x += pill_w
            break
        _rounded_rect(ctx, right_x, pill_y, pill_w, pill_h, 5.0)
        if is_active:
            ctx.set_source_rgb(*active_bg)
            ctx.fill_preserve()
            ctx.set_source_rgb(*accent)
            ctx.set_line_width(1.2)
            ctx.stroke()
            txt_color = (0.95, 0.97, 1.0)
        else:
            ctx.set_source_rgb(0.11, 0.13, 0.18)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.23, 0.27, 0.35)
            ctx.set_line_width(1.0)
            ctx.stroke()
            txt_color = (0.50, 0.56, 0.65)
        _draw_centered_text(
            ctx,
            text,
            right_x + pill_w / 2.0,
            cy,
            badge_font,
            txt_color,
            bold=True,
        )
        right_x -= 6.0
    ctx.restore()

    v1_count, v1_max, v2_count, v2_max = _voice_counts_from_snapshot(snapshot)
    right_x = _draw_voice_polyphony_pill(
        ctx=ctx,
        right_x=right_x,
        min_left_x=min_left_x,
        cy=cy,
        pill_h=pill_h,
        voice="V2",
        active_count=v2_count,
        max_notes=v2_max,
    )
    pills_left_edge = _draw_voice_polyphony_pill(
        ctx=ctx,
        right_x=right_x,
        min_left_x=min_left_x,
        cy=cy,
        pill_h=pill_h,
        voice="V1",
        active_count=v1_count,
        max_notes=v1_max,
    )

    _draw_subdivision_grid_pill(
        ctx=ctx,
        left_edge=min_left_x,
        right_edge=pills_left_edge,
        cy=cy,
        pill_h=pill_h,
        snapshot=snapshot,
    )


def _brass_linear_grad(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> cairo.LinearGradient:
    grad = cairo.LinearGradient(x0, y0, x1, y1)
    grad.add_color_stop_rgb(0.0, *BRASS_SHADOW)
    grad.add_color_stop_rgb(0.25, *BRASS_LIGHT)
    grad.add_color_stop_rgb(0.45, *BRASS_SHINE)
    grad.add_color_stop_rgb(0.72, *BRASS_MID)
    grad.add_color_stop_rgb(1.0, *BRASS_SHADOW)
    return grad


def _draw_bell_sound_waves(
    ctx: cairo.Context,
    cx: float,
    cy: float,
    base_r: float,
    angle_start: float,
    angle_end: float,
    glow_rgb: Tuple[float, float, float],
    active: bool,
) -> None:
    """Draw subtle acoustic wave arcs and glow around the brass bell when playing."""
    if not active:
        return
    ctx.save()
    glow = cairo.RadialGradient(cx, cy, base_r * 0.15, cx, cy, base_r * 2.1)
    glow.add_color_stop_rgba(0.0, glow_rgb[0], glow_rgb[1], glow_rgb[2], 0.28)
    glow.add_color_stop_rgba(0.55, glow_rgb[0], glow_rgb[1], glow_rgb[2], 0.08)
    glow.add_color_stop_rgba(1.0, glow_rgb[0], glow_rgb[1], glow_rgb[2], 0.0)
    ctx.set_source(glow)
    ctx.new_sub_path()
    ctx.arc(cx, cy, base_r * 2.1, 0.0, 2.0 * math.pi)
    ctx.fill()

    for idx, mult in enumerate((1.15, 1.50, 1.85)):
        alpha = 0.55 - idx * 0.15
        ctx.set_source_rgba(glow_rgb[0], glow_rgb[1], glow_rgb[2], alpha)
        ctx.set_line_width(2.0 - idx * 0.35)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.new_sub_path()
        ctx.arc(cx, cy, base_r * mult, angle_start, angle_end)
        ctx.stroke()
    ctx.restore()


def _draw_piston_valve(
    ctx: cairo.Context,
    cx: float,
    top_y: float,
    casing_w: float,
    casing_h: float,
    valve_num: int,
    valve_color: Optional[Tuple[float, float, float]],
    vertical: bool = True,
) -> None:
    """Draw a single brass piston valve casing, stem, and pearl button (depressed when active)."""
    is_pressed = valve_color is not None
    depress = (casing_h * 0.14) if is_pressed else 0.0

    ctx.save()
    # Valve casing body
    _rounded_rect(ctx, cx - casing_w * 0.5, top_y, casing_w, casing_h, casing_w * 0.28)
    casing_grad = _brass_linear_grad(cx - casing_w * 0.5, top_y, cx + casing_w * 0.5, top_y)
    ctx.set_source(casing_grad)
    ctx.fill_preserve()
    if is_pressed and valve_color is not None:
        ctx.set_source_rgba(valve_color[0], valve_color[1], valve_color[2], 0.90)
        ctx.set_line_width(1.6)
    else:
        ctx.set_source_rgb(*BRASS_DEEP)
        ctx.set_line_width(1.0)
    ctx.stroke()

    # Bottom cap
    cap_h = max(3.5, casing_h * 0.12)
    _rounded_rect(ctx, cx - casing_w * 0.55, top_y + casing_h - cap_h * 0.4, casing_w * 1.1, cap_h, 2.0)
    ctx.set_source_rgb(*BRASS_SHADOW)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(0.8)
    ctx.stroke()

    # Top valve cap
    _rounded_rect(ctx, cx - casing_w * 0.55, top_y - cap_h * 0.5, casing_w * 1.1, cap_h, 2.0)
    ctx.set_source_rgb(*BRASS_MID)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(0.8)
    ctx.stroke()

    # Silver piston stem + finger button
    stem_h = max(6.0, casing_h * 0.24) - depress
    stem_w = max(2.5, casing_w * 0.30)
    stem_y = top_y - cap_h * 0.5 - stem_h
    ctx.set_source_rgb(*SILVER_MID)
    ctx.rectangle(cx - stem_w * 0.5, stem_y, stem_w, stem_h)
    ctx.fill()

    btn_w = casing_w * 1.12
    btn_h = max(4.5, casing_h * 0.14)
    _rounded_rect(ctx, cx - btn_w * 0.5, stem_y - btn_h, btn_w, btn_h, btn_h * 0.45)
    if is_pressed and valve_color is not None:
        ctx.set_source_rgb(*valve_color)
        ctx.fill_preserve()
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.set_line_width(1.1)
        ctx.stroke()
    else:
        ctx.set_source_rgb(*SILVER_LIGHT)
        ctx.fill_preserve()
        ctx.set_source_rgb(*SILVER_DARK)
        ctx.set_line_width(0.9)
        ctx.stroke()

    # Valve number badge on casing (high-contrast dark numeral on brass)
    _draw_centered_text(
        ctx,
        str(valve_num),
        cx,
        top_y + casing_h * 0.5,
        max(8.0, min(11.5, casing_w * 0.72)),
        (0.10, 0.06, 0.01),
        bold=True,
    )
    ctx.restore()


def _draw_tuba_graphic(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    valve_colors: Dict[int, Tuple[float, float, float]],
    glow_rgb: Optional[Tuple[float, float, float]],
) -> None:
    """Draw a recognizable upright concert Tuba with wide flared bell, coiled tubing, and 4 valves."""
    ctx.save()
    scale = min(w / 320.0, h / 195.0)
    cx = x + w * 0.50
    cy = y + h * 0.53
    ctx.translate(cx, cy)
    ctx.scale(scale, scale)

    # Acoustic aura from upright bell
    _draw_bell_sound_waves(
        ctx,
        -52.0,
        -72.0,
        46.0,
        -math.pi * 0.85,
        -math.pi * 0.15,
        glow_rgb or V1_LIGHT,
        active=glow_rgb is not None,
    )

    # Outer main tuba body loop (large oval bugle)
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    # Outer main bow & body tubing
    ctx.new_sub_path()
    ctx.move_to(-46.0, -24.0)
    ctx.curve_to(-58.0, 35.0, -82.0, 74.0, -18.0, 78.0)
    ctx.curve_to(62.0, 82.0, 82.0, 48.0, 80.0, -6.0)
    ctx.curve_to(78.0, -54.0, 40.0, -70.0, -6.0, -56.0)
    ctx.curve_to(-32.0, -48.0, -34.0, -24.0, -24.0, 4.0)

    # Dark shadow stroke underneath for 3D depth
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(24.0)
    ctx.stroke_preserve()

    # Main brass tube body
    body_grad = _brass_linear_grad(-80.0, -70.0, 85.0, 80.0)
    ctx.set_source(body_grad)
    ctx.set_line_width(20.0)
    ctx.stroke_preserve()

    # Specular highlight along outer wrap
    ctx.set_source_rgba(1.0, 0.97, 0.80, 0.42)
    ctx.set_line_width(4.5)
    ctx.stroke()

    # Inner coiled tuning slide loop
    ctx.new_sub_path()
    ctx.move_to(-18.0, 46.0)
    ctx.curve_to(12.0, 58.0, 52.0, 50.0, 52.0, 12.0)
    ctx.curve_to(52.0, -22.0, 22.0, -38.0, -8.0, -28.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(13.5)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(10.5)
    ctx.stroke()

    # Leadpipe + silver mouthpiece on the right side
    ctx.new_sub_path()
    ctx.move_to(56.0, 4.0)
    ctx.curve_to(88.0, 4.0, 108.0, -14.0, 118.0, -36.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(8.5)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(6.2)
    ctx.stroke()

    # Mouthpiece cup
    ctx.save()
    ctx.translate(120.0, -40.0)
    ctx.rotate(-0.95)
    ctx.move_to(-6.0, -5.0)
    ctx.line_to(6.0, -5.0)
    ctx.line_to(3.0, 4.0)
    ctx.line_to(-3.0, 4.0)
    ctx.close_path()
    ctx.set_source_rgb(*SILVER_LIGHT)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SILVER_DARK)
    ctx.set_line_width(1.0)
    ctx.stroke()
    ctx.restore()

    # Large upright flared Tuba bell (top-left)
    ctx.new_sub_path()
    ctx.move_to(-66.0, -18.0)
    ctx.curve_to(-72.0, -44.0, -90.0, -64.0, -102.0, -76.0)
    ctx.line_to(-4.0, -76.0)
    ctx.curve_to(-16.0, -62.0, -30.0, -42.0, -32.0, -18.0)
    ctx.close_path()
    bell_grad = _brass_linear_grad(-102.0, -76.0, -4.0, -76.0)
    ctx.set_source(bell_grad)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(1.8)
    ctx.stroke()

    # Bell rim & dark interior throat ellipse
    ctx.save()
    ctx.translate(-53.0, -76.0)
    ctx.scale(1.0, 0.22)
    ctx.arc(0.0, 0.0, 49.0, 0.0, 2.0 * math.pi)
    ctx.set_source_rgb(*BRASS_SHINE)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(2.0)
    ctx.stroke()

    ctx.arc(0.0, 1.0, 41.0, 0.0, 2.0 * math.pi)
    throat = cairo.RadialGradient(0.0, 2.0, 4.0, 0.0, 0.0, 42.0)
    throat.add_color_stop_rgb(0.0, 0.07, 0.04, 0.01)
    throat.add_color_stop_rgb(0.75, 0.24, 0.13, 0.03)
    throat.add_color_stop_rgb(1.0, *BRASS_SHADOW)
    ctx.set_source(throat)
    ctx.fill()
    ctx.restore()

    # 4-valve cluster in center-right
    valve_xs = (-6.0, 11.0, 28.0, 45.0)
    for idx, vx in enumerate(valve_xs, start=1):
        _draw_piston_valve(
            ctx,
            cx=vx,
            top_y=-14.0,
            casing_w=13.0,
            casing_h=44.0,
            valve_num=idx,
            valve_color=valve_colors.get(idx),
        )

    ctx.restore()
    ctx.restore()


def _draw_euphonium_graphic(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    valve_colors: Dict[int, Tuple[float, float, float]],
    glow_rgb: Optional[Tuple[float, float, float]],
) -> None:
    """Draw a recognizable Baritone / Euphonium with medium upright bell, compact wrap, and 4 valves."""
    ctx.save()
    scale = min(w / 300.0, h / 190.0)
    cx = x + w * 0.50
    cy = y + h * 0.54
    ctx.translate(cx, cy)
    ctx.scale(scale, scale)

    _draw_bell_sound_waves(
        ctx,
        -38.0,
        -70.0,
        36.0,
        -math.pi * 0.85,
        -math.pi * 0.15,
        glow_rgb or V1_LIGHT,
        active=glow_rgb is not None,
    )

    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    # Compact upright oval body wrap (narrower & taller proportion than Tuba)
    ctx.new_sub_path()
    ctx.move_to(-32.0, -20.0)
    ctx.curve_to(-40.0, 32.0, -48.0, 72.0, -4.0, 74.0)
    ctx.curve_to(44.0, 76.0, 56.0, 44.0, 54.0, -4.0)
    ctx.curve_to(52.0, -42.0, 26.0, -56.0, -4.0, -44.0)
    ctx.curve_to(-22.0, -36.0, -22.0, -14.0, -16.0, 8.0)

    body_grad = _brass_linear_grad(-52.0, -60.0, 60.0, 75.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(17.0)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(14.0)
    ctx.stroke_preserve()
    ctx.set_source_rgba(1.0, 0.97, 0.80, 0.40)
    ctx.set_line_width(3.2)
    ctx.stroke()

    # Compensating inner tuning loop
    ctx.new_sub_path()
    ctx.move_to(-10.0, 44.0)
    ctx.curve_to(12.0, 52.0, 34.0, 42.0, 34.0, 12.0)
    ctx.curve_to(34.0, -14.0, 14.0, -26.0, -6.0, -20.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(10.0)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(7.8)
    ctx.stroke()

    # Curved leadpipe + mouthpiece on the right
    ctx.new_sub_path()
    ctx.move_to(38.0, -2.0)
    ctx.curve_to(68.0, -2.0, 86.0, -18.0, 94.0, -38.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(7.2)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(5.2)
    ctx.stroke()

    ctx.save()
    ctx.translate(96.0, -42.0)
    ctx.rotate(-0.90)
    ctx.move_to(-5.0, -4.5)
    ctx.line_to(5.0, -4.5)
    ctx.line_to(2.5, 3.5)
    ctx.line_to(-2.5, 3.5)
    ctx.close_path()
    ctx.set_source_rgb(*SILVER_LIGHT)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SILVER_DARK)
    ctx.set_line_width(0.9)
    ctx.stroke()
    ctx.restore()

    # Medium upright flared bell (distinctly narrower than Tuba)
    ctx.new_sub_path()
    ctx.move_to(-46.0, -16.0)
    ctx.curve_to(-52.0, -40.0, -64.0, -60.0, -72.0, -72.0)
    ctx.line_to(-4.0, -72.0)
    ctx.curve_to(-12.0, -58.0, -22.0, -38.0, -22.0, -16.0)
    ctx.close_path()
    bell_grad = _brass_linear_grad(-72.0, -72.0, -4.0, -72.0)
    ctx.set_source(bell_grad)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(1.6)
    ctx.stroke()

    # Bell rim & throat
    ctx.save()
    ctx.translate(-38.0, -72.0)
    ctx.scale(1.0, 0.22)
    ctx.arc(0.0, 0.0, 34.0, 0.0, 2.0 * math.pi)
    ctx.set_source_rgb(*BRASS_SHINE)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(1.8)
    ctx.stroke()

    ctx.arc(0.0, 1.0, 28.0, 0.0, 2.0 * math.pi)
    throat = cairo.RadialGradient(0.0, 2.0, 3.0, 0.0, 0.0, 29.0)
    throat.add_color_stop_rgb(0.0, 0.07, 0.04, 0.01)
    throat.add_color_stop_rgb(0.75, 0.24, 0.13, 0.03)
    throat.add_color_stop_rgb(1.0, *BRASS_SHADOW)
    ctx.set_source(throat)
    ctx.fill()
    ctx.restore()

    # 3 top-action valves + 4th compensating valve
    for idx, vx in enumerate((-6.0, 10.0, 26.0, 42.0), start=1):
        _draw_piston_valve(
            ctx,
            cx=vx,
            top_y=-14.0,
            casing_w=12.0,
            casing_h=40.0,
            valve_num=idx,
            valve_color=valve_colors.get(idx),
        )

    ctx.restore()
    ctx.restore()


def _draw_trumpet_graphic(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    valve_colors: Dict[int, Tuple[float, float, float]],
    glow_rgb: Optional[Tuple[float, float, float]],
) -> None:
    """Draw a recognizable horizontal Bb Trumpet with leadpipe, 3 piston valves, and flared bell."""
    ctx.save()
    scale = min(w / 340.0, h / 160.0)
    cx = x + w * 0.49
    cy = y + h * 0.54
    ctx.translate(cx, cy)
    ctx.scale(scale, scale)

    # Sound waves projecting right from horizontal bell
    _draw_bell_sound_waves(
        ctx,
        134.0,
        -16.0,
        36.0,
        -math.pi * 0.36,
        math.pi * 0.36,
        glow_rgb or V1_LIGHT,
        active=glow_rgb is not None,
    )

    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    body_grad = _brass_linear_grad(-140.0, -40.0, 140.0, 40.0)

    # Lower tuning slide loop (below valve cluster)
    ctx.new_sub_path()
    ctx.move_to(-120.0, 4.0)
    ctx.line_to(36.0, 4.0)
    ctx.curve_to(60.0, 4.0, 62.0, 26.0, 36.0, 26.0)
    ctx.line_to(-46.0, 26.0)
    ctx.curve_to(-64.0, 26.0, -64.0, 4.0, -46.0, 4.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(8.5)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(6.2)
    ctx.stroke()

    # 3rd valve slide finger ring
    ctx.new_sub_path()
    ctx.arc(-50.0, 35.0, 7.5, 0.0, 2.0 * math.pi)
    ctx.set_source_rgb(*BRASS_MID)
    ctx.set_line_width(2.4)
    ctx.stroke()

    # Upper bell pipe extending horizontally to the right
    ctx.new_sub_path()
    ctx.move_to(-22.0, -16.0)
    ctx.line_to(74.0, -16.0)
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(9.0)
    ctx.stroke_preserve()
    ctx.set_source(body_grad)
    ctx.set_line_width(6.8)
    ctx.stroke()

    # Cross-braces connecting upper & lower tubes
    for bx in (-36.0, 28.0):
        ctx.new_sub_path()
        ctx.move_to(bx, -16.0)
        ctx.line_to(bx, 4.0)
        ctx.set_source_rgb(*BRASS_SHADOW)
        ctx.set_line_width(3.2)
        ctx.stroke()

    # Flared Trumpet Bell on the right
    ctx.new_sub_path()
    ctx.move_to(70.0, -20.0)
    ctx.curve_to(98.0, -22.0, 120.0, -36.0, 134.0, -48.0)
    ctx.line_to(134.0, 16.0)
    ctx.curve_to(120.0, 4.0, 98.0, -10.0, 70.0, -12.0)
    ctx.close_path()
    bell_grad = _brass_linear_grad(70.0, -48.0, 70.0, 16.0)
    ctx.set_source(bell_grad)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(1.6)
    ctx.stroke()

    # Bell rim & throat ellipse
    ctx.save()
    ctx.translate(134.0, -16.0)
    ctx.scale(0.22, 1.0)
    ctx.arc(0.0, 0.0, 32.0, 0.0, 2.0 * math.pi)
    ctx.set_source_rgb(*BRASS_SHINE)
    ctx.fill_preserve()
    ctx.set_source_rgb(*BRASS_DEEP)
    ctx.set_line_width(1.8)
    ctx.stroke()

    ctx.arc(-1.0, 0.0, 26.0, 0.0, 2.0 * math.pi)
    throat = cairo.RadialGradient(-2.0, 0.0, 3.0, 0.0, 0.0, 27.0)
    throat.add_color_stop_rgb(0.0, 0.07, 0.04, 0.01)
    throat.add_color_stop_rgb(0.75, 0.24, 0.13, 0.03)
    throat.add_color_stop_rgb(1.0, *BRASS_SHADOW)
    ctx.set_source(throat)
    ctx.fill()
    ctx.restore()

    # Silver mouthpiece on the far left
    ctx.new_sub_path()
    ctx.move_to(-144.0, -4.0)
    ctx.line_to(-134.0, 0.0)
    ctx.line_to(-120.0, 1.0)
    ctx.line_to(-120.0, 7.0)
    ctx.line_to(-134.0, 8.0)
    ctx.line_to(-144.0, 12.0)
    ctx.close_path()
    ctx.set_source_rgb(*SILVER_LIGHT)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SILVER_DARK)
    ctx.set_line_width(1.1)
    ctx.stroke()

    # 3 Piston Valves in center
    for idx, vx in enumerate((-18.0, -2.0, 14.0), start=1):
        _draw_piston_valve(
            ctx,
            cx=vx,
            top_y=-24.0,
            casing_w=12.5,
            casing_h=44.0,
            valve_num=idx,
            valve_color=valve_colors.get(idx),
        )

    ctx.restore()
    ctx.restore()


def _draw_telemetry_panel(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    snapshot: PianoStateSnapshot,
    inst_spec: Any,
    active_notes: List[ActiveNote],
) -> None:
    """Draw valve fingering readout, active V1/V2 note chips, and brass pitch-register bar."""
    inst_id = normalize_brass_instrument_id(getattr(inst_spec, "id", DEFAULT_BRASS_INSTRUMENT_ID))
    num_valves = 3 if inst_id == "trumpet" else 4

    # Subtle divider line on the left of telemetry panel
    ctx.save()
    ctx.set_source_rgba(CHASSIS_BORDER[0], CHASSIS_BORDER[1], CHASSIS_BORDER[2], 0.75)
    ctx.set_line_width(1.0)
    ctx.move_to(x - 8.0, y + 10.0)
    ctx.line_to(x - 8.0, y + h - 10.0)
    ctx.stroke()
    ctx.restore()

    v1_notes = sorted(
        [n for n in active_notes if _normalize_voice(getattr(n, "voice", "V1")) == "V1"],
        key=lambda n: n.midi,
        reverse=True,
    )
    v2_notes = sorted(
        [n for n in active_notes if _normalize_voice(getattr(n, "voice", "V1")) == "V2"],
        key=lambda n: n.midi,
        reverse=True,
    )

    primary_note = v1_notes[0] if v1_notes else (v2_notes[0] if v2_notes else None)
    if primary_note is not None:
        primary_valves, primary_combo = get_brass_valve_fingering(inst_id, primary_note.midi)
        primary_voice = _normalize_voice(getattr(primary_note, "voice", "V1"))
        primary_color = V2_LIGHT if primary_voice == "V2" else V1_LIGHT
        primary_name = primary_note.note_name or midi_to_note_name(primary_note.midi)
    else:
        primary_valves, primary_combo = (), "Idle"
        primary_voice = "V1"
        primary_color = (0.50, 0.56, 0.66)
        primary_name = "—"

    # Row 1: Valve Fingering Indicator + Primary Pitch
    row1_h = min(44.0, max(32.0, h * 0.27))
    row1_y = y + 8.0
    _rounded_rect(ctx, x, row1_y, w, row1_h, 6.0)
    ctx.set_source_rgb(0.062, 0.075, 0.108)
    ctx.fill_preserve()
    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.stroke()

    label_x = x + 10.0
    _draw_left_text(
        ctx,
        "VALVES",
        label_x,
        row1_y + row1_h * 0.34,
        max(7.8, min(9.2, row1_h * 0.22)),
        (0.56, 0.62, 0.72),
        bold=True,
    )
    _draw_left_text(
        ctx,
        f"{primary_name} · {primary_combo}" if primary_note else "Ready",
        label_x,
        row1_y + row1_h * 0.68,
        max(9.0, min(11.5, row1_h * 0.28)),
        primary_color if primary_note else (0.56, 0.62, 0.72),
        bold=True,
    )

    btn_r = min(13.0, max(9.5, row1_h * 0.31))
    btn_gap = 6.0
    btns_right = x + w - 10.0
    for v_idx in range(num_valves, 0, -1):
        bx = btns_right - btn_r
        by = row1_y + row1_h * 0.5
        is_down = v_idx in primary_valves
        ctx.save()
        ctx.new_sub_path()
        ctx.arc(bx, by, btn_r, 0.0, 2.0 * math.pi)
        if is_down:
            ctx.set_source_rgb(*primary_color)
            ctx.fill_preserve()
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.set_line_width(1.2)
            ctx.stroke()
            txt_rgb = (0.05, 0.07, 0.11)
        else:
            ctx.set_source_rgb(0.10, 0.12, 0.18)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.24, 0.29, 0.38)
            ctx.set_line_width(1.0)
            ctx.stroke()
            txt_rgb = (0.52, 0.58, 0.68)
        ctx.restore()
        _draw_centered_text(ctx, str(v_idx), bx, by, btn_r * 0.95, txt_rgb, bold=True)
        btns_right -= (btn_r * 2.0 + btn_gap)

    # Row 2: Active V1 & V2 Note Chips
    row2_y = row1_y + row1_h + 8.0
    row2_h = max(44.0, h - (row1_h + 52.0))
    _rounded_rect(ctx, x, row2_y, w, row2_h, 6.0)
    ctx.set_source_rgb(0.055, 0.068, 0.098)
    ctx.fill_preserve()
    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.stroke()

    lane_h = row2_h * 0.5
    for lane_idx, (voice_tag, notes_list) in enumerate((("V1", v1_notes), ("V2", v2_notes))):
        ly = row2_y + lane_idx * lane_h + lane_h * 0.5
        light_rgb, _dark_rgb, border_rgb, bg_rgb = _voice_palette(voice_tag)

        # Voice badge
        badge_w = 28.0
        badge_h = min(19.0, lane_h - 6.0)
        _rounded_rect(ctx, x + 8.0, ly - badge_h * 0.5, badge_w, badge_h, 4.0)
        ctx.set_source_rgb(*bg_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgb(*light_rgb)
        ctx.set_line_width(1.0)
        ctx.stroke()
        _draw_centered_text(ctx, voice_tag, x + 8.0 + badge_w * 0.5, ly, 9.2, border_rgb, bold=True)

        chip_x = x + 42.0
        if not notes_list:
            _draw_left_text(
                ctx,
                "Rest / Idle",
                chip_x,
                ly,
                9.2,
                (0.42, 0.48, 0.58),
                bold=False,
            )
            continue

        for note in notes_list[:4]:
            n_name = note.note_name or midi_to_note_name(note.midi)
            _, combo = get_brass_valve_fingering(inst_id, note.midi)
            chip_txt = f"{n_name} ({combo})"
            chip_font = 8.8 if w >= 420 else 8.0
            ctx.save()
            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(chip_font)
            ext = ctx.text_extents(chip_txt)
            ctx.restore()
            chip_w = ext.width + 12.0
            if chip_x + chip_w > x + w - 8.0:
                break
            _rounded_rect(ctx, chip_x, ly - badge_h * 0.5, chip_w, badge_h, 4.0)
            if note.sustained_by_pedal:
                ctx.set_source_rgba(SUSTAIN_TEAL[0], SUSTAIN_TEAL[1], SUSTAIN_TEAL[2], 0.16)
                ctx.fill_preserve()
                ctx.set_source_rgb(*SUSTAIN_TEAL)
                ctx.set_line_width(1.2)
                ctx.stroke()
                fg = (0.70, 0.98, 0.94)
            else:
                ctx.set_source_rgb(*bg_rgb)
                ctx.fill_preserve()
                ctx.set_source_rgb(*light_rgb)
                ctx.set_line_width(1.1)
                ctx.stroke()
                fg = (1.0, 1.0, 1.0)
            _draw_centered_text(ctx, chip_txt, chip_x + chip_w * 0.5, ly, chip_font, fg, bold=True)
            chip_x += chip_w + 5.0

    # Row 3: Brass Register / Pitch Span Bar
    bar_y = y + h - 24.0
    bar_h = 10.0
    bar_x = x + 32.0
    bar_w = max(60.0, w - 64.0)

    _draw_centered_text(ctx, inst_spec.note_min, x + 15.0, bar_y + bar_h * 0.5, 8.6, BRASS_GOLD, bold=True)
    _draw_centered_text(ctx, inst_spec.note_max, x + w - 15.0, bar_y + bar_h * 0.5, 8.6, BRASS_GOLD, bold=True)

    _rounded_rect(ctx, bar_x, bar_y, bar_w, bar_h, 4.5)
    reg_grad = cairo.LinearGradient(bar_x, bar_y, bar_x + bar_w, bar_y)
    reg_grad.add_color_stop_rgb(0.0, 0.14, 0.11, 0.05)
    reg_grad.add_color_stop_rgb(0.5, 0.24, 0.18, 0.07)
    reg_grad.add_color_stop_rgb(1.0, 0.14, 0.11, 0.05)
    ctx.set_source(reg_grad)
    ctx.fill_preserve()
    ctx.set_source_rgba(BRASS_GOLD[0], BRASS_GOLD[1], BRASS_GOLD[2], 0.55)
    ctx.set_line_width(1.0)
    ctx.stroke()

    span = max(1, int(inst_spec.midi_max) - int(inst_spec.midi_min))
    for note in active_notes:
        t = max(0.0, min(1.0, (note.midi - int(inst_spec.midi_min)) / float(span)))
        px = bar_x + t * bar_w
        py = bar_y + bar_h * 0.5
        v_norm = _normalize_voice(getattr(note, "voice", "V1"))
        dot_rgb = SUSTAIN_TEAL if note.sustained_by_pedal else (V2_LIGHT if v_norm == "V2" else V1_LIGHT)
        ctx.save()
        ctx.new_sub_path()
        ctx.arc(px, py, 5.2, 0.0, 2.0 * math.pi)
        ctx.set_source_rgb(*dot_rgb)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.05, 0.07, 0.11)
        ctx.set_line_width(1.1)
        ctx.stroke()
        ctx.restore()


def render_piano(
    ctx: cairo.Context,
    width: float,
    height: float,
    snapshot: Optional[PianoStateSnapshot] = None,
) -> None:
    """Render the selected brass instrument (Tuba, Baritone/Euphonium, or Trumpet) + live valves & pitches."""
    if width <= 0 or height <= 0:
        return

    if snapshot is None:
        snapshot = PianoStateSnapshot(status="idle")

    ctx.set_source_rgb(*BG_COLOR)
    ctx.rectangle(0.0, 0.0, width, height)
    ctx.fill()

    header_h = min(38.0, max(28.0, height * 0.15))
    _draw_top_hud(ctx, width, header_h, snapshot)

    pad_x = 12.0
    pad_bottom = 10.0
    stage_x = pad_x
    stage_y = header_h + 2.0
    stage_w = max(120.0, width - 2.0 * pad_x)
    stage_h = max(60.0, height - stage_y - pad_bottom)

    # Outer dark studio stage frame
    _rounded_rect(ctx, stage_x, stage_y, stage_w, stage_h, 6.0)
    ctx.set_source_rgb(*CHASSIS_COLOR)
    ctx.fill_preserve()
    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.stroke()

    inst_spec = get_brass_instrument_spec(getattr(snapshot, "instrument", DEFAULT_BRASS_INSTRUMENT_ID))
    inst_id = normalize_brass_instrument_id(getattr(inst_spec, "id", DEFAULT_BRASS_INSTRUMENT_ID))

    active_by_midi = _collect_active_notes(snapshot)
    active_notes = list(active_by_midi.values())

    # Determine valve highlights from primary active note (V1 preferred over V2)
    v1_active = sorted(
        [n for n in active_notes if _normalize_voice(getattr(n, "voice", "V1")) == "V1"],
        key=lambda n: n.midi,
        reverse=True,
    )
    v2_active = sorted(
        [n for n in active_notes if _normalize_voice(getattr(n, "voice", "V1")) == "V2"],
        key=lambda n: n.midi,
        reverse=True,
    )
    valve_colors: Dict[int, Tuple[float, float, float]] = {}
    for note in v2_active[:1]:
        valves, _ = get_brass_valve_fingering(inst_id, note.midi)
        for v in valves:
            valve_colors[v] = SUSTAIN_TEAL if note.sustained_by_pedal else V2_LIGHT
    for note in v1_active[:1]:
        valves, _ = get_brass_valve_fingering(inst_id, note.midi)
        for v in valves:
            valve_colors[v] = SUSTAIN_TEAL if note.sustained_by_pedal else V1_LIGHT

    is_playing = str(getattr(snapshot, "status", "idle") or "idle").strip().lower() == "playing"
    glow_rgb: Optional[Tuple[float, float, float]] = None
    if is_playing and active_notes:
        glow_rgb = V1_LIGHT if v1_active else V2_LIGHT

    # Split stage into Left (Brass Instrument Vector) and Right (Valve & Pitch Telemetry)
    if stage_w >= 540.0:
        inst_w = stage_w * 0.46
        inst_x = stage_x + 8.0
        tel_x = stage_x + inst_w + 16.0
        tel_w = stage_w - inst_w - 26.0

        # Instrument badge in top-left of stage
        _draw_left_text(
            ctx,
            inst_spec.display_name.upper(),
            inst_x + 8.0,
            stage_y + 16.0,
            9.5,
            BRASS_GOLD,
            bold=True,
        )

        if inst_id == "trumpet":
            _draw_trumpet_graphic(ctx, inst_x, stage_y + 14.0, inst_w, stage_h - 18.0, valve_colors, glow_rgb)
        elif inst_id == "baritone_euphonium":
            _draw_euphonium_graphic(ctx, inst_x, stage_y + 10.0, inst_w, stage_h - 14.0, valve_colors, glow_rgb)
        else:
            _draw_tuba_graphic(ctx, inst_x, stage_y + 10.0, inst_w, stage_h - 14.0, valve_colors, glow_rgb)

        _draw_telemetry_panel(
            ctx,
            tel_x,
            stage_y + 4.0,
            tel_w,
            stage_h - 8.0,
            snapshot,
            inst_spec,
            active_notes,
        )
    else:
        if inst_id == "trumpet":
            _draw_trumpet_graphic(ctx, stage_x + 6.0, stage_y + 6.0, stage_w - 12.0, stage_h - 12.0, valve_colors, glow_rgb)
        elif inst_id == "baritone_euphonium":
            _draw_euphonium_graphic(ctx, stage_x + 6.0, stage_y + 6.0, stage_w - 12.0, stage_h - 12.0, valve_colors, glow_rgb)
        else:
            _draw_tuba_graphic(ctx, stage_x + 6.0, stage_y + 6.0, stage_w - 12.0, stage_h - 12.0, valve_colors, glow_rgb)


def render_piano_to_surface(
    snapshot: Optional[PianoStateSnapshot],
    width: int = 1280,
    height: int = 280,
) -> cairo.ImageSurface:
    """Render a brass instrument snapshot onto an offscreen Cairo ARGB32 surface."""
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    render_piano(ctx, float(width), float(height), snapshot)
    surface.flush()
    return surface


class PianoCanvas(Gtk.DrawingArea):
    """GTK4 DrawingArea displaying the live brass instrument, valves, and active voices."""

    def __init__(self, snapshot: Optional[PianoStateSnapshot] = None) -> None:
        super().__init__()
        self._snapshot: PianoStateSnapshot = snapshot or PianoStateSnapshot(status="idle")
        self.set_hexpand(True)
        self.set_vexpand(False)
        self.set_content_height(225)
        self.set_content_width(960)
        self.set_draw_func(self._on_draw)

    @property
    def snapshot(self) -> PianoStateSnapshot:
        return self._snapshot

    def update_snapshot(self, snapshot: PianoStateSnapshot) -> None:
        """Store the latest snapshot and schedule a redraw."""
        self._snapshot = snapshot
        self.queue_draw()

    def _on_draw(
        self,
        _area: Gtk.DrawingArea,
        ctx: cairo.Context,
        width: int,
        height: int,
    ) -> None:
        render_piano(ctx, float(width), float(height), self._snapshot)
