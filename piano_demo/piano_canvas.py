"""Pure Cairo 88-key pitch reference & brass range renderer and GTK4 DrawingArea widget."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from piano_demo.models import (
    ActiveNote,
    MAX_NOTES_PER_VOICE,
    MIDI_MAX,
    MIDI_MIN,
    PedalState,
    PianoStateSnapshot,
    is_black_key,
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

# V1 (Upper / Melody voice): warm amber
V1_LIGHT = (0.984, 0.573, 0.235)   # #fb923c
V1_DARK = (0.918, 0.345, 0.047)    # #ea580c
V1_BORDER = (0.996, 0.843, 0.667)  # #fed7aa
V1_BG = (0.20, 0.11, 0.06)

# V2 (Lower / Harmony-Bass voice): cool blue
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

BLACK_KEY_OFFSETS = {
    1: -0.08,  # C#
    3: 0.08,   # D#
    6: -0.10,  # F#
    8: 0.0,    # G#
    10: 0.10,  # A#
}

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


def _rounded_bottom_rect(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    radius: float,
) -> None:
    """Trace a rectangle with rounded bottom corners."""
    r = max(0.0, min(radius, w / 2.0, h / 2.0))
    ctx.new_sub_path()
    ctx.move_to(x, y)
    ctx.line_to(x + w, y)
    ctx.line_to(x + w, y + h - r)
    if r > 0:
        ctx.arc(x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    else:
        ctx.line_to(x + w, y + h)
    ctx.line_to(x + r, y + h)
    if r > 0:
        ctx.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    else:
        ctx.line_to(x, y + h)
    ctx.close_path()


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

    # Outer capsule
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
                # Warm gold highlight for downbeat '1'
                grad.add_color_stop_rgb(0.0, 0.984, 0.780, 0.180)
                grad.add_color_stop_rgb(1.0, 0.851, 0.530, 0.035)
                border_rgb = (1.0, 0.918, 0.600)
                txt_rgb = (0.05, 0.07, 0.11)
            else:
                # Bright cyan highlight for 'e', '&', 'a'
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

    # Left side: Active brass instrument range pill + Voice color legend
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

    # Right side: Active articulation/hold badges (when active) + V2 / V1 voice polyphony pills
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

    # Center 16th-note (1 e & a) subdivision indicator cleanly between legend and voice pills
    _draw_subdivision_grid_pill(
        ctx=ctx,
        left_edge=min_left_x,
        right_edge=pills_left_edge,
        cy=cy,
        pill_h=pill_h,
        snapshot=snapshot,
    )


def render_piano(
    ctx: cairo.Context,
    width: float,
    height: float,
    snapshot: Optional[PianoStateSnapshot] = None,
) -> None:
    """Render a full 88-key piano (A0..C8), active V1/V2 voices, note names, and pedals."""
    if width <= 0 or height <= 0:
        return

    if snapshot is None:
        snapshot = PianoStateSnapshot(status="idle")

    # Background
    ctx.set_source_rgb(*BG_COLOR)
    ctx.rectangle(0.0, 0.0, width, height)
    ctx.fill()

    header_h = min(38.0, max(28.0, height * 0.15))
    _draw_top_hud(ctx, width, header_h, snapshot)

    pad_x = 12.0
    pad_bottom = max(16.0, min(22.0, height * 0.085))
    kb_x = pad_x
    kb_y = header_h + 2.0
    kb_w = max(120.0, width - 2.0 * pad_x)
    kb_h = max(60.0, height - kb_y - pad_bottom)

    # Outer ebony piano keybed frame
    _rounded_rect(ctx, kb_x - 3.0, kb_y - 2.0, kb_w + 6.0, kb_h + 4.0, 4.0)
    ctx.set_source_rgb(*CHASSIS_COLOR)
    ctx.fill_preserve()
    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.stroke()

    # Red felt rail across the top of the keybed
    felt_h = max(4.0, min(7.0, kb_h * 0.032))
    felt_grad = cairo.LinearGradient(0.0, kb_y, 0.0, kb_y + felt_h)
    felt_grad.add_color_stop_rgb(0.0, *FELT_DARK)
    felt_grad.add_color_stop_rgb(0.45, *FELT_MAIN)
    felt_grad.add_color_stop_rgb(0.8, *FELT_HIGHLIGHT)
    felt_grad.add_color_stop_rgb(1.0, *FELT_DARK)
    ctx.set_source(felt_grad)
    ctx.rectangle(kb_x, kb_y, kb_w, felt_h)
    ctx.fill()

    keys_y = kb_y + felt_h
    keys_h = kb_h - felt_h

    white_midis: List[int] = [m for m in range(MIDI_MIN, MIDI_MAX + 1) if not is_black_key(m)]
    black_midis: List[int] = [m for m in range(MIDI_MIN, MIDI_MAX + 1) if is_black_key(m)]
    white_index: Dict[int, int] = {m: idx for idx, m in enumerate(white_midis)}

    white_w = kb_w / float(len(white_midis))
    black_w = white_w * 0.62
    black_h = keys_h * 0.60

    active_by_midi = _collect_active_notes(snapshot)
    inst_spec = get_brass_instrument_spec(getattr(snapshot, "instrument", DEFAULT_BRASS_INSTRUMENT_ID))
    range_lo = int(inst_spec.midi_min)
    range_hi = int(inst_spec.midi_max)

    # Highlight playable brass instrument range along the felt rail
    def _midi_center_x(m: int) -> float:
        if not is_black_key(m):
            return kb_x + (white_index[m] + 0.5) * white_w
        left_w = white_index[m - 1]
        seam = kb_x + (left_w + 1) * white_w
        return seam + BLACK_KEY_OFFSETS.get(m % 12, 0.0) * white_w

    span_left = max(kb_x, _midi_center_x(range_lo) - white_w * 0.45)
    span_right = min(kb_x + kb_w, _midi_center_x(range_hi) + white_w * 0.45)
    if span_right > span_left:
        ctx.set_source_rgba(BRASS_GOLD[0], BRASS_GOLD[1], BRASS_GOLD[2], 0.85)
        ctx.rectangle(span_left, kb_y + felt_h - 2.5, span_right - span_left, 2.5)
        ctx.fill()

    # 1. Draw all 52 white keys
    white_radius = min(3.5, white_w * 0.15)
    for idx, midi in enumerate(white_midis):
        kx = kb_x + idx * white_w
        note = active_by_midi.get(midi)
        is_struck = note is not None and not note.sustained_by_pedal
        is_sustained = note is not None and note.sustained_by_pedal
        in_range = range_lo <= midi <= range_hi

        _rounded_bottom_rect(ctx, kx + 0.35, keys_y, white_w - 0.7, keys_h, white_radius)

        if is_struck and note is not None:
            light_rgb, dark_rgb, _border_rgb, _bg_rgb = _voice_palette(getattr(note, "voice", "V1"))
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + keys_h)
            grad.add_color_stop_rgb(0.0, *dark_rgb)
            grad.add_color_stop_rgb(0.25, *light_rgb)
            grad.add_color_stop_rgb(1.0, *dark_rgb)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.08, 0.10, 0.15)
            ctx.set_line_width(0.9)
            ctx.stroke()
        else:
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + keys_h)
            if is_sustained:
                grad.add_color_stop_rgb(0.0, 0.87, 0.98, 0.96)
                grad.add_color_stop_rgb(0.92, 0.80, 0.96, 0.93)
                grad.add_color_stop_rgb(1.0, 0.70, 0.90, 0.87)
            elif in_range:
                grad.add_color_stop_rgb(0.0, 0.95, 0.93, 0.88)
                grad.add_color_stop_rgb(0.08, 0.99, 0.98, 0.94)
                grad.add_color_stop_rgb(0.92, 0.92, 0.90, 0.84)
                grad.add_color_stop_rgb(1.0, 0.82, 0.79, 0.72)
            else:
                grad.add_color_stop_rgb(0.0, 0.42, 0.44, 0.48)
                grad.add_color_stop_rgb(0.08, 0.48, 0.50, 0.54)
                grad.add_color_stop_rgb(0.92, 0.40, 0.42, 0.46)
                grad.add_color_stop_rgb(1.0, 0.34, 0.36, 0.40)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.12, 0.14, 0.19)
            ctx.set_line_width(0.8)
            ctx.stroke()

            if is_sustained:
                _rounded_bottom_rect(
                    ctx,
                    kx + 1.5,
                    keys_y + 1.0,
                    white_w - 3.0,
                    keys_h - 2.2,
                    max(1.5, white_radius - 1.0),
                )
                ctx.set_source_rgba(SUSTAIN_TEAL[0], SUSTAIN_TEAL[1], SUSTAIN_TEAL[2], 0.38)
                ctx.set_line_width(3.2)
                ctx.stroke_preserve()
                ctx.set_source_rgb(*SUSTAIN_TEAL)
                ctx.set_line_width(1.4)
                ctx.stroke()

        # Middle C (C4, MIDI 60) marker
        if midi == 60:
            marker_cy = keys_y + keys_h - (28.0 if note is not None else 12.0)
            ctx.save()
            ctx.arc(kx + white_w * 0.5, marker_cy, min(3.2, white_w * 0.16), 0.0, 2.0 * math.pi)
            ctx.set_source_rgb(0.96, 0.62, 0.04)
            ctx.fill()
            ctx.restore()
            if note is None and white_w >= 14.0:
                _draw_centered_text(
                    ctx,
                    "C4",
                    kx + white_w * 0.5,
                    keys_y + keys_h - 23.0,
                    max(7.5, min(9.5, white_w * 0.36)),
                    (0.45, 0.35, 0.18),
                    bold=True,
                )

        # Clean note-name label on active white key (no finger numbers)
        if note is not None:
            label_name = note.note_name or midi_to_note_name(midi)
            cx = kx + white_w * 0.5
            fg = (1.0, 1.0, 1.0) if is_struck else SUSTAIN_TEAL_DARK
            _draw_centered_text(
                ctx,
                label_name,
                cx,
                keys_y + keys_h - 12.0,
                max(7.2, min(9.8, white_w * 0.40)),
                fg,
                bold=True,
            )

        # Bottom octave reference labels along chassis bottom
        if midi == MIDI_MIN or midi % 12 == 0:
            lbl = midi_to_note_name(midi)
            lbl_color = (0.98, 0.75, 0.14) if midi == 60 else (0.58, 0.64, 0.74)
            _draw_centered_text(
                ctx,
                lbl,
                kx + white_w * 0.5,
                kb_y + kb_h + pad_bottom * 0.55,
                max(8.0, min(10.0, pad_bottom * 0.55)),
                lbl_color,
                bold=(midi == 60),
            )

    # 2. Draw all 36 black keys on top
    black_radius = min(2.6, black_w * 0.18)
    for midi in black_midis:
        left_white_idx = white_index[midi - 1]
        seam_x = kb_x + (left_white_idx + 1) * white_w
        offset = BLACK_KEY_OFFSETS.get(midi % 12, 0.0) * white_w
        bx = seam_x - black_w * 0.5 + offset

        note = active_by_midi.get(midi)
        is_struck = note is not None and not note.sustained_by_pedal
        is_sustained = note is not None and note.sustained_by_pedal
        in_range = range_lo <= midi <= range_hi

        _rounded_bottom_rect(ctx, bx, keys_y, black_w, black_h, black_radius)

        if is_struck and note is not None:
            light_rgb, dark_rgb, border, _bg_rgb = _voice_palette(getattr(note, "voice", "V1"))
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + black_h)
            grad.add_color_stop_rgb(0.0, *dark_rgb)
            grad.add_color_stop_rgb(0.75, *light_rgb)
            grad.add_color_stop_rgb(1.0, *dark_rgb)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(*border)
            ctx.set_line_width(1.1)
            ctx.stroke()
        else:
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + black_h)
            if is_sustained:
                grad.add_color_stop_rgb(0.0, 0.08, 0.20, 0.22)
                grad.add_color_stop_rgb(0.88, 0.10, 0.27, 0.29)
                grad.add_color_stop_rgb(1.0, 0.06, 0.16, 0.18)
            elif in_range:
                grad.add_color_stop_rgb(0.0, 0.17, 0.19, 0.24)
                grad.add_color_stop_rgb(0.85, 0.09, 0.10, 0.13)
                grad.add_color_stop_rgb(1.0, 0.04, 0.05, 0.07)
            else:
                grad.add_color_stop_rgb(0.0, 0.22, 0.24, 0.28)
                grad.add_color_stop_rgb(0.85, 0.16, 0.18, 0.21)
                grad.add_color_stop_rgb(1.0, 0.12, 0.13, 0.16)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.03, 0.04, 0.06)
            ctx.set_line_width(0.9)
            ctx.stroke()

            if is_sustained:
                _rounded_bottom_rect(
                    ctx,
                    bx + 1.0,
                    keys_y + 0.8,
                    black_w - 2.0,
                    black_h - 1.8,
                    max(1.2, black_radius - 0.5),
                )
                ctx.set_source_rgba(SUSTAIN_TEAL[0], SUSTAIN_TEAL[1], SUSTAIN_TEAL[2], 0.45)
                ctx.set_line_width(2.6)
                ctx.stroke_preserve()
                ctx.set_source_rgb(*SUSTAIN_TEAL)
                ctx.set_line_width(1.2)
                ctx.stroke()
            else:
                # Subtle specular bevel on unpressed black keys
                ctx.set_source_rgba(1.0, 1.0, 1.0, 0.10)
                ctx.set_line_width(0.8)
                ctx.move_to(bx + 2.0, keys_y + black_h - 4.0)
                ctx.line_to(bx + black_w - 2.0, keys_y + black_h - 4.0)
                ctx.stroke()

        # Clean note name ONLY on active black keys (no finger numbers)
        if note is not None:
            cx = bx + black_w * 0.5
            short_name = note.note_name or midi_to_note_name(midi)
            if len(short_name) > 2 and black_w < 17.0:
                short_name = short_name[:-1]
            fg = (1.0, 1.0, 1.0) if is_struck else (0.60, 0.96, 0.89)
            _draw_centered_text(
                ctx,
                short_name,
                cx,
                keys_y + black_h - 11.0,
                max(6.8, min(8.6, black_w * 0.55)),
                fg,
                bold=True,
            )


def render_piano_to_surface(
    snapshot: Optional[PianoStateSnapshot],
    width: int = 1280,
    height: int = 280,
) -> cairo.ImageSurface:
    """Render an 88-key piano snapshot onto an offscreen Cairo ARGB32 surface."""
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    render_piano(ctx, float(width), float(height), snapshot)
    surface.flush()
    return surface


class PianoCanvas(Gtk.DrawingArea):
    """GTK4 DrawingArea displaying the live 88-key piano state."""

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
