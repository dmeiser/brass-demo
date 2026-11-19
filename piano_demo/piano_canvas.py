"""Pure Cairo 88-key piano keyboard renderer and GTK4 DrawingArea widget."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from piano_demo.models import (
    ActiveNote,
    MIDI_MAX,
    MIDI_MIN,
    PedalState,
    PianoStateSnapshot,
    is_black_key,
    midi_to_note_name,
)

# Studio color palette (RGB tuples in 0..1)
BG_COLOR = (0.067, 0.082, 0.114)
CHASSIS_COLOR = (0.043, 0.051, 0.075)
CHASSIS_BORDER = (0.153, 0.188, 0.263)
FELT_DARK = (0.35, 0.05, 0.07)
FELT_MAIN = (0.62, 0.11, 0.14)
FELT_HIGHLIGHT = (0.85, 0.22, 0.24)

LH_LIGHT = (0.376, 0.647, 0.980)   # #60a5fa
LH_DARK = (0.145, 0.388, 0.922)    # #2563eb
LH_BORDER = (0.576, 0.773, 0.992)  # #93c5fd

RH_LIGHT = (0.984, 0.573, 0.235)   # #fb923c (warm amber/coral)
RH_DARK = (0.918, 0.345, 0.047)    # #ea580c
RH_BORDER = (0.996, 0.843, 0.667)  # #fed7aa

SUSTAIN_TEAL = (0.176, 0.831, 0.749)      # #2dd4bf
SUSTAIN_TEAL_DARK = (0.059, 0.463, 0.431) # #0f766e
SOFT_VIOLET = (0.506, 0.549, 0.973)       # #818cf8

BLACK_KEY_OFFSETS = {
    1: -0.08,  # C#
    3: 0.08,   # D#
    6: -0.10,  # F#
    8: 0.0,    # G#
    10: 0.10,  # A#
}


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


def _draw_top_hud(
    ctx: cairo.Context,
    width: float,
    header_h: float,
    snapshot: PianoStateSnapshot,
) -> None:
    """Render hand color legend, LH/RH free-finger counters, and pedal indicators."""
    cy = header_h * 0.52
    font_sz = max(9.5, min(12.0, header_h * 0.34))

    # Left side: Hand + Pedal color legend
    x = 14.0
    legend_items = [
        (LH_LIGHT, False, "Left Hand (LH)"),
        (RH_LIGHT, False, "Right Hand (RH)"),
        (SUSTAIN_TEAL, True, "Pedal Sustain"),
    ]
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(font_sz)
    for color, is_outline, label in legend_items:
        swatch_sz = 10.0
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
        x += swatch_sz + 6.0
        ext = ctx.text_extents(label)
        ctx.set_source_rgb(0.80, 0.84, 0.90)
        ctx.move_to(x, cy - (ext.height / 2.0 + ext.y_bearing))
        ctx.show_text(label)
        x += ext.width + 16.0
    ctx.restore()

    # Right side: Pedal badges + LH/RH free-finger indicators
    pedals = snapshot.pedals or PedalState()
    pill_h = min(22.0, header_h - 8.0)
    pill_y = cy - pill_h / 2.0
    right_x = width - 14.0

    badges = [
        (
            f"SUSTAIN {'ON' if pedals.sustain else 'OFF'}",
            pedals.sustain,
            SUSTAIN_TEAL,
            (0.05, 0.25, 0.24),
        ),
        (
            f"SOFT {'ON' if pedals.soft else 'OFF'}",
            pedals.soft,
            SOFT_VIOLET,
            (0.14, 0.16, 0.32),
        ),
        (
            f"RH: {snapshot.rh_free_fingers}/5",
            True,
            RH_LIGHT,
            (0.24, 0.13, 0.07),
        ),
        (
            f"LH: {snapshot.lh_free_fingers}/5",
            True,
            LH_LIGHT,
            (0.08, 0.15, 0.28),
        ),
    ]

    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(max(9.0, font_sz - 0.5))
    for text, is_active, accent, active_bg in badges:
        ext = ctx.text_extents(text)
        pill_w = ext.width + 16.0
        right_x -= pill_w
        if right_x < x + 8.0:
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
            max(9.0, font_sz - 0.5),
            txt_color,
            bold=True,
        )
        right_x -= 8.0
    ctx.restore()


def render_piano(
    ctx: cairo.Context,
    width: float,
    height: float,
    snapshot: Optional[PianoStateSnapshot] = None,
) -> None:
    """Render a full 88-key piano (A0..C8), active hands, finger numbers, and pedals."""
    if width <= 0 or height <= 0:
        return

    if snapshot is None:
        snapshot = PianoStateSnapshot(status="idle")

    # Background
    ctx.set_source_rgb(*BG_COLOR)
    ctx.rectangle(0.0, 0.0, width, height)
    ctx.fill()

    header_h = min(40.0, max(28.0, height * 0.15))
    _draw_top_hud(ctx, width, header_h, snapshot)

    pad_x = 12.0
    pad_bottom = max(16.0, min(22.0, height * 0.08))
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

    # 1. Draw all 52 white keys
    white_radius = min(3.5, white_w * 0.15)
    for idx, midi in enumerate(white_midis):
        kx = kb_x + idx * white_w
        note = active_by_midi.get(midi)
        is_struck = note is not None and not note.sustained_by_pedal
        is_sustained = note is not None and note.sustained_by_pedal

        _rounded_bottom_rect(ctx, kx + 0.35, keys_y, white_w - 0.7, keys_h, white_radius)

        if is_struck and note is not None:
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + keys_h)
            if note.hand == "LH":
                grad.add_color_stop_rgb(0.0, *LH_DARK)
                grad.add_color_stop_rgb(0.25, *LH_LIGHT)
                grad.add_color_stop_rgb(1.0, *LH_DARK)
            else:
                grad.add_color_stop_rgb(0.0, *RH_DARK)
                grad.add_color_stop_rgb(0.25, *RH_LIGHT)
                grad.add_color_stop_rgb(1.0, *RH_DARK)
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
            else:
                grad.add_color_stop_rgb(0.0, 0.93, 0.92, 0.89)
                grad.add_color_stop_rgb(0.08, 0.98, 0.975, 0.95)
                grad.add_color_stop_rgb(0.92, 0.91, 0.90, 0.86)
                grad.add_color_stop_rgb(1.0, 0.80, 0.78, 0.74)
            ctx.set_source(grad)
            ctx.fill_preserve()
            ctx.set_source_rgb(0.12, 0.14, 0.19)
            ctx.set_line_width(0.8)
            ctx.stroke()

            if is_sustained:
                # Subtle teal glow outline for pedal-sustained keys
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
            marker_cy = keys_y + keys_h - (36.0 if note is not None else 12.0)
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

        # Active label (finger number + note name) on white key
        if note is not None:
            label_name = note.note_name or midi_to_note_name(midi)
            cx = kx + white_w * 0.5
            fg = (1.0, 1.0, 1.0) if is_struck else SUSTAIN_TEAL_DARK
            if is_struck:
                _draw_centered_text(
                    ctx,
                    str(note.finger),
                    cx,
                    keys_y + keys_h - 22.0,
                    max(9.0, min(13.0, white_w * 0.54)),
                    fg,
                    bold=True,
                )
                _draw_centered_text(
                    ctx,
                    label_name,
                    cx,
                    keys_y + keys_h - 9.0,
                    max(7.0, min(9.0, white_w * 0.36)),
                    (0.95, 0.97, 1.0),
                    bold=False,
                )
            else:
                _draw_centered_text(
                    ctx,
                    label_name,
                    cx,
                    keys_y + keys_h - 10.0,
                    max(7.0, min(9.0, white_w * 0.35)),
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

        _rounded_bottom_rect(ctx, bx, keys_y, black_w, black_h, black_radius)

        if is_struck and note is not None:
            grad = cairo.LinearGradient(0.0, keys_y, 0.0, keys_y + black_h)
            if note.hand == "LH":
                grad.add_color_stop_rgb(0.0, *LH_DARK)
                grad.add_color_stop_rgb(0.75, *LH_LIGHT)
                grad.add_color_stop_rgb(1.0, *LH_DARK)
                border = LH_BORDER
            else:
                grad.add_color_stop_rgb(0.0, *RH_DARK)
                grad.add_color_stop_rgb(0.75, *RH_LIGHT)
                grad.add_color_stop_rgb(1.0, *RH_DARK)
                border = RH_BORDER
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
            else:
                grad.add_color_stop_rgb(0.0, 0.17, 0.19, 0.24)
                grad.add_color_stop_rgb(0.85, 0.09, 0.10, 0.13)
                grad.add_color_stop_rgb(1.0, 0.04, 0.05, 0.07)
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

        # Labels on active black keys
        if note is not None:
            cx = bx + black_w * 0.5
            short_name = (note.note_name or midi_to_note_name(midi))
            if len(short_name) > 2 and black_w < 17.0:
                short_name = short_name[:-1]
            if is_struck:
                _draw_centered_text(
                    ctx,
                    str(note.finger),
                    cx,
                    keys_y + black_h - 11.0,
                    max(8.0, min(11.0, black_w * 0.65)),
                    (1.0, 1.0, 1.0),
                    bold=True,
                )
                _draw_centered_text(
                    ctx,
                    short_name,
                    cx,
                    keys_y + black_h - 23.0,
                    max(6.5, min(8.2, black_w * 0.52)),
                    (0.95, 0.97, 1.0),
                    bold=False,
                )
            else:
                _draw_centered_text(
                    ctx,
                    short_name,
                    cx,
                    keys_y + black_h - 11.0,
                    max(6.5, min(8.2, black_w * 0.52)),
                    (0.60, 0.96, 0.89),
                    bold=True,
                )


def render_piano_to_surface(
    snapshot: PianoStateSnapshot,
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
        self.set_content_height(270)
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
