"""Studio-grade Live Cairo Composition Scroll widget and renderer."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from piano_demo.models import PianoStateSnapshot, ScrollNote
from piano_demo.piano_canvas import (
    BG_COLOR,
    CHASSIS_BORDER,
    CHASSIS_COLOR,
    DEFAULT_BRASS_INSTRUMENT_ID,
    V1_BORDER,
    V1_DARK,
    V1_LIGHT,
    V2_BORDER,
    V2_DARK,
    V2_LIGHT,
    _draw_centered_text,
    _draw_subdivision_grid_pill,
    _draw_voice_polyphony_pill,
    _normalize_voice,
    _rounded_rect,
    _voice_counts_from_snapshot,
    _voice_palette,
    format_style_label,
    get_brass_instrument_spec,
)

CYAN_PLAYHEAD = (0.220, 0.902, 0.980)
CYAN_GLOW = (0.133, 0.827, 0.933)
HEADER_BG = (0.047, 0.059, 0.086)


def _ticks_per_bar_and_beat(time_signature: Optional[str]) -> Tuple[int, int]:
    """Return `(ticks_per_bar, ticks_per_beat)` at 16th-note resolution."""
    ts = (time_signature or "4/4").strip()
    if "/" not in ts:
        return 16, 4
    try:
        num_str, den_str = ts.split("/", 1)
        num = max(1, int(num_str.strip()))
        den = max(1, int(den_str.strip()))
    except (TypeError, ValueError):
        return 16, 4

    ticks_per_unit = max(1, 16 // den) if 16 % den == 0 else max(1, round(16.0 / den))
    ticks_per_bar = max(4, num * ticks_per_unit)

    if den == 8 and num in (6, 9, 12):
        ticks_per_beat = 6
    elif den == 8:
        ticks_per_beat = 2
    elif den == 2:
        ticks_per_beat = 8
    else:
        ticks_per_beat = 4
    return ticks_per_bar, max(1, ticks_per_beat)


def _extract_recent_abc_snippet(abc_score: Optional[str]) -> str:
    """Extract a compact recent-bars snippet showing latest [V:1] / [V:2] from ABC 2.1 score."""
    raw = (abc_score or "").strip()
    if not raw:
        return ""

    v1_chunks: List[str] = []
    v2_chunks: List[str] = []
    active_voice: Optional[str] = None

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith(("X:", "T:", "C:", "M:", "L:", "Q:", "K:")):
            continue
        if line.startswith("V:1"):
            active_voice = "V1"
            continue
        if line.startswith("V:2"):
            active_voice = "V2"
            continue
        if line.startswith("[V:1]"):
            active_voice = "V1"
            content = line[len("[V:1]") :].strip()
            if content:
                v1_chunks.append(content)
            continue
        if line.startswith("[V:2]"):
            active_voice = "V2"
            content = line[len("[V:2]") :].strip()
            if content:
                v2_chunks.append(content)
            continue
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            continue

        if active_voice == "V2":
            v2_chunks.append(line)
        else:
            v1_chunks.append(line)

    def _tail_bars(chunks: List[str], max_bars: int = 2) -> str:
        joined = " ".join(chunks).strip()
        if not joined:
            return ""
        bars = [b.strip() for b in joined.split("|") if b.strip()]
        if not bars:
            return joined
        return " | ".join(bars[-max_bars:])

    v1_tail = _tail_bars(v1_chunks)
    v2_tail = _tail_bars(v2_chunks)
    parts: List[str] = []
    if v1_tail:
        parts.append(f"[V:1] {v1_tail}")
    if v2_tail:
        parts.append(f"[V:2] {v2_tail}")
    return "   ".join(parts)


def _truncate_text_to_width(ctx: cairo.Context, text: str, max_width: float) -> str:
    """Truncate text cleanly with an ellipsis so it fits inside `max_width`."""
    if max_width <= 12.0 or not text:
        return ""
    if ctx.text_extents(text).width <= max_width:
        return text
    ellipsis = "..."
    if ctx.text_extents(ellipsis).width > max_width:
        return ""
    lo = 0
    hi = len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = f"{text[:mid].rstrip()}{ellipsis}"
        if ctx.text_extents(candidate).width <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return f"{text[:lo].rstrip()}{ellipsis}" if lo > 0 else ""


def _draw_left_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    cy: float,
    font_size: float,
    color: Tuple[float, float, float, float] | Tuple[float, float, float],
    bold: bool = False,
) -> None:
    """Draw left-aligned text vertically centered at `cy`."""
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


def _midi_to_lane_y(
    midi: int,
    voice: str,
    v1_top: float,
    v1_bot: float,
    v2_top: float,
    v2_bot: float,
    instrument_id: Optional[str] = None,
) -> float:
    """Map MIDI pitch to vertical center inside the V1 or V2 lane for the active brass instrument."""
    spec = get_brass_instrument_spec(instrument_id)
    lo = float(spec.midi_min) - 1.0
    hi = float(spec.midi_max) + 1.0
    mid = (lo + hi) * 0.5
    if _normalize_voice(voice) == "V2":
        lo_midi, hi_midi = lo, max(lo + 12.0, mid + 4.0)
        clamped = max(lo_midi, min(hi_midi, float(midi)))
        norm = (clamped - lo_midi) / (hi_midi - lo_midi)
        return v2_bot - norm * (v2_bot - v2_top)
    lo_midi, hi_midi = min(hi - 12.0, mid - 4.0), hi
    clamped = max(lo_midi, min(hi_midi, float(midi)))
    norm = (clamped - lo_midi) / (hi_midi - lo_midi)
    return v1_bot - norm * (v1_bot - v1_top)


def _draw_scroll_header(
    ctx: cairo.Context,
    width: float,
    header_h: float,
    snapshot: PianoStateSnapshot,
) -> None:
    """Render the ~28px top bar: badge + live ABC snippet, 16TH pips, V1/V2 voice pills."""
    ctx.set_source_rgb(*HEADER_BG)
    ctx.rectangle(0.0, 0.0, width, header_h)
    ctx.fill()

    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.move_to(0.0, header_h - 0.5)
    ctx.line_to(width, header_h - 0.5)
    ctx.stroke()

    cy = header_h * 0.5
    pill_h = min(22.0, max(17.0, header_h - 6.0))

    # Left badge: BRASS SCROLL
    badge_text = "BRASS SCROLL"
    badge_font = 8.8
    ctx.save()
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(badge_font)
    badge_ext = ctx.text_extents(badge_text)
    ctx.restore()

    badge_x = 10.0
    badge_w = badge_ext.width + 14.0
    badge_y = cy - pill_h / 2.0
    _rounded_rect(ctx, badge_x, badge_y, badge_w, pill_h, 4.5)
    ctx.set_source_rgb(0.09, 0.14, 0.22)
    ctx.fill_preserve()
    ctx.set_source_rgba(CYAN_GLOW[0], CYAN_GLOW[1], CYAN_GLOW[2], 0.55)
    ctx.set_line_width(1.0)
    ctx.stroke()
    _draw_centered_text(
        ctx,
        badge_text,
        badge_x + badge_w / 2.0,
        cy,
        badge_font,
        (0.86, 0.94, 1.0),
        bold=True,
    )

    left_cursor = badge_x + badge_w + 10.0

    # Right side: V2 and V1 pills (`V1 N/4 · <style>`, `V2 N/4 · <style>`)
    v1_count, v1_max, v2_count, v2_max = _voice_counts_from_snapshot(snapshot)
    v1_style = format_style_label(getattr(snapshot, "v1_style", "idle"), compact=True)
    v2_style = format_style_label(getattr(snapshot, "v2_style", "idle"), compact=True)

    right_x = width - 10.0
    right_x = _draw_voice_polyphony_pill(
        ctx=ctx,
        right_x=right_x,
        min_left_x=left_cursor + 20.0,
        cy=cy,
        pill_h=pill_h,
        voice="V2",
        active_count=v2_count,
        max_notes=v2_max,
        style_text=v2_style,
    )
    pills_left_edge = _draw_voice_polyphony_pill(
        ctx=ctx,
        right_x=right_x,
        min_left_x=left_cursor + 20.0,
        cy=cy,
        pill_h=pill_h,
        voice="V1",
        active_count=v1_count,
        max_notes=v1_max,
        style_text=v1_style,
    )

    # Center: 16TH [1][e][&][a] subdivision pulse pips around horizontal center
    sub_half_w = 80.0
    center_x = width * 0.5
    sub_left = max(left_cursor + 8.0, center_x - sub_half_w)
    sub_right = min(pills_left_edge - 8.0, center_x + sub_half_w)
    if sub_right - sub_left < 120.0 and pills_left_edge - left_cursor >= 130.0:
        sub_right = pills_left_edge - 6.0
        sub_left = max(left_cursor + 6.0, sub_right - 160.0)

    _draw_subdivision_grid_pill(
        ctx=ctx,
        left_edge=sub_left,
        right_edge=sub_right,
        cy=cy,
        pill_h=pill_h,
        snapshot=snapshot,
    )

    # Live ABC snippet in space between badge and center 16TH pill
    abc_avail_w = sub_left - left_cursor - 10.0
    if abc_avail_w > 48.0:
        abc_snippet = _extract_recent_abc_snippet(getattr(snapshot, "abc_score", ""))
        display_abc = abc_snippet or "ABC: waiting for bars..."
        abc_color = (0.76, 0.85, 0.96) if abc_snippet else (0.45, 0.52, 0.62)
        ctx.save()
        ctx.select_font_face("Monospace", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(9.2)
        clipped = _truncate_text_to_width(ctx, display_abc, abc_avail_w)
        if clipped:
            ext = ctx.text_extents(clipped)
            ctx.set_source_rgb(*abc_color)
            ctx.move_to(left_cursor, cy - (ext.height / 2.0 + ext.y_bearing))
            ctx.show_text(clipped)
        ctx.restore()


def _draw_rolled_wave(
    ctx: cairo.Context,
    x: float,
    y: float,
    h: float,
    color: Tuple[float, float, float],
) -> None:
    """Draw a subtle vertical arpeggio wave accent on rolled notes."""
    ctx.save()
    ctx.set_source_rgba(color[0], color[1], color[2], 0.92)
    ctx.set_line_width(1.25)
    wx = max(x - 3.0, 2.0)
    steps = 4
    step_h = h / float(steps)
    ctx.move_to(wx, y + 1.0)
    for idx in range(steps):
        mid_y = y + (idx + 0.5) * step_h
        end_y = y + (idx + 1.0) * step_h
        dx = -2.0 if idx % 2 == 0 else 2.0
        ctx.curve_to(wx + dx, mid_y, wx - dx, mid_y, wx, end_y - (0.5 if idx == steps - 1 else 0.0))
    ctx.stroke()
    ctx.restore()


def _draw_scroll_note(
    ctx: cairo.Context,
    note: ScrollNote,
    x: float,
    y: float,
    w: float,
    h: float,
    playhead_tick: float,
    timeline_right: float,
) -> None:
    """Render a single ScrollNote bar (past, active, or upcoming buffered)."""
    start_t = float(note.start_tick)
    dur_t = max(0.25, float(note.duration_ticks))
    end_t = start_t + dur_t

    voice = _normalize_voice(getattr(note, "voice", "V1"))
    light_rgb, dark_rgb, border_rgb, _bg_rgb = _voice_palette(voice)

    is_active = start_t <= playhead_tick < end_t
    is_past = end_t <= playhead_tick
    is_future = start_t > playhead_tick

    if is_active:
        # Soft outer glow halo
        _rounded_rect(ctx, x - 1.5, y - 1.5, w + 3.0, h + 3.0, 4.0)
        ctx.set_source_rgba(light_rgb[0], light_rgb[1], light_rgb[2], 0.28)
        ctx.fill()

        _rounded_rect(ctx, x, y, w, h, 3.0)
        grad = cairo.LinearGradient(0.0, y, 0.0, y + h)
        grad.add_color_stop_rgb(0.0, *light_rgb)
        grad.add_color_stop_rgb(1.0, *dark_rgb)
        ctx.set_source(grad)
        ctx.fill_preserve()
        ctx.set_source_rgb(*border_rgb)
        ctx.set_line_width(1.25)
        ctx.stroke()
        text_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    elif is_past:
        _rounded_rect(ctx, x, y, w, h, 2.8)
        ctx.set_source_rgba(dark_rgb[0], dark_rgb[1], dark_rgb[2], 0.44)
        ctx.fill_preserve()
        ctx.set_source_rgba(light_rgb[0], light_rgb[1], light_rgb[2], 0.48)
        ctx.set_line_width(0.85)
        ctx.stroke()
        text_color = (0.88, 0.92, 0.97, 0.72)
    else:
        # Upcoming pre-buffered lookahead bar: translucent fill + crisp outline
        _rounded_rect(ctx, x, y, w, h, 2.8)
        ctx.set_source_rgba(light_rgb[0], light_rgb[1], light_rgb[2], 0.22)
        ctx.fill_preserve()
        ctx.set_source_rgba(light_rgb[0], light_rgb[1], light_rgb[2], 0.85)
        ctx.set_line_width(1.05)
        ctx.stroke()
        text_color = (border_rgb[0], border_rgb[1], border_rgb[2], 0.92)

    if getattr(note, "rolled", False):
        _draw_rolled_wave(ctx, x, y, h, border_rgb if is_active else light_rgb)

    label = (getattr(note, "note_name", "") or "").strip()
    if label:
        font_sz = max(7.0, min(9.2, h - 2.0))
        ctx.save()
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(font_sz)
        ext = ctx.text_extents(label)
        ctx.restore()
        cy = y + h * 0.5
        if w >= ext.width + 6.0:
            _draw_left_text(ctx, label, x + 3.5, cy, font_sz, text_color, bold=True)
        elif w >= 10.0 and x + w + ext.width + 5.0 < timeline_right and is_future:
            # Draw small pitch label cleanly right beside short upcoming bars when room allows
            _draw_left_text(
                ctx,
                label,
                x + w + 3.0,
                cy,
                max(6.8, font_sz - 0.5),
                (text_color[0], text_color[1], text_color[2], 0.72),
                bold=False,
            )


def render_composition_scroll(
    ctx: cairo.Context,
    width: float,
    height: float,
    snapshot: Optional[PianoStateSnapshot] = None,
) -> None:
    """Render the live two-lane horizontal composition scroll widget."""
    if width <= 0 or height <= 0:
        return

    if snapshot is None:
        snapshot = PianoStateSnapshot(status="idle")

    # Background
    ctx.set_source_rgb(*BG_COLOR)
    ctx.rectangle(0.0, 0.0, width, height)
    ctx.fill()

    header_h = min(30.0, max(24.0, height * 0.19))
    _draw_scroll_header(ctx, width, header_h, snapshot)

    pad_x = 10.0
    gutter_w = 34.0
    timeline_x = pad_x + gutter_w
    timeline_y = header_h + 4.0
    timeline_w = max(80.0, width - timeline_x - pad_x)
    timeline_h = max(44.0, height - timeline_y - 6.0)
    timeline_right = timeline_x + timeline_w
    timeline_bot = timeline_y + timeline_h

    # Outer timeline & gutter chassis
    _rounded_rect(ctx, pad_x, timeline_y, width - 2.0 * pad_x, timeline_h, 5.0)
    ctx.set_source_rgb(*CHASSIS_COLOR)
    ctx.fill_preserve()
    ctx.set_source_rgb(*CHASSIS_BORDER)
    ctx.set_line_width(1.0)
    ctx.stroke()

    # Gutter divider
    ctx.set_source_rgb(0.14, 0.18, 0.25)
    ctx.set_line_width(1.0)
    ctx.move_to(timeline_x, timeline_y)
    ctx.line_to(timeline_x, timeline_bot)
    ctx.stroke()

    # Two lanes (V1 Upper, V2 Lower) separated at grand-staff divider mid_y
    top_bar_lbl_h = 13.0
    content_top = timeline_y + top_bar_lbl_h
    content_h = max(24.0, timeline_bot - content_top - 3.0)
    mid_y = content_top + content_h * 0.5

    v1_top = content_top + 4.0
    v1_bot = max(v1_top + 10.0, mid_y - 5.0)
    v2_top = mid_y + 5.0
    v2_bot = max(v2_top + 10.0, timeline_bot - 5.0)

    # Subtle lane tinting
    ctx.set_source_rgba(V1_LIGHT[0], V1_LIGHT[1], V1_LIGHT[2], 0.03)
    ctx.rectangle(timeline_x, content_top, timeline_w, mid_y - content_top)
    ctx.fill()
    ctx.set_source_rgba(V2_LIGHT[0], V2_LIGHT[1], V2_LIGHT[2], 0.03)
    ctx.rectangle(timeline_x, mid_y, timeline_w, timeline_bot - mid_y)
    ctx.fill()

    # Pitch gutter labels & subtle horizontal guides tailored to the active brass instrument
    instrument_id = getattr(snapshot, "instrument", DEFAULT_BRASS_INSTRUMENT_ID)
    inst_spec = get_brass_instrument_spec(instrument_id)
    mid_midi = (inst_spec.midi_min + inst_spec.midi_max) // 2
    from piano_demo.models import midi_to_note_name

    mid_note = midi_to_note_name(mid_midi)
    octave_guides = [
        (inst_spec.note_max, _midi_to_lane_y(inst_spec.midi_max, "V1", v1_top, v1_bot, v2_top, v2_bot, instrument_id), False),
        (mid_note, mid_y, True),
        (inst_spec.note_min, _midi_to_lane_y(inst_spec.midi_min, "V2", v1_top, v1_bot, v2_top, v2_bot, instrument_id), False),
    ]
    for lbl, gy, is_divider in octave_guides:
        if is_divider:
            ctx.set_source_rgba(0.32, 0.39, 0.52, 0.72)
            ctx.set_line_width(1.1)
        else:
            ctx.set_source_rgba(0.18, 0.22, 0.30, 0.55)
            ctx.set_line_width(0.7)
        ctx.move_to(timeline_x, gy)
        ctx.line_to(timeline_right, gy)
        ctx.stroke()

        lbl_color = (0.98, 0.75, 0.14) if is_divider else (0.50, 0.57, 0.68)
        _draw_centered_text(
            ctx,
            lbl,
            pad_x + gutter_w * 0.5,
            gy,
            8.0,
            lbl_color,
            bold=is_divider,
        )

    # Subtle V1 / V2 corner tags inside timeline
    _draw_left_text(ctx, "V1", timeline_x + 4.0, v1_top + 3.0, 7.5, (V1_LIGHT[0], V1_LIGHT[1], V1_LIGHT[2], 0.45), bold=True)
    _draw_left_text(ctx, "V2", timeline_x + 4.0, v2_bot - 3.0, 7.5, (V2_LIGHT[0], V2_LIGHT[1], V2_LIGHT[2], 0.45), bold=True)

    # Compute horizontal scroll window anchored at ~62% width
    ticks_per_bar, ticks_per_beat = _ticks_per_bar_and_beat(getattr(snapshot, "time_signature", "4/4"))
    playhead_tick = float(getattr(snapshot, "playhead_tick", 0) or 0)
    visible_ticks = max(48.0, float(ticks_per_bar) * 3.5)
    anchor_ticks = visible_ticks * 0.62
    left_tick = 0.0 if playhead_tick <= anchor_ticks else (playhead_tick - anchor_ticks)
    right_tick = left_tick + visible_ticks

    def _tick_to_x(tick: float) -> float:
        return timeline_x + ((tick - left_tick) / visible_ticks) * timeline_w

    playhead_x = max(timeline_x, min(timeline_right, _tick_to_x(playhead_tick)))

    # Clip timeline internals
    ctx.save()
    ctx.rectangle(timeline_x, timeline_y, timeline_w, timeline_h)
    ctx.clip()

    # "BUFFERED" zone shading to the right of playhead
    buf_w = timeline_right - playhead_x
    if buf_w > 4.0:
        ctx.set_source_rgba(0.08, 0.22, 0.34, 0.17)
        ctx.rectangle(playhead_x, timeline_y, buf_w, timeline_h)
        ctx.fill()
        if buf_w >= 58.0:
            _draw_left_text(
                ctx,
                "BUFFERED",
                timeline_right - 52.0,
                timeline_y + 7.5,
                7.6,
                (0.42, 0.80, 0.94, 0.72),
                bold=True,
            )

    # Measure barlines (M1, M2, M3, ...) & beat gridlines
    first_tick = max(0, int(math.floor(left_tick)))
    last_tick = int(math.ceil(right_tick))
    for tick in range(first_tick, last_tick + 1):
        gx = _tick_to_x(float(tick))
        if tick % ticks_per_bar == 0:
            measure_num = (tick // ticks_per_bar) + 1
            ctx.set_source_rgba(0.30, 0.37, 0.49, 0.85)
            ctx.set_line_width(1.1)
            ctx.move_to(gx, timeline_y)
            ctx.line_to(gx, timeline_bot)
            ctx.stroke()
            _draw_left_text(
                ctx,
                f"M{measure_num}",
                gx + 3.0,
                timeline_y + 7.5,
                8.2,
                (0.68, 0.75, 0.86),
                bold=True,
            )
        elif tick % ticks_per_beat == 0:
            ctx.set_source_rgba(0.18, 0.22, 0.31, 0.50)
            ctx.set_line_width(0.75)
            ctx.move_to(gx, content_top)
            ctx.line_to(gx, timeline_bot)
            ctx.stroke()

    # Draw ScrollNote bars
    scroll_notes = list(getattr(snapshot, "scroll_notes", []) or [])
    lane_h = min(v1_bot - v1_top, v2_bot - v2_top)
    bar_h = max(6.5, min(9.2, lane_h * 0.20))

    if scroll_notes:
        for sn in scroll_notes:
            start_t = float(sn.start_tick)
            dur_t = max(0.25, float(sn.duration_ticks))
            end_t = start_t + dur_t
            if end_t < left_tick or start_t > right_tick:
                continue

            nx = _tick_to_x(start_t) + 0.5
            nw = max(3.0, (dur_t / visible_ticks) * timeline_w - 1.0)
            voice = _normalize_voice(getattr(sn, "voice", "V1"))
            center_y = _midi_to_lane_y(
                int(sn.midi),
                voice,
                v1_top,
                v1_bot,
                v2_top,
                v2_bot,
                instrument_id,
            )

            if voice == "V2":
                ny = max(v2_top, min(v2_bot - bar_h, center_y - bar_h * 0.5))
            else:
                ny = max(v1_top, min(v1_bot - bar_h, center_y - bar_h * 0.5))

            _draw_scroll_note(ctx, sn, nx, ny, nw, bar_h, playhead_tick, timeline_right)
    else:
        _draw_centered_text(
            ctx,
            "Press Start to begin real-time composition...",
            timeline_x + timeline_w * 0.5,
            mid_y,
            11.0,
            (0.62, 0.68, 0.78),
            bold=False,
        )

    # Glowing cyan playhead line + cap
    ctx.set_source_rgba(CYAN_GLOW[0], CYAN_GLOW[1], CYAN_GLOW[2], 0.24)
    ctx.set_line_width(6.0)
    ctx.move_to(playhead_x, timeline_y)
    ctx.line_to(playhead_x, timeline_bot)
    ctx.stroke()

    ctx.set_source_rgb(*CYAN_PLAYHEAD)
    ctx.set_line_width(2.0)
    ctx.move_to(playhead_x, timeline_y)
    ctx.line_to(playhead_x, timeline_bot)
    ctx.stroke()

    # Small playhead cap triangle
    ctx.move_to(playhead_x - 4.5, timeline_y)
    ctx.line_to(playhead_x + 4.5, timeline_y)
    ctx.line_to(playhead_x, timeline_y + 6.0)
    ctx.close_path()
    ctx.set_source_rgb(*CYAN_PLAYHEAD)
    ctx.fill()

    ctx.restore()


def render_composition_scroll_to_surface(
    snapshot: Optional[PianoStateSnapshot],
    width: int = 1280,
    height: int = 160,
) -> cairo.ImageSurface:
    """Render a composition scroll snapshot onto an offscreen Cairo ARGB32 surface."""
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    render_composition_scroll(ctx, float(width), float(height), snapshot)
    surface.flush()
    return surface


class CompositionScrollCanvas(Gtk.DrawingArea):
    """GTK4 DrawingArea displaying the live scrolling two-voice composition timeline."""

    def __init__(self, snapshot: Optional[PianoStateSnapshot] = None) -> None:
        super().__init__()
        self._snapshot: PianoStateSnapshot = snapshot or PianoStateSnapshot(status="idle")
        self.set_hexpand(True)
        self.set_vexpand(False)
        self.set_content_height(155)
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
        render_composition_scroll(ctx, float(width), float(height), self._snapshot)
