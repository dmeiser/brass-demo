#!/usr/bin/python3
"""CLI and GTK4 application entrypoint for the Real-Time Brass Composition Studio."""

from __future__ import annotations

import argparse
from dataclasses import fields as dataclass_fields
import os
from pathlib import Path
import sys
from typing import Any, List, Optional

from brass_demo.abc_notation import render_abc_score
from brass_demo.audio import BrassAudioSynth
from brass_demo.config import load_config
from brass_demo.decision_client import SystemOneDecisionClient
from brass_demo.decision_tree import BrassDecisionEngine
from brass_demo.models import (
    ActiveNote,
    DecisionTraceEntry,
    BrassStateSnapshot,
    ScrollNote,
    midi_to_note_name,
)
try:
    from brass_demo.models import (
        BRASS_STYLE_OPTIONS,
        DEFAULT_STYLE_ID,
        normalize_style_id,
    )
except ImportError:  # pragma: no cover - pre-merge fallback
    from dataclasses import dataclass as _dc

    @_dc(frozen=True)
    class _FallbackStyleSpec:
        id: str
        display_name: str

    DEFAULT_STYLE_ID = "random"
    BRASS_STYLE_OPTIONS = (
        _FallbackStyleSpec("random", "Random"),
        _FallbackStyleSpec("big_band", "Big band"),
        _FallbackStyleSpec("brass_fanfare", "Brass fanfare"),
        _FallbackStyleSpec("classical_lyrical", "Classical lyrical"),
        _FallbackStyleSpec("romantic_expressive", "Romantic expressive"),
        _FallbackStyleSpec("jazz_solo", "Jazz solo"),
        _FallbackStyleSpec("minimalist_pulse", "Minimalist pulse"),
    )
    _FALLBACK_STYLE_IDS = {s.id for s in BRASS_STYLE_OPTIONS}

    def normalize_style_id(value: Optional[str]) -> str:
        raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        if not raw:
            return DEFAULT_STYLE_ID
        if raw in _FALLBACK_STYLE_IDS:
            return raw
        raise ValueError(f"Unknown brass style: {value!r}")

from brass_demo.brass_canvas import (
    DEFAULT_BRASS_INSTRUMENT_ID,
    get_brass_instrument_spec,
    normalize_brass_instrument_id,
)


SYSTEM_PYTHON = "/usr/bin/python3"


def _maybe_reexec_system_python() -> None:
    """Re-exec with /usr/bin/python3 when a non-system Python lacks gi or cairo."""
    if (
        os.path.realpath(sys.executable) != os.path.realpath(SYSTEM_PYTHON)
        and os.path.exists(SYSTEM_PYTHON)
        and os.environ.get("BRASS_DEMO_REEXEC") != "1"
    ):
        env = os.environ.copy()
        env["BRASS_DEMO_REEXEC"] = "1"
        os.execve(SYSTEM_PYTHON, [SYSTEM_PYTHON, str(Path(__file__).resolve()), *sys.argv[1:]], env)


def _make_dataclass_compat(cls: Any, **kwargs: Any) -> Any:
    """Construct a dataclass instance, setting any forward-contract attrs safely."""
    supported = {f.name for f in dataclass_fields(cls)}
    filtered = {k: v for k, v in kwargs.items() if k in supported}
    inst = cls(**filtered)
    for k, v in kwargs.items():
        if k not in supported:
            setattr(inst, k, v)
    return inst


def build_sample_preview_snapshot(
    instrument: Optional[str] = None,
) -> BrassStateSnapshot:
    """Create a monophonic solo brass composition + scroll snapshot for preview rendering."""
    spec = get_brass_instrument_spec(instrument or DEFAULT_BRASS_INSTRUMENT_ID)
    # Use idiomatic Bb major concert pitch anchored on each instrument's comfortable Bb
    base_by_inst = {"tuba": 34, "euphonium": 46, "trumpet": 58}
    base_midi = base_by_inst.get(
        spec.id,
        max(spec.midi_min + 4, min(spec.midi_max - 7, (spec.midi_min + spec.midi_max) // 2)),
    )
    # Flat-spelled note names for Bb major (Bb, C, D, Eb, F, G, A)
    bb_flat_names = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

    def _spell_bb(midi_val: int) -> str:
        return f"{bb_flat_names[midi_val % 12]}{(midi_val // 12) - 1}"

    # Two 4/4 bars (16 ticks each) with a 2-tick breath rest at the end of each bar
    phrase_events: list[tuple[int, int, str]] = [
        # (semitone_offset, duration_ticks, articulation) -- M1: 4+2+2+4+2 = 14 ticks + 2 breath rest
        (0, 4, "tenuto"),
        (4, 2, "legato"),
        (7, 2, "legato"),
        (5, 4, "tenuto"),
        (4, 2, "legato"),
        (-1, 2, "rest"),  # breath rest ticks 14..15
        # M2: 2+2+4+4+2 = 14 ticks + 2 breath rest
        (2, 2, "legato"),
        (0, 2, "legato"),
        (4, 4, "tenuto"),
        (7, 4, "marcato"),
        (5, 2, "legato"),
        (-1, 2, "rest"),  # breath rest ticks 30..31
    ]

    scroll_notes: List[ScrollNote] = []
    abc_ticks: list[dict[str, Any]] = []
    tick = 0
    for off, dur, artic in phrase_events:
        if artic == "rest":
            for _ in range(dur):
                abc_ticks.append({"measure": (tick // 16) + 1, "v1_notes": []})
                tick += 1
            continue
        midi_val = max(spec.midi_min, min(spec.midi_max, base_midi + off))
        n_name = _spell_bb(midi_val)
        scroll_notes.append(
            ScrollNote(
                start_tick=tick,
                duration_ticks=dur,
                midi=midi_val,
                note_name=n_name,
                voice="V1",
                measure=(tick // 16) + 1,
                articulation=artic,
            )
        )
        abc_ticks.append(
            {
                "measure": (tick // 16) + 1,
                "v1_notes": [
                    {
                        "midi": midi_val,
                        "note_name": n_name,
                        "duration_beats": float(dur) * 0.25,
                        "articulation": artic,
                    }
                ],
            }
        )
        for _ in range(dur - 1):
            tick += 1
            abc_ticks.append({"measure": (tick // 16) + 1, "v1_notes": []})
        tick += 1

    playhead_tick = 18
    active_sn = next(
        (sn for sn in scroll_notes if sn.start_tick <= playhead_tick < sn.start_tick + sn.duration_ticks),
        scroll_notes[0],
    )
    notes = [
        ActiveNote(
            midi=active_sn.midi,
            note_name=active_sn.note_name,
            voice="V1",
            duration_beats=float(active_sn.duration_ticks) * 0.25,
            remaining_beats=max(0.25, float(active_sn.start_tick + active_sn.duration_ticks - playhead_tick) * 0.25),
            velocity=88,
            articulation=active_sn.articulation,
        )
    ]

    abc_result = render_abc_score(
        header={
            "title": f"Solo {spec.display_name} Etude",
            "instrument": spec.id,
            "key_signature": "Bb major",
            "time_signature": "4/4",
            "bpm": 100,
            "v1_clef": spec.default_clef,
            "opening_dynamic": "mp",
        },
        ticks=abc_ticks,
    )
    abc_score = str(abc_result.get("abc") or "")

    return _make_dataclass_compat(
        BrassStateSnapshot,
        status="playing",
        instrument=spec.id,
        key_signature="Bb major",
        time_signature="4/4",
        bpm=100,
        measure=2,
        beat=1.5,
        subdivision_index=2,
        subdivision_label="1&",
        playhead_tick=playhead_tick,
        active_notes=notes,
        scroll_notes=scroll_notes,
        abc_score=abc_score,
        v1_active_count=1,
        v1_max_notes=1,
        v1_clef=spec.default_clef,
        v1_style="single_note",
        beats_since_last_breath=0.5,
        air_remaining=0.88,
        queued_events=14,
        prebuffer_target=8,
        current_stage="Playback",
        superposition_score=0.93,
    )


def render_preview_png(
    output_path: Path | str,
    width: int = 1280,
    height: int = 440,
    instrument: Optional[str] = None,
) -> Path:
    """Render combined Live Brass Composition Scroll (top) and Brass Instrument Panel (bottom) PNG to disk."""
    import cairo
    from brass_demo.composition_scroll import render_composition_scroll
    from brass_demo.brass_canvas import render_brass

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = build_sample_preview_snapshot(instrument=instrument)

    scroll_h = max(1, round(height * (160.0 / 440.0)))
    brass_h = max(1, height - scroll_h)

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    render_composition_scroll(ctx, float(width), float(scroll_h), snap)
    ctx.save()
    ctx.translate(0.0, float(scroll_h))
    render_brass(ctx, float(width), float(brass_h), snap)
    ctx.restore()
    surface.flush()
    surface.write_to_png(str(out))
    return out


def run_headless(
    config_path: Optional[str],
    max_steps: int,
    export_abc_path: Optional[str] = None,
    instrument: Optional[str] = None,
    style: Optional[str] = None,
) -> int:
    """Run the decision tree synchronously in headless terminal mode."""
    cfg = load_config(config_path)
    if instrument:
        norm_inst = normalize_brass_instrument_id(instrument)
        if hasattr(cfg, "instrument"):
            cfg.instrument = norm_inst
    if style:
        norm_style = normalize_style_id(style)
        if hasattr(cfg, "style"):
            cfg.style = norm_style
    client = SystemOneDecisionClient(cfg)
    audio = BrassAudioSynth(enabled=False)

    def _on_decision(entry: DecisionTraceEntry) -> None:
        probs = ", ".join(
            f"{k}={v:.2f}"
            for k, v in sorted(entry.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
        )
        print(
            f"[Decision #{entry.step_id} | {entry.stage}] "
            f"{entry.question} -> {entry.choice} ({entry.confidence * 100:.0f}%)"
            + (f" [{probs}]" if probs else "")
        )

    last_buffer_progress: Optional[tuple[int, int]] = None

    def _on_state(snap: BrassStateSnapshot) -> None:
        nonlocal last_buffer_progress
        v1_clef = str(getattr(snap, "v1_clef", "Bass") or "Bass")
        raw_queued = getattr(snap, "queued_events", 0)
        queued = 0 if raw_queued is None else int(raw_queued)
        raw_target = getattr(snap, "prebuffer_target", 8)
        target = 8 if raw_target is None else int(raw_target)

        if snap.status == "buffering":
            progress = (queued, target)
            if progress != last_buffer_progress:
                last_buffer_progress = progress
                print(
                    f"[Buffering {queued}/{target} | "
                    f"Clef={v1_clef} | Queue={queued}]"
                )
        elif snap.status == "playing":
            last_buffer_progress = None
            v1_style = str(getattr(snap, "v1_style", "idle") or "idle")
            sub_label = str(getattr(snap, "subdivision_label", "") or "").strip()
            pos_str = f"M{snap.measure} {sub_label}" if sub_label else f"M{snap.measure} B{snap.beat:.1f}"
            raw_score = getattr(snap, "superposition_score", 0.0)
            score = 0.0 if raw_score is None else float(raw_score)
            fit_str = f" | Fit={score:.0%}" if score > 0.0 else ""
            raw_tension = getattr(snap, "unresolved_tension_beats", 0)
            tension = 0 if raw_tension is None else int(raw_tension)
            tension_str = f" | Tension={tension}b" if tension > 0 else ""
            raw_retries = getattr(snap, "superposition_retries", 0)
            retries = 0 if raw_retries is None else int(raw_retries)
            retries_str = f" | Retries={retries}" if retries > 0 else ""
            active_str = ", ".join(n.note_name for n in snap.active_notes) or "(rest)"
            bpm_str = f"{snap.bpm} BPM" if (snap.bpm or 0) > 0 else "—"
            print(
                f"[State {pos_str} | {snap.key_signature} "
                f"{snap.time_signature} @ {bpm_str} | "
                f"Clef={v1_clef} | Queue={queued} | "
                f"Solo={v1_style}{fit_str}{tension_str}{retries_str}] {active_str}"
            )
        elif snap.status == "error":
            last_buffer_progress = None
            print(f"[Error] {snap.error_message}", file=sys.stderr)
        else:
            last_buffer_progress = None

    engine = BrassDecisionEngine(
        client=client,
        audio=audio,
        config=cfg,
        on_state=_on_state,
        on_decision=_on_decision,
    )
    final_snap = engine.run_sync(max_steps=max_steps)
    print(f"[Done] Final status={final_snap.status} measure={final_snap.measure}")
    if hasattr(engine, "get_abc_score"):
        abc_score = str(engine.get_abc_score() or "")
        print(f"--- ABC Score ---\n{abc_score}")
        if export_abc_path:
            out_abc = Path(export_abc_path)
            out_abc.parent.mkdir(parents=True, exist_ok=True)
            text_out = abc_score if abc_score.endswith("\n") else f"{abc_score}\n"
            out_abc.write_text(text_out, encoding="utf-8")
            print(f"Exported ABC score to {out_abc}")
    return 1 if final_snap.status == "error" else 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-Time Brass Composition Studio")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to alternate .config JSON file.",
    )
    parser.add_argument(
        "--instrument",
        type=str,
        choices=("tuba", "euphonium", "trumpet"),
        default=None,
        help="Select brass instrument: tuba (default), euphonium, or trumpet.",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=tuple(spec.id for spec in BRASS_STYLE_OPTIONS),
        default=None,
        help="Select musical style: random (default), big_band, brass_fanfare, classical_lyrical, romantic_expressive, jazz_solo, or minimalist_pulse.",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=None,
        help="Run BrassDecisionEngine.run_sync(max_steps=N) in terminal without GUI (N 16th-note ticks; e.g. 8 ticks = 2 full beats).",
    )
    parser.add_argument(
        "--render-preview",
        type=str,
        default=None,
        help="Render a combined Brass Composition Scroll + Instrument Panel PNG to the given path and exit.",
    )
    parser.add_argument(
        "--export-abc",
        type=str,
        default=None,
        help="Write the generated ABC 2.1 score to the given file path (used with --headless-steps).",
    )
    return parser.parse_args(argv)


def _is_gui_dep_missing(exc: ModuleNotFoundError) -> bool:
    top_pkg = (exc.name or "").split(".", 1)[0]
    return top_pkg in {"gi", "cairo"}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.render_preview:
        try:
            out = render_preview_png(args.render_preview, instrument=args.instrument)
        except ModuleNotFoundError as exc:
            if _is_gui_dep_missing(exc):
                _maybe_reexec_system_python()
            raise
        print(f"Rendered preview PNG to {out}")
        return 0

    if args.headless_steps is not None:
        return run_headless(
            args.config,
            args.headless_steps,
            export_abc_path=args.export_abc,
            instrument=args.instrument,
            style=args.style,
        )

    try:
        from brass_demo.ui import BrassDemoApp
    except ModuleNotFoundError as exc:
        if _is_gui_dep_missing(exc):
            _maybe_reexec_system_python()
        raise

    app = BrassDemoApp(config_path=args.config, instrument=args.instrument, style=args.style)
    return int(app.run(None))


if __name__ == "__main__":
    raise SystemExit(main())
