#!/usr/bin/python3
"""CLI and GTK4 application entrypoint for the Real-Time Brass Composition Studio."""

from __future__ import annotations

import argparse
from dataclasses import fields as dataclass_fields
import os
from pathlib import Path
import sys
from typing import Any, List, Optional

from piano_demo.audio import PianoAudioSynth
from piano_demo.config import load_config
from piano_demo.decision_client import SystemOneDecisionClient
from piano_demo.decision_tree import PianoDecisionEngine
from piano_demo.models import (
    ActiveNote,
    DecisionTraceEntry,
    MAX_NOTES_PER_VOICE,
    PedalState,
    PianoStateSnapshot,
    ScrollNote,
)

from piano_demo.piano_canvas import (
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
        and os.environ.get("PIANO_DEMO_REEXEC") != "1"
    ):
        env = os.environ.copy()
        env["PIANO_DEMO_REEXEC"] = "1"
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
) -> PianoStateSnapshot:
    """Create a rich two-voice brass composition + scroll snapshot for preview rendering."""
    spec = get_brass_instrument_spec(instrument or DEFAULT_BRASS_INSTRUMENT_ID)
    notes = [
        ActiveNote(
            midi=36,
            note_name="C2",
            voice="V2",
            duration_beats=2.0,
            remaining_beats=0.5,
            velocity=72,
            articulation="legato",
            sustained_by_pedal=True,
        ),
        ActiveNote(
            midi=41,
            note_name="F2",
            voice="V2",
            duration_beats=1.0,
            remaining_beats=1.0,
            velocity=84,
            articulation="legato",
            onset_offset_sec=0.0,
        ),
        ActiveNote(
            midi=45,
            note_name="A2",
            voice="V2",
            duration_beats=1.0,
            remaining_beats=1.0,
            velocity=82,
            articulation="legato",
            onset_offset_sec=0.035,
        ),
        ActiveNote(
            midi=48,
            note_name="C3",
            voice="V2",
            duration_beats=1.0,
            remaining_beats=1.0,
            velocity=80,
            articulation="legato",
            onset_offset_sec=0.070,
        ),
        ActiveNote(
            midi=53,
            note_name="F3",
            voice="V1",
            duration_beats=1.0,
            remaining_beats=1.0,
            velocity=90,
            articulation="tenuto",
            onset_offset_sec=0.0,
        ),
        ActiveNote(
            midi=57,
            note_name="A3",
            voice="V1",
            duration_beats=0.5,
            remaining_beats=0.5,
            velocity=88,
            articulation="legato",
            onset_offset_sec=0.0,
        ),
        ActiveNote(
            midi=60,
            note_name="C4",
            voice="V1",
            duration_beats=0.5,
            remaining_beats=0.5,
            velocity=94,
            articulation="accent",
            onset_offset_sec=0.0,
        ),
        ActiveNote(
            midi=65,
            note_name="F4",
            voice="V1",
            duration_beats=0.25,
            remaining_beats=0.25,
            velocity=96,
            articulation="staccato",
            onset_offset_sec=0.0,
        ),
    ]

    scroll_notes = [
        # Measure 1 (past)
        ScrollNote(start_tick=0, duration_ticks=8, midi=45, note_name="A2", voice="V2", measure=1),
        ScrollNote(start_tick=0, duration_ticks=8, midi=52, note_name="E3", voice="V2", measure=1),
        ScrollNote(start_tick=0, duration_ticks=4, midi=69, note_name="A4", voice="V1", measure=1),
        ScrollNote(start_tick=4, duration_ticks=4, midi=72, note_name="C5", voice="V1", measure=1),
        ScrollNote(start_tick=8, duration_ticks=8, midi=40, note_name="E2", voice="V2", measure=1),
        ScrollNote(start_tick=8, duration_ticks=4, midi=71, note_name="B4", voice="V1", measure=1),
        ScrollNote(start_tick=12, duration_ticks=4, midi=68, note_name="G#4", voice="V1", measure=1),
        # Measure 2 (active at playhead_tick=18 + upcoming buffered)
        ScrollNote(start_tick=16, duration_ticks=4, midi=45, note_name="A2", voice="V2", measure=2, rolled=True),
        ScrollNote(start_tick=16, duration_ticks=4, midi=52, note_name="E3", voice="V2", measure=2, rolled=True),
        ScrollNote(start_tick=16, duration_ticks=4, midi=57, note_name="A3", voice="V2", measure=2, rolled=True),
        ScrollNote(start_tick=16, duration_ticks=4, midi=64, note_name="E4", voice="V1", measure=2),
        ScrollNote(start_tick=16, duration_ticks=4, midi=72, note_name="C5", voice="V1", measure=2),
        ScrollNote(start_tick=16, duration_ticks=4, midi=76, note_name="E5", voice="V1", measure=2),
        # Upcoming lookahead buffered notes (start_tick > 18)
        ScrollNote(start_tick=20, duration_ticks=4, midi=74, note_name="D5", voice="V1", measure=2),
        ScrollNote(start_tick=24, duration_ticks=8, midi=50, note_name="D3", voice="V2", measure=2),
        ScrollNote(start_tick=24, duration_ticks=4, midi=72, note_name="C5", voice="V1", measure=2),
        ScrollNote(start_tick=28, duration_ticks=4, midi=69, note_name="A4", voice="V1", measure=2),
        # Measure 3 (buffered)
        ScrollNote(start_tick=32, duration_ticks=8, midi=40, note_name="E2", voice="V2", measure=3),
        ScrollNote(start_tick=32, duration_ticks=8, midi=56, note_name="G#3", voice="V2", measure=3),
        ScrollNote(start_tick=32, duration_ticks=6, midi=71, note_name="B4", voice="V1", measure=3),
        ScrollNote(start_tick=38, duration_ticks=2, midi=69, note_name="A4", voice="V1", measure=3),
    ]

    abc_score = (
        "X:1\n"
        "T:Preview Etude in A Minor\n"
        "M:4/4\n"
        "L:1/16\n"
        "Q:1/4=100\n"
        "K:Am\n"
        "V:1 clef=treble name=\"V1\"\n"
        "V:2 clef=bass name=\"V2\"\n"
        "[V:1] A4 c4 B4 ^G4 | [E4c4e4] d4 c4 A4 |\n"
        "[V:2] [A,,8E,8] [E,,8B,,8] | [A,,4E,4A,4] z4 D,8 |\n"
    )

    return _make_dataclass_compat(
        PianoStateSnapshot,
        status="playing",
        instrument=spec.id,
        key_signature="A minor",
        time_signature="4/4",
        bpm=100,
        measure=2,
        beat=1.5,
        subdivision_index=2,
        subdivision_label="1&",
        playhead_tick=18,
        active_notes=notes,
        scroll_notes=scroll_notes,
        abc_score=abc_score,
        pedals=PedalState(sustain=True, soft=False),
        v1_active_count=4,
        v2_active_count=4,
        v1_max_notes=MAX_NOTES_PER_VOICE,
        v2_max_notes=MAX_NOTES_PER_VOICE,
        v1_clef=spec.default_clef,
        v2_clef=spec.default_clef,
        v1_style="chord_block",
        v2_style="chord_roll",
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
    """Render combined Live Composition Scroll (top) and Brass Range Keyboard (bottom) PNG to disk."""
    import cairo
    from piano_demo.composition_scroll import render_composition_scroll
    from piano_demo.piano_canvas import render_piano

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = build_sample_preview_snapshot(instrument=instrument)

    scroll_h = max(1, round(height * (160.0 / 440.0)))
    piano_h = max(1, height - scroll_h)

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    render_composition_scroll(ctx, float(width), float(scroll_h), snap)
    ctx.save()
    ctx.translate(0.0, float(scroll_h))
    render_piano(ctx, float(width), float(piano_h), snap)
    ctx.restore()
    surface.flush()
    surface.write_to_png(str(out))
    return out


def run_headless(
    config_path: Optional[str],
    max_steps: int,
    export_abc_path: Optional[str] = None,
    instrument: Optional[str] = None,
) -> int:
    """Run the decision tree synchronously in headless terminal mode."""
    cfg = load_config(config_path)
    if instrument:
        norm_inst = normalize_brass_instrument_id(instrument)
        if hasattr(cfg, "instrument"):
            cfg.instrument = norm_inst
    client = SystemOneDecisionClient(cfg)
    audio = PianoAudioSynth(enabled=False)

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

    def _on_state(snap: PianoStateSnapshot) -> None:
        nonlocal last_buffer_progress
        v1_clef = str(getattr(snap, "v1_clef", "Treble") or "Treble")
        v2_clef = str(getattr(snap, "v2_clef", "Bass") or "Bass")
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
                    f"Clefs=V1:{v1_clef}/V2:{v2_clef} | Queue={queued}]"
                )
        elif snap.status == "playing":
            last_buffer_progress = None
            v1_style = str(getattr(snap, "v1_style", "idle") or "idle")
            v2_style = str(getattr(snap, "v2_style", "idle") or "idle")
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
            chord = ", ".join(
                f"{n.note_name}({getattr(n, 'voice', 'V1')})"
                + ("*" if n.sustained_by_pedal else "")
                for n in snap.active_notes
            ) or "(rest)"
            bpm_str = f"{snap.bpm} BPM" if (snap.bpm or 0) > 0 else "—"
            print(
                f"[State {pos_str} | {snap.key_signature} "
                f"{snap.time_signature} @ {bpm_str} | "
                f"Clefs=V1:{v1_clef}/V2:{v2_clef} | Queue={queued} | "
                f"V1={v1_style} V2={v2_style}{fit_str}{tension_str}{retries_str} | "
                f"Sustain={'ON' if snap.pedals.sustain else 'OFF'} "
                f"Soft={'ON' if snap.pedals.soft else 'OFF'}] {chord}"
            )
        elif snap.status == "error":
            last_buffer_progress = None
            print(f"[Error] {snap.error_message}", file=sys.stderr)
        else:
            last_buffer_progress = None

    engine = PianoDecisionEngine(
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
        choices=("tuba", "baritone_euphonium", "trumpet"),
        default=None,
        help="Select brass instrument: tuba (default), baritone_euphonium, or trumpet.",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=None,
        help="Run PianoDecisionEngine.run_sync(max_steps=N) in terminal without GUI (N 16th-note ticks; e.g. 8 ticks = 2 full beats).",
    )
    parser.add_argument(
        "--render-preview",
        type=str,
        default=None,
        help="Render a combined Brass Composition Scroll + Range Keyboard PNG to the given path and exit.",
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
        )

    try:
        from piano_demo.ui import PianoDemoApp
    except ModuleNotFoundError as exc:
        if _is_gui_dep_missing(exc):
            _maybe_reexec_system_python()
        raise

    app = PianoDemoApp(config_path=args.config)
    return int(app.run(None))


if __name__ == "__main__":
    raise SystemExit(main())
