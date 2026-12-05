"""Unit tests for Composition Scroll, Cairo brass instrument rendering, GTK4 UI controller, and CLI preview."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cairo
import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, Gio, GLib, Gtk

import main as main_mod
from main import build_sample_preview_snapshot, render_preview_png
from brass_demo.composition_scroll import (
    CompositionScrollCanvas,
    _extract_recent_abc_snippet,
    _ticks_per_bar_and_beat,
    _trim_monophonic_scroll_notes,
    compute_scroll_barlines,
    render_composition_scroll,
    render_composition_scroll_to_surface,
)
from brass_demo.config import AppConfig
from brass_demo.models import (
    ActiveNote,
    DecisionTraceEntry,
    BrassStateSnapshot,
    ScrollNote,
)
import brass_demo.brass_canvas as brass_canvas_mod
from brass_demo.brass_canvas import (
    BrassCanvas,
    format_brass_pitch_label,
    format_style_label,
    render_brass,
    render_brass_to_surface,
)
from brass_demo.ui import (
    FLOWCHART_STAGES,
    BrassDemoWindow,
    BrassUIController,
    compute_button_states,
    format_clefs_text,
    format_position_text,
    format_probabilities,
    format_queue_text,
    format_stage_detail_text,
    format_voices_style_text,
    match_flowchart_stage,
    status_display_text,
)


class _MockEngine:
    def __init__(self) -> None:
        self.running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.instrument = "tuba"
        self.set_instrument_calls: list[str] = []
        self.style = "random"
        self.set_style_calls: list[str] = []

    def start(self) -> None:
        self.start_calls += 1
        self.running = True

    def stop(self) -> None:
        self.stop_calls += 1
        self.running = False

    def is_running(self) -> bool:
        return self.running

    def set_instrument(self, instrument: str) -> None:
        self.instrument = instrument
        self.set_instrument_calls.append(instrument)

    def set_style(self, style: str) -> None:
        self.style = style
        self.set_style_calls.append(style)


class _MockAudio:
    def __init__(self) -> None:
        self.enabled = True
        self.stop_all_calls = 0
        self.close_calls = 0
        self.set_enabled_calls: list[bool] = []
        self.instrument = "tuba"
        self.set_instrument_calls: list[str] = []

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.set_enabled_calls.append(enabled)

    def set_instrument(self, instrument: str) -> None:
        self.instrument = instrument
        self.set_instrument_calls.append(instrument)

    def stop_all(self) -> None:
        self.stop_all_calls += 1

    def close(self) -> None:
        self.close_calls += 1


class TestCompositionScrollRendering(unittest.TestCase):
    def test_idle_and_populated_scroll_render_distinct_valid_pngs(self) -> None:
        idle_snap = BrassStateSnapshot(status="idle")
        active_snap = build_sample_preview_snapshot()

        idle_surf = render_composition_scroll_to_surface(idle_snap, width=1280, height=160)
        active_surf = render_composition_scroll_to_surface(active_snap, width=1280, height=160)

        idle_bytes = bytes(idle_surf.get_data())
        active_bytes = bytes(active_surf.get_data())
        self.assertGreater(len(idle_bytes), 0)
        self.assertEqual(len(idle_bytes), len(active_bytes))
        self.assertNotEqual(idle_bytes, active_bytes)
        self.assertGreater(len(set(active_bytes)), 10)

        with tempfile.TemporaryDirectory() as tmpdir:
            idle_png = Path(tmpdir) / "scroll_idle.png"
            active_png = Path(tmpdir) / "scroll_active.png"
            idle_surf.write_to_png(str(idle_png))
            active_surf.write_to_png(str(active_png))
            for path in (idle_png, active_png):
                raw = path.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 3000)

    def test_playhead_movement_and_scrolling_render_distinctly(self) -> None:
        snap_early = build_sample_preview_snapshot()
        snap_early.playhead_tick = 4

        snap_mid = build_sample_preview_snapshot()
        snap_mid.playhead_tick = 18

        snap_scrolled = build_sample_preview_snapshot()
        snap_scrolled.playhead_tick = 42

        bytes_early = bytes(render_composition_scroll_to_surface(snap_early).get_data())
        bytes_mid = bytes(render_composition_scroll_to_surface(snap_mid).get_data())
        bytes_scrolled = bytes(render_composition_scroll_to_surface(snap_scrolled).get_data())

        self.assertNotEqual(bytes_early, bytes_mid)
        self.assertNotEqual(bytes_mid, bytes_scrolled)
        self.assertNotEqual(bytes_early, bytes_scrolled)

    def test_scroll_handles_none_and_zero_dimensions(self) -> None:
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640, 160)
        ctx = cairo.Context(surf)
        render_composition_scroll(ctx, 0.0, 0.0, None)
        render_composition_scroll(ctx, 640.0, 160.0, None)
        surf.flush()
        self.assertGreater(len(set(bytes(surf.get_data()))), 5)

    def test_scroll_helpers_for_meters_and_abc_snippet(self) -> None:
        self.assertEqual(_ticks_per_bar_and_beat("4/4"), (16, 4))
        self.assertEqual(_ticks_per_bar_and_beat("3/4"), (12, 4))
        self.assertEqual(_ticks_per_bar_and_beat("6/8"), (12, 6))
        self.assertEqual(_ticks_per_bar_and_beat("2/4"), (8, 4))

        abc = (
            "X:1\nT:Etude\nM:3/4\nL:1/16\nK:G\n"
            "V:1 clef=treble name=\"Solo\"\n"
            "[V:1] G4 B4 d4 | e4 d4 B4 | g8 d4 |\n"
        )
        snippet = _extract_recent_abc_snippet(abc)
        self.assertIn("[V:1]", snippet)
        self.assertNotIn("[V:2]", snippet)
        self.assertIn("g8 d4", snippet)
        self.assertEqual(_extract_recent_abc_snippet(""), "")

    def test_scroll_renders_past_active_and_future_notes_across_meters(self) -> None:
        for meter in ("4/4", "3/4", "6/8", "2/4"):
            snap = BrassStateSnapshot(
                status="playing",
                time_signature=meter,
                playhead_tick=10,
                subdivision_index=2,
                v1_active_count=1,
                v1_style="single_note",
                abc_score="[V:1] C4 E4 | G4 c4 |\n",
                scroll_notes=[
                    ScrollNote(start_tick=0, duration_ticks=4, midi=36, note_name="C2", voice="V1", measure=1),
                    ScrollNote(start_tick=8, duration_ticks=4, midi=40, note_name="E2", voice="V1", measure=1),
                    ScrollNote(start_tick=14, duration_ticks=4, midi=43, note_name="G2", voice="V1", measure=2),
                ],
            )
            surf = render_composition_scroll_to_surface(snap, width=1024, height=155)
            self.assertGreater(len(set(bytes(surf.get_data()))), 10)

    def test_scroll_renders_32nd_notes_and_triplets_distinctly(self) -> None:
        snap_32nd = BrassStateSnapshot(
            status="playing",
            time_signature="4/4",
            playhead_tick=4,
            abc_score="[V:1] C/2 D/2 E/2 F/2 (3G2A2B2 |\n[V:2] C,8 |\n",
            scroll_notes=[
                ScrollNote(start_tick=0.0, duration_ticks=0.5, midi=60, note_name="C4", voice="V1", measure=1),
                ScrollNote(start_tick=0.5, duration_ticks=0.5, midi=62, note_name="D4", voice="V1", measure=1),
                ScrollNote(start_tick=4.0, duration_ticks=2.0 / 3.0, midi=67, note_name="G4", voice="V1", measure=1),
            ],
        )
        snap_quarter = BrassStateSnapshot(
            status="playing",
            time_signature="4/4",
            playhead_tick=4,
            abc_score="[V:1] C4 D4 |\n[V:2] C,8 |\n",
            scroll_notes=[
                ScrollNote(start_tick=0.0, duration_ticks=4.0, midi=60, note_name="C4", voice="V1", measure=1),
                ScrollNote(start_tick=4.0, duration_ticks=4.0, midi=67, note_name="G4", voice="V1", measure=1),
            ],
        )
        bytes_32nd = bytes(render_composition_scroll_to_surface(snap_32nd, width=1024, height=155).get_data())
        bytes_quarter = bytes(render_composition_scroll_to_surface(snap_quarter, width=1024, height=155).get_data())
        self.assertNotEqual(bytes_32nd, bytes_quarter)


class TestBrassCanvasRendering(unittest.TestCase):
    def test_idle_and_active_surfaces_export_valid_distinct_pngs(self) -> None:
        idle_snap = BrassStateSnapshot(status="idle")
        active_snap = BrassStateSnapshot(
            status="playing",
            key_signature="G major",
            time_signature="4/4",
            bpm=112,
            measure=3,
            beat=1.5,
            active_notes=[
                ActiveNote(
                    midi=41,
                    note_name="F2",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=92,
                    articulation="accent",
                ),
            ],
            v1_active_count=1,
            current_stage="Playback",
        )

        idle_surf = render_brass_to_surface(idle_snap, width=1280, height=280)
        active_surf = render_brass_to_surface(active_snap, width=1280, height=280)

        idle_bytes = bytes(idle_surf.get_data())
        active_bytes = bytes(active_surf.get_data())

        self.assertGreater(len(idle_bytes), 0)
        self.assertEqual(len(idle_bytes), len(active_bytes))
        self.assertNotEqual(idle_bytes, active_bytes)
        self.assertGreater(len(set(active_bytes)), 10)

        with tempfile.TemporaryDirectory() as tmpdir:
            idle_png = Path(tmpdir) / "idle.png"
            active_png = Path(tmpdir) / "active.png"
            idle_surf.write_to_png(str(idle_png))
            active_surf.write_to_png(str(active_png))

            for path in (idle_png, active_png):
                raw = path.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 5000)

    def test_render_brass_handles_none_and_zero_dimensions(self) -> None:
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640, 180)
        ctx = cairo.Context(surf)
        render_brass(ctx, 0.0, 0.0, None)
        render_brass(ctx, 640.0, 180.0, None)
        surf.flush()
        self.assertGreater(len(set(bytes(surf.get_data()))), 5)

    def test_main_render_preview_png_combines_scroll_and_brass(self) -> None:
        snap = build_sample_preview_snapshot()
        self.assertEqual(snap.status, "playing")
        self.assertEqual(snap.beat, 1.5)
        self.assertEqual(snap.playhead_tick, 18)
        self.assertEqual(snap.subdivision_index, 2)
        self.assertEqual(snap.subdivision_label, "1&")
        self.assertEqual(len(snap.active_notes), 1)
        self.assertGreaterEqual(len(snap.scroll_notes), 10)
        self.assertIn("[V:1]", snap.abc_score)
        self.assertNotIn("[V:2]", snap.abc_score)
        self.assertEqual(snap.v1_style, "single_note")
        self.assertEqual(snap.v1_max_notes, 1)
        for n in snap.active_notes:
            self.assertEqual(n.voice, "V1")
            self.assertFalse(hasattr(n, "finger"))
            self.assertFalse(hasattr(n, "hand"))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "preview.png"
            out = render_preview_png(out_path)
            self.assertTrue(out.exists())
            raw = out.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(raw), 8000)

            loaded = cairo.ImageSurface.create_from_png(str(out))
            self.assertEqual(loaded.get_width(), 1280)
            self.assertEqual(loaded.get_height(), 440)

            cli_out = Path(tmpdir) / "cli_preview.png"
            rc = main_mod.main(["--render-preview", str(cli_out)])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.exists())
            self.assertTrue(cli_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_solo_status_pill_and_style_labels_render_distinctly(self) -> None:
        self.assertEqual(format_style_label("single_note"), "Melody")
        self.assertEqual(format_style_label("single_note", compact=True), "Note")
        self.assertEqual(format_style_label("holding", compact=True), "Hold")
        self.assertEqual(format_style_label("rest", compact=True), "Rest")
        self.assertEqual(format_style_label("idle", compact=True), "Idle")

        snap_a = build_sample_preview_snapshot()
        snap_b = BrassStateSnapshot(
            status="playing",
            active_notes=[
                ActiveNote(
                    midi=48,
                    note_name="C3",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=80,
                    articulation="legato",
                )
            ],
            v1_active_count=1,
            v1_style="single_note",
        )

        surf_a = render_brass_to_surface(snap_a, width=1280, height=280)
        surf_b = render_brass_to_surface(snap_b, width=1280, height=280)
        surf_narrow = render_brass_to_surface(snap_a, width=800, height=225)

        self.assertNotEqual(bytes(surf_a.get_data()), bytes(surf_b.get_data()))
        self.assertGreater(len(set(bytes(surf_narrow.get_data()))), 10)

    def test_subdivision_hud_renders_distinctly_across_indices(self) -> None:
        snap_0 = build_sample_preview_snapshot()
        snap_0.subdivision_index = 0
        snap_0.subdivision_label = "1"

        snap_2 = build_sample_preview_snapshot()
        snap_2.subdivision_index = 2
        snap_2.subdivision_label = "1&"

        for width in (1100, 1280, 1400):
            scroll_0 = render_composition_scroll_to_surface(snap_0, width=width, height=160)
            scroll_2 = render_composition_scroll_to_surface(snap_2, width=width, height=160)
            self.assertNotEqual(
                bytes(scroll_0.get_data()),
                bytes(scroll_2.get_data()),
                f"Scroll HUD subdivision pip 0 vs 2 must differ visually at width={width}",
            )

    def test_reexec_helper_and_missing_dep_check(self) -> None:
        self.assertTrue(main_mod._is_gui_dep_missing(ModuleNotFoundError("No module named 'gi'", name="gi")))
        self.assertTrue(main_mod._is_gui_dep_missing(ModuleNotFoundError("No module named 'cairo'", name="cairo")))
        self.assertFalse(main_mod._is_gui_dep_missing(ModuleNotFoundError("No module named 'other'", name="other")))

        with (
            mock.patch.object(main_mod.sys, "executable", "/opt/venv/bin/python3"),
            mock.patch.object(main_mod.os.path, "exists", return_value=True),
            mock.patch.dict(main_mod.os.environ, {}, clear=False),
            mock.patch.object(main_mod.os, "execve") as mock_execve,
        ):
            main_mod.os.environ.pop("BRASS_DEMO_REEXEC", None)
            main_mod._maybe_reexec_system_python()
            mock_execve.assert_called_once()
            exec_path, exec_argv, exec_env = mock_execve.call_args[0]
            self.assertEqual(exec_path, "/usr/bin/python3")
            self.assertEqual(exec_argv[0], "/usr/bin/python3")
            self.assertEqual(exec_env["BRASS_DEMO_REEXEC"], "1")


class TestBrassUIController(unittest.TestCase):
    def _make_config(self) -> AppConfig:
        return AppConfig(
            provider="opencode",
            model="opencode/jev-1.13-free",
            api_model="jev-1.13-free",
            api_base_url="https://opencode.ai/inference/systemone/v1",
            api_key="",
            timeout_seconds=10.0,
            audio_enabled=True,
        )

    def test_helper_functions_and_composition_stages(self) -> None:
        self.assertEqual(status_display_text("thinking"), "Thinking...")
        self.assertEqual(status_display_text("buffering"), "Buffering...")
        self.assertEqual(status_display_text("buffering", 2, 8), "Buffering (2/8)")
        self.assertEqual(status_display_text("playing"), "Playing")
        self.assertEqual(format_clefs_text("Treble"), "Treble")
        self.assertEqual(format_clefs_text("Bass"), "Bass")
        self.assertEqual(format_position_text(1, 1.5, "1&"), "M1 · 1&")
        self.assertEqual(format_position_text(2, 3.0, "3a"), "M2 · 3a")
        self.assertEqual(format_position_text(1, 2.5, None), "M1 · B2.5")
        self.assertEqual(format_position_text(1, 2.5, ""), "M1 · B2.5")
        self.assertEqual(format_queue_text("buffering", 4, 8), "Buffer: 4/8")
        self.assertEqual(format_queue_text("playing", 8, 8), "Queue: 8t (2.0b)")
        self.assertEqual(format_queue_text("idle", 0, 8), "Queue: 0t (0.0b)")
        self.assertEqual(
            format_voices_style_text("single_note"),
            "Solo: Melody",
        )
        self.assertEqual(
            format_voices_style_text("holding"),
            "Solo: Hold",
        )
        self.assertEqual(
            format_stage_detail_text("Idle", "idle", 0.0),
            "Stage: Idle",
        )
        self.assertEqual(
            format_stage_detail_text("Playing", "single_note", 0.91),
            "Stage: Playing · Solo: Note · Fit: 91%",
        )
        self.assertEqual(
            format_stage_detail_text(
                "Playing",
                "single_note",
                0.91,
                unresolved_tension_beats=2,
                superposition_retries=1,
            ),
            "Stage: Playing · Solo: Note · Fit: 91% · Tension: 2b · Retries: 1",
        )
        snap_with_tension = BrassStateSnapshot(
            status="playing",
            current_stage="Super-Positioning",
            v1_style="single_note",
            superposition_score=0.85,
            unresolved_tension_beats=1,
            superposition_retries=2,
        )
        self.assertEqual(
            format_stage_detail_text(snap_with_tension),
            "Stage: Super-Positioning · Solo: Note · Fit: 85% · Tension: 1b · Retries: 2",
        )

        expected_stage_keys = [
            "setup",
            "v1_rhythm",
            "v1_notes",
            "superposition",
            "playback",
            "ending",
        ]
        self.assertEqual([k for k, _ in FLOWCHART_STAGES], expected_stage_keys)
        self.assertEqual(match_flowchart_stage("Idle"), "")
        self.assertEqual(match_flowchart_stage("Setup"), "setup")
        self.assertEqual(match_flowchart_stage("V1 Rhythm"), "v1_rhythm")
        self.assertEqual(match_flowchart_stage("V1 Notes"), "v1_notes")
        self.assertEqual(match_flowchart_stage("Super-Positioning"), "superposition")
        self.assertEqual(match_flowchart_stage("Would this sound good?"), "superposition")
        self.assertEqual(match_flowchart_stage("Playing"), "playback")
        self.assertEqual(match_flowchart_stage("Hold"), "playback")
        self.assertEqual(match_flowchart_stage("Ending Check"), "ending")
        self.assertEqual(match_flowchart_stage("Ending"), "ending")

        self.assertEqual(
            format_probabilities({"quarter": 0.72, "eighth": 0.20, "half": 0.08}),
            "quarter: 72% · eighth: 20% · half: 8%",
        )
        self.assertEqual(compute_button_states("idle", False), (True, False))
        self.assertEqual(compute_button_states("buffering", False), (False, True))
        self.assertEqual(compute_button_states("buffering", True), (False, True))
        self.assertEqual(compute_button_states("playing", True), (False, True))
        self.assertEqual(compute_button_states("done", False), (True, False))
        self.assertEqual(compute_button_states("error", False), (True, False))

    def test_start_stop_state_transitions_and_callbacks(self) -> None:
        engine = _MockEngine()
        audio = _MockAudio()
        snapshots: list[BrassStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []
        controls: list[tuple[bool, bool]] = []

        controller = BrassUIController(
            engine=engine,
            config=self._make_config(),
            audio=audio,
            main_thread_dispatch=lambda fn, *args: fn(*args),
            on_snapshot_ui=snapshots.append,
            on_decision_ui=decisions.append,
            on_controls_ui=lambda s, p: controls.append((s, p)),
        )

        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)

        controller.start_clicked()
        self.assertEqual(engine.start_calls, 1)
        self.assertFalse(controller.start_enabled)
        self.assertTrue(controller.stop_enabled)

        controller.on_engine_state(
            BrassStateSnapshot(
                status="thinking",
                current_stage="V1 Rhythm & Pedals",
                measure=1,
                beat=1.0,
            )
        )
        self.assertFalse(controller.start_enabled)
        self.assertTrue(controller.stop_enabled)
        self.assertEqual(controller.active_stage_key, "v1_rhythm")

        controller.on_engine_state(
            BrassStateSnapshot(
                status="buffering",
                current_stage="Buffering",
                v1_clef="Treble",
                queued_events=4,
                prebuffer_target=8,
                measure=1,
                beat=1.0,
            )
        )
        self.assertFalse(controller.start_enabled)
        self.assertTrue(controller.stop_enabled)
        self.assertEqual(controller.snapshot.queued_events, 4)
        self.assertEqual(controller.snapshot.v1_clef, "Treble")

        entry = DecisionTraceEntry(
            step_id=1,
            stage="V1 Notes",
            question="Choose pitch for Measure 1?",
            choice="F2",
            confidence=0.88,
            probabilities={"F2": 0.88, "G2": 0.12},
        )
        controller.on_engine_decision(entry)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(controller.active_stage_key, "v1_notes")

        controller.stop_clicked()
        self.assertEqual(engine.stop_calls, 1)
        self.assertEqual(audio.stop_all_calls, 1)
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)
        self.assertEqual(controller.snapshot.status, "idle")

        controller.on_engine_state(BrassStateSnapshot(status="done", current_stage="Ending"))
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)

        controller.on_engine_state(
            BrassStateSnapshot(status="error", error_message="API failure")
        )
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)
        self.assertEqual(controller.snapshot.error_message, "API failure")

        controller.set_audio_enabled(False)
        self.assertFalse(controller.audio_enabled)
        self.assertEqual(audio.set_enabled_calls, [False])

        controller.handle_close()
        self.assertEqual(engine.stop_calls, 2)
        self.assertEqual(audio.stop_all_calls, 2)
        self.assertEqual(audio.close_calls, 1)

    def test_session_gen_drops_stale_worker_callbacks_after_stop_and_restart(self) -> None:
        engine = _MockEngine()
        audio = _MockAudio()
        queued: list[tuple] = []
        snapshots: list[BrassStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []

        controller = BrassUIController(
            engine=engine,
            config=self._make_config(),
            audio=audio,
            main_thread_dispatch=lambda fn, *args: queued.append((fn, args)),
            on_snapshot_ui=snapshots.append,
            on_decision_ui=decisions.append,
        )

        self.assertEqual(controller.session_gen, 0)
        controller.start_clicked()
        gen_play = controller.session_gen
        self.assertEqual(gen_play, 1)

        stale_snap = BrassStateSnapshot(
            status="playing",
            measure=4,
            beat=2.0,
            playhead_tick=52,
            queued_events=5,
            active_notes=[
                ActiveNote(
                    midi=60,
                    note_name="C4",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=90,
                    articulation="legato",
                )
            ],
            scroll_notes=[
                ScrollNote(start_tick=48, duration_ticks=4, midi=60, note_name="C4", voice="V1", measure=4),
            ],
            v1_style="single_note",
            current_stage="Playing",
        )
        controller.on_engine_state(stale_snap)
        controller.on_engine_decision(
            DecisionTraceEntry(
                step_id=99,
                stage="Playing",
                question="Stale question",
                choice="C4",
                confidence=0.9,
            )
        )
        self.assertEqual(len(queued), 2)

        controller.stop_clicked()
        self.assertEqual(controller.session_gen, 2)
        self.assertEqual(audio.close_calls, 0)
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(controller.snapshot.scroll_notes, [])
        self.assertEqual(controller.snapshot.playhead_tick, 0)
        self.assertEqual(controller.snapshot.queued_events, 0)
        self.assertEqual(controller.snapshot.v1_style, "idle")

        for fn, args in queued:
            fn(*args)
        queued.clear()

        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(len(decisions), 0)

        for expected_gen in (3, 4, 5, 6):
            if expected_gen % 2 == 1:
                controller.start_clicked()
                self.assertFalse(controller.start_enabled)
                self.assertTrue(controller.stop_enabled)
            else:
                controller.stop_clicked()
                self.assertTrue(controller.start_enabled)
                self.assertFalse(controller.stop_enabled)
                self.assertEqual(controller.snapshot.status, "idle")
            self.assertEqual(controller.session_gen, expected_gen)

        self.assertEqual(audio.close_calls, 0)

    def test_stop_clicked_idempotent_reentrant_and_exception_safe(self) -> None:
        class _FlakyEngine(_MockEngine):
            def stop(self) -> None:
                self.stop_calls += 1
                self.running = False
                raise RuntimeError("stop failed")

        class _FlakyAudio(_MockAudio):
            def stop_all(self) -> None:
                self.stop_all_calls += 1
                raise RuntimeError("audio stop failed")

        engine = _FlakyEngine()
        audio = _FlakyAudio()
        reentrant_seen: list[str] = []

        controller: BrassUIController

        def _on_snap(snap: BrassStateSnapshot) -> None:
            reentrant_seen.append(snap.status)
            if snap.status == "stopping":
                controller.stop_clicked()

        controller = BrassUIController(
            engine=engine,
            config=self._make_config(),
            audio=audio,
            main_thread_dispatch=lambda fn, *args: fn(*args),
            on_snapshot_ui=_on_snap,
        )
        controller.start_clicked()
        controller.stop_clicked()
        self.assertEqual(engine.stop_calls, 1)
        self.assertEqual(audio.stop_all_calls, 1)
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(controller.snapshot.queued_events, 0)
        self.assertEqual(controller.snapshot.v1_style, "idle")
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)

        controller.stop_clicked()
        controller.stop_clicked()
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(reentrant_seen.count("stopping"), 3)

    def test_glib_idle_add_marshaling_from_worker_thread(self) -> None:
        engine = _MockEngine()
        received: list[str] = []
        done_evt = threading.Event()

        def _on_snap(snap: BrassStateSnapshot) -> None:
            received.append(snap.status)
            done_evt.set()

        controller = BrassUIController(
            engine=engine,
            config=self._make_config(),
            on_snapshot_ui=_on_snap,
        )

        worker = threading.Thread(
            target=lambda: controller.on_engine_state(
                BrassStateSnapshot(status="playing", current_stage="Playing")
            )
        )
        worker.start()
        worker.join(timeout=2.0)

        ctx = GLib.MainContext.default()
        for _ in range(50):
            if done_evt.is_set():
                break
            ctx.iteration(False)

        self.assertTrue(done_evt.is_set())
        self.assertEqual(received, ["playing"])


class TestLiveGtkWidgets(unittest.TestCase):
    def test_gtk_window_and_canvases_when_display_available(self) -> None:
        Gtk.init_check()
        if Gdk.Display.get_default() is None:
            self.skipTest("No Wayland/X11 display socket available in headless environment")

        cfg = AppConfig(
            provider="opencode",
            model="opencode/jev-1.13-free",
            api_model="jev-1.13-free",
            api_base_url="https://opencode.ai/inference/systemone/v1",
            api_key="",
            timeout_seconds=10.0,
            audio_enabled=False,
        )
        app = Gtk.Application(
            application_id="ai.opencode.BrassDemo.Test",
            flags=Gio.ApplicationFlags.NON_UNIQUE,
        )
        app.register(None)
        engine = _MockEngine()
        audio = _MockAudio()
        win = BrassDemoWindow(application=app, config=cfg, engine=engine, audio=audio)
        self.assertEqual(win.get_title(), "Real-Time Brass Composition Studio")
        self.assertIsInstance(win.composition_scroll, CompositionScrollCanvas)
        self.assertIsInstance(win.brass_canvas, BrassCanvas)
        self.assertTrue(win.start_button.get_sensitive())
        self.assertFalse(win.stop_button.get_sensitive())
        self.assertEqual(win.bpm_label.get_text(), "—")
        self.assertEqual(win.clef_label.get_text(), "Bass")
        self.assertEqual(win.instrument_dropdown.get_selected(), 0)
        self.assertTrue(win.instrument_dropdown.get_sensitive())
        self.assertEqual(win.style_dropdown.get_selected(), 0)
        self.assertTrue(win.style_dropdown.get_sensitive())
        self.assertEqual(win.measure_label.get_text(), "M1 · 1")
        self.assertEqual(win.queue_label.get_text(), "Queue: 0t (0.0b)")

        # Test switching musical styles while idle
        win.style_dropdown.set_selected(1)
        self.assertEqual(win.controller.style, "big_band")
        self.assertEqual(engine.style, "big_band")
        win.style_dropdown.set_selected(0)
        self.assertEqual(win.controller.style, "random")

        # Test switching brass instruments while idle
        win.instrument_dropdown.set_selected(1)
        self.assertEqual(win.controller.instrument, "euphonium")
        self.assertEqual(win.clef_label.get_text(), "Bass")

        win.instrument_dropdown.set_selected(2)
        self.assertEqual(win.controller.instrument, "trumpet")
        self.assertEqual(win.clef_label.get_text(), "Treble")

        win.instrument_dropdown.set_selected(0)
        self.assertEqual(win.controller.instrument, "tuba")

        win.start_button.emit("clicked")
        self.assertEqual(engine.start_calls, 1)
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())
        self.assertFalse(win.instrument_dropdown.get_sensitive())
        self.assertFalse(win.style_dropdown.get_sensitive())

        buffering_snap = BrassStateSnapshot(
            status="buffering",
            key_signature="D major",
            time_signature="3/4",
            bpm=120,
            v1_clef="Treble",
            queued_events=4,
            prebuffer_target=8,
            measure=1,
            beat=1.0,
            current_stage="Buffering",
        )
        win.controller.on_engine_state(buffering_snap)
        ctx = GLib.MainContext.default()
        for _ in range(30):
            if win.controller.snapshot.status == "buffering":
                break
            ctx.iteration(False)

        self.assertEqual(win.status_badge.get_text(), "Buffering (4/8)")
        self.assertTrue(win.status_badge.has_css_class("status-buffering"))
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())
        self.assertEqual(win.clef_label.get_text(), "Treble")
        self.assertEqual(win.queue_label.get_text(), "Buffer: 4/8")

        playing_snap = BrassStateSnapshot(
            status="playing",
            key_signature="D major",
            time_signature="3/4",
            bpm=120,
            v1_clef="Treble",
            queued_events=8,
            prebuffer_target=8,
            measure=2,
            beat=1.5,
            playhead_tick=14,
            subdivision_index=2,
            subdivision_label="1&",
            active_notes=[
                ActiveNote(
                    midi=62,
                    note_name="D4",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=90,
                    articulation="legato",
                )
            ],
            scroll_notes=[
                ScrollNote(start_tick=12, duration_ticks=4, midi=62, note_name="D4", voice="V1", measure=2),
            ],
            abc_score="[V:1] D4 F4 A4 |\n",
            v1_active_count=1,
            v1_max_notes=1,
            v1_style="single_note",
            superposition_score=0.91,
            unresolved_tension_beats=2,
            superposition_retries=1,
            current_stage="Playback",
        )
        win.controller.on_engine_state(playing_snap)
        win.controller.on_engine_decision(
            DecisionTraceEntry(
                step_id=1,
                stage="Super-Positioning",
                question="Would this sound good and does it make sense for this composition?",
                choice="candidate_1",
                confidence=0.91,
                probabilities={"candidate_1": 0.91, "candidate_2": 0.09},
            )
        )
        for _ in range(30):
            if (
                win.brass_canvas.snapshot.status == "playing"
                and win.composition_scroll.snapshot.status == "playing"
                and len(win.controller.decision_history) == 1
            ):
                break
            ctx.iteration(False)

        self.assertEqual(win.brass_canvas.snapshot.status, "playing")
        self.assertEqual(win.composition_scroll.snapshot.playhead_tick, 14)
        self.assertEqual(win.status_badge.get_text(), "Playing")
        self.assertTrue(win.status_badge.has_css_class("status-playing"))
        self.assertFalse(win.status_badge.has_css_class("status-buffering"))
        self.assertEqual(win.key_label.get_text(), "D major")
        self.assertEqual(win.bpm_label.get_text(), "120 BPM")
        self.assertEqual(win.clef_label.get_text(), "Treble")
        self.assertEqual(win.measure_label.get_text(), "M2 · 1&")
        self.assertEqual(win.queue_label.get_text(), "Queue: 8t (2.0b)")
        self.assertIn("Solo: Note · Fit: 91%", win.stage_detail_label.get_text())
        self.assertIn("Tension: 2b", win.stage_detail_label.get_text())
        self.assertIn("Retries: 1", win.stage_detail_label.get_text())
        self.assertTrue(win._stage_labels["superposition"].has_css_class("stage-node-active"))
        self.assertIsNotNone(win.decision_feed_box.get_first_child())

        win.audio_switch.set_active(True)
        win.audio_switch.set_active(False)
        self.assertIn(False, audio.set_enabled_calls)

        stale_before_stop = BrassStateSnapshot(
            status="playing",
            measure=9,
            beat=4.0,
            queued_events=4,
            active_notes=[
                ActiveNote(
                    midi=64,
                    note_name="E4",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=85,
                    articulation="legato",
                )
            ],
        )
        win.controller.on_engine_state(stale_before_stop)
        win.stop_button.emit("clicked")
        for _ in range(20):
            ctx.iteration(False)

        self.assertEqual(engine.stop_calls, 1)
        self.assertEqual(audio.close_calls, 0)
        self.assertEqual(win.controller.snapshot.status, "idle")
        self.assertEqual(win.controller.snapshot.active_notes, [])
        self.assertEqual(win.composition_scroll.snapshot.scroll_notes, [])
        self.assertEqual(win.status_badge.get_text(), "Idle")
        self.assertTrue(win.start_button.get_sensitive())
        self.assertFalse(win.stop_button.get_sensitive())

        # Second Start -> Stop cycle on live GTK4
        win.start_button.emit("clicked")
        self.assertEqual(engine.start_calls, 2)
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())

        second_play = BrassStateSnapshot(
            status="playing",
            key_signature="F major",
            time_signature="4/4",
            bpm=104,
            queued_events=2,
            prebuffer_target=8,
            measure=1,
            beat=1.0,
            active_notes=[
                ActiveNote(
                    midi=53,
                    note_name="F3",
                    voice="V1",
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=82,
                    articulation="legato",
                )
            ],
            v1_style="single_note",
            current_stage="Playback",
        )
        win.controller.on_engine_state(second_play)
        for _ in range(30):
            if win.brass_canvas.snapshot.status == "playing":
                break
            ctx.iteration(False)

        win.stop_button.emit("clicked")
        self.assertEqual(engine.stop_calls, 2)
        self.assertEqual(audio.close_calls, 0)
        self.assertEqual(win.controller.snapshot.status, "idle")
        self.assertTrue(win.start_button.get_sensitive())
        self.assertFalse(win.stop_button.get_sensitive())

        win.emit("close-request")
        self.assertEqual(engine.stop_calls, 3)
        self.assertEqual(audio.close_calls, 1)
        win.destroy()


class TestHeadlessCliOutput(unittest.TestCase):
    def test_run_headless_logs_clefs_queue_and_deduplicates_buffering(self) -> None:
        import io

        cfg = AppConfig(
            provider="opencode",
            model="opencode/jev-1.13-free",
            api_model="jev-1.13-free",
            api_base_url="https://opencode.ai/inference/systemone/v1",
            api_key="",
            timeout_seconds=10.0,
            audio_enabled=False,
        )

        class _StubEngine:
            def __init__(self, client, audio, config, on_state, on_decision) -> None:
                self._on_state = on_state

            def run_sync(self, max_steps: int = 12) -> BrassStateSnapshot:
                self._on_state(
                    BrassStateSnapshot(
                        status="buffering",
                        v1_clef="Treble",
                        queued_events=1,
                        prebuffer_target=8,
                    )
                )
                self._on_state(
                    BrassStateSnapshot(
                        status="buffering",
                        v1_clef="Treble",
                        queued_events=1,
                        prebuffer_target=8,
                    )
                )
                self._on_state(
                    BrassStateSnapshot(
                        status="buffering",
                        v1_clef="Treble",
                        queued_events=2,
                        prebuffer_target=8,
                    )
                )
                final = BrassStateSnapshot(
                    status="playing",
                    key_signature="G major",
                    time_signature="4/4",
                    bpm=108,
                    v1_clef="Treble",
                    queued_events=8,
                    prebuffer_target=8,
                    measure=1,
                    beat=1.0,
                    subdivision_index=2,
                    subdivision_label="1&",
                    v1_style="single_note",
                    superposition_score=0.91,
                    unresolved_tension_beats=2,
                    superposition_retries=1,
                    active_notes=[
                        ActiveNote(
                            midi=67,
                            note_name="G4",
                            voice="V1",
                            duration_beats=1.0,
                            remaining_beats=1.0,
                            velocity=88,
                            articulation="legato",
                        )
                    ],
                )
                self._on_state(final)
                return BrassStateSnapshot(status="done", measure=1)

        buf = io.StringIO()
        with (
            mock.patch.object(main_mod, "load_config", return_value=cfg),
            mock.patch.object(main_mod, "SystemOneDecisionClient"),
            mock.patch.object(main_mod, "BrassAudioSynth"),
            mock.patch.object(main_mod, "BrassDecisionEngine", _StubEngine),
            mock.patch.object(sys, "stdout", buf),
        ):
            rc = main_mod.run_headless(None, max_steps=4)

        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertEqual(out.count("[Buffering 1/8"), 1)
        self.assertEqual(out.count("[Buffering 2/8"), 1)
        self.assertIn("[State M1 1& |", out)
        self.assertIn("Clef=Treble", out)
        self.assertIn("Queue=8", out)
        self.assertIn("Fit=91% | Tension=2b | Retries=1", out)
        self.assertIn("G4", out)
        self.assertNotIn(":f", out)

    def test_headless_steps_help_mentions_16th_note_ticks(self) -> None:
        import io
        from contextlib import redirect_stdout

        help_buf = io.StringIO()
        with redirect_stdout(help_buf):
            with self.assertRaises(SystemExit) as ctx:
                main_mod.parse_args(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = " ".join(help_buf.getvalue().split())
        self.assertIn("16th-note ticks", help_text)
        self.assertIn("8 ticks = 2 full beats", help_text)

    def test_brass_instrument_ranges_and_cli_selection(self) -> None:
        from brass_demo.brass_canvas import list_brass_instruments

        specs = list_brass_instruments()
        self.assertEqual([s.id for s in specs], ["tuba", "euphonium", "trumpet"])
        self.assertEqual([s.display_name for s in specs], ["Tuba", "Euphonium", "Trumpet"])

        surfaces = []
        scroll_surfaces = []
        for inst_id in ("tuba", "euphonium", "trumpet"):
            snap = build_sample_preview_snapshot(instrument=inst_id)
            surfaces.append(bytes(render_brass_to_surface(snap, width=1280, height=280).get_data()))
            scroll_surfaces.append(bytes(render_composition_scroll_to_surface(snap, width=1280, height=160).get_data()))
        self.assertEqual(len(set(surfaces)), 3)
        self.assertEqual(len(set(scroll_surfaces)), 3)

        args = main_mod.parse_args(["--instrument", "trumpet"])
        self.assertEqual(args.instrument, "trumpet")

        with tempfile.TemporaryDirectory() as tmpdir:
            cli_out = Path(tmpdir) / "brass_preview.png"
            rc = main_mod.main(["--render-preview", str(cli_out), "--instrument", "euphonium"])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.exists())
            self.assertTrue(cli_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_brass_valve_fingering_and_narrow_instrument_rendering(self) -> None:
        from brass_demo.brass_canvas import get_brass_valve_fingering

        # Tuba open F3 (MIDI 53), 1st valve C4 (MIDI 60), 4th valve C2 (MIDI 36)
        self.assertEqual(get_brass_valve_fingering("tuba", 53), ((), "Open"))
        self.assertEqual(get_brass_valve_fingering("tuba", 60), ((1,), "1"))
        self.assertEqual(get_brass_valve_fingering("tuba", 36), ((4,), "4"))

        # Euphonium open Bb3 (MIDI 58), 1+2 A3 (MIDI 57 -> 2)
        self.assertEqual(get_brass_valve_fingering("euphonium", 58), ((), "Open"))
        self.assertEqual(get_brass_valve_fingering("euphonium", 57), ((2,), "2"))

        # Trumpet 3-valve max (no 4th valve)
        self.assertEqual(get_brass_valve_fingering("trumpet", 65), ((), "Open"))
        valves_tpt, _ = get_brass_valve_fingering("trumpet", 60)
        self.assertTrue(all(v in {1, 2, 3} for v in valves_tpt))

        # Narrow width (< 540px) still renders all 3 instruments distinctly
        narrow_surfaces = []
        for inst_id in ("tuba", "euphonium", "trumpet"):
            snap = build_sample_preview_snapshot(instrument=inst_id)
            narrow_surfaces.append(bytes(render_brass_to_surface(snap, width=480, height=200).get_data()))
        self.assertEqual(len(set(narrow_surfaces)), 3)

    def test_controller_set_instrument_propagates_to_engine_and_audio(self) -> None:
        cfg = AppConfig(
            provider="opencode",
            model="opencode/jev-1.13-free",
            api_model="jev-1.13-free",
            api_base_url="https://opencode.ai/inference/systemone/v1",
            api_key="",
            timeout_seconds=10.0,
            audio_enabled=True,
        )
        engine = _MockEngine()
        audio = _MockAudio()
        controller = BrassUIController(
            engine=engine,
            config=cfg,
            audio=audio,
            main_thread_dispatch=lambda fn, *a: fn(*a),
        )
        self.assertEqual(controller.instrument, "tuba")
        controller.set_instrument("trumpet")
        self.assertEqual(controller.instrument, "trumpet")
        self.assertEqual(engine.instrument, "trumpet")
        self.assertEqual(audio.instrument, "trumpet")
        self.assertEqual(controller.snapshot.v1_clef, "Treble")

    def test_euphonium_valve_fingerings_and_trumpet_written_pitch_and_no_felt(self) -> None:
        # #8: Flat 7th partial 68 (Ab4) removed from euphonium open harmonics
        self.assertEqual(brass_canvas_mod.get_brass_valve_fingering("euphonium", 68), ((1,), "1"))
        self.assertEqual(brass_canvas_mod.get_brass_valve_fingering("euphonium", 67), ((1, 2), "1+2"))
        self.assertEqual(brass_canvas_mod.get_brass_valve_fingering("euphonium", 66), ((2, 3), "2+3"))
        self.assertEqual(brass_canvas_mod.get_brass_valve_fingering("euphonium", 65), ((), "Open"))
        self.assertEqual(brass_canvas_mod.get_brass_valve_fingering("euphonium", 70), ((), "Open"))

        # #9: Bb Trumpet shows written + concert pitch
        self.assertEqual(
            format_brass_pitch_label("trumpet", 58, "Bb3"),
            "Written C4 (Concert Bb3)",
        )
        self.assertEqual(format_brass_pitch_label("tuba", 34, "Bb1"), "Bb1")

        # #15: Legacy FELT_* colors removed
        self.assertFalse(hasattr(brass_canvas_mod, "FELT_DARK"))
        self.assertFalse(hasattr(brass_canvas_mod, "FELT_MAIN"))
        self.assertFalse(hasattr(brass_canvas_mod, "FELT_HIGHLIGHT"))

    def test_scroll_monophonic_trimming_6_8_and_pickup_barlines(self) -> None:
        # #2: Overlapping ScrollNotes are trimmed to next_start_tick - start_tick
        notes = [
            ScrollNote(start_tick=0, duration_ticks=8, midi=46, note_name="Bb2", measure=1),
            ScrollNote(start_tick=4, duration_ticks=8, midi=48, note_name="C3", measure=1),
            ScrollNote(start_tick=10, duration_ticks=4, midi=50, note_name="D3", measure=1),
        ]
        trimmed = _trim_monophonic_scroll_notes(notes)
        self.assertEqual([(sn.start_tick, dur) for sn, dur in trimmed], [(0, 4.0), (4, 6.0), (10, 4.0)])

        # #14: 6/8 compound meter has 12 ticks/bar, 6 ticks/beat
        self.assertEqual(_ticks_per_bar_and_beat("6/8"), (12, 6))

        # #15: Pickup measure places Pickup at 0, M1 at 4, M2 at 20 in 4/4
        barlines_4_4 = [
            (t, lbl)
            for t, lbl in compute_scroll_barlines("4/4", True, 0, 24)
            if lbl is not None
        ]
        self.assertEqual(barlines_4_4, [(0, "Pickup"), (4, "M1"), (20, "M2")])

        # 6/8 pickup places Pickup at 0, M1 at 6, M2 at 18
        barlines_6_8 = [
            (t, lbl)
            for t, lbl in compute_scroll_barlines("6/8", True, 0, 20)
            if lbl is not None
        ]
        self.assertEqual(barlines_6_8, [(0, "Pickup"), (6, "M1"), (18, "M2")])

    def test_preview_snapshot_consistency_and_gui_instrument_flag(self) -> None:
        # #15: Preview snapshot ABC matches scroll_notes key and includes breath rests
        for inst_id, expected_k in (("tuba", "K:Bb"), ("euphonium", "K:Bb"), ("trumpet", "K:C")):
            snap = build_sample_preview_snapshot(instrument=inst_id)
            self.assertEqual(snap.key_signature, "Bb major")
            self.assertIn(expected_k, snap.abc_score)
            self.assertIn("z2", snap.abc_score)

        # #15: main() passes --instrument and --style to BrassDemoApp in GUI mode
        with mock.patch("brass_demo.ui.BrassDemoApp") as mock_app_cls:
            mock_app_cls.return_value.run.return_value = 0
            rc = main_mod.main(["--instrument", "trumpet", "--style", "big_band"])
            self.assertEqual(rc, 0)
            mock_app_cls.assert_called_once_with(
                config_path=None,
                instrument="trumpet",
                style="big_band",
            )

    def test_controller_set_style_and_cli_style_flag(self) -> None:
        cfg = AppConfig(
            provider="opencode",
            model="opencode/jev-1.13-free",
            api_model="jev-1.13-free",
            api_base_url="https://opencode.ai/inference/systemone/v1",
            api_key="",
            timeout_seconds=10.0,
            audio_enabled=False,
        )
        engine = _MockEngine()
        audio = _MockAudio()
        controller = BrassUIController(
            engine=engine,
            config=cfg,
            audio=audio,
            main_thread_dispatch=lambda fn, *a: fn(*a),
        )
        self.assertEqual(controller.style, "random")
        self.assertEqual(getattr(controller.snapshot, "style", None), "random")

        for style_id in (
            "big_band",
            "brass_fanfare",
            "classical_lyrical",
            "romantic_expressive",
            "jazz_solo",
            "minimalist_pulse",
            "random",
        ):
            res = controller.set_style(style_id)
            self.assertEqual(res, style_id)
            self.assertEqual(controller.style, style_id)
            self.assertEqual(engine.style, style_id)
            self.assertEqual(getattr(controller.snapshot, "style", None), style_id)

        args = main_mod.parse_args(["--style", "big_band"])
        self.assertEqual(args.style, "big_band")


if __name__ == "__main__":
    unittest.main()
