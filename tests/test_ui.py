"""Unit tests for 88-key Cairo piano rendering, GTK4 UI controller, and CLI preview."""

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
from piano_demo.config import AppConfig
from piano_demo.models import (
    ActiveNote,
    DecisionTraceEntry,
    PedalState,
    PianoStateSnapshot,
)
from piano_demo.piano_canvas import (
    PianoCanvas,
    format_technique_label,
    render_piano,
    render_piano_to_surface,
)
from piano_demo.ui import (
    FLOWCHART_STAGES,
    PianoDemoWindow,
    PianoUIController,
    compute_button_states,
    format_clefs_text,
    format_hands_technique_text,
    format_position_text,
    format_probabilities,
    format_queue_text,
    format_stage_detail_text,
    match_flowchart_stage,
    status_display_text,
)


class _MockEngine:
    def __init__(self) -> None:
        self.running = False
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> None:
        self.start_calls += 1
        self.running = True

    def stop(self) -> None:
        self.stop_calls += 1
        self.running = False

    def is_running(self) -> bool:
        return self.running


class _MockAudio:
    def __init__(self) -> None:
        self.enabled = True
        self.stop_all_calls = 0
        self.close_calls = 0
        self.set_enabled_calls: list[bool] = []

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.set_enabled_calls.append(enabled)

    def stop_all(self) -> None:
        self.stop_all_calls += 1

    def close(self) -> None:
        self.close_calls += 1


class TestPianoCanvasRendering(unittest.TestCase):
    def test_idle_and_active_surfaces_export_valid_distinct_pngs(self) -> None:
        idle_snap = PianoStateSnapshot(status="idle")
        active_snap = PianoStateSnapshot(
            status="playing",
            key_signature="G major",
            time_signature="4/4",
            bpm=112,
            measure=3,
            beat=1.5,
            active_notes=[
                ActiveNote(
                    midi=36,
                    note_name="C2",
                    hand="LH",
                    finger=5,
                    duration_beats=2.0,
                    remaining_beats=1.0,
                    velocity=70,
                    articulation="legato",
                    sustained_by_pedal=True,
                ),
                ActiveNote(
                    midi=49,
                    note_name="C#3",
                    hand="LH",
                    finger=3,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=85,
                    articulation="legato",
                ),
                ActiveNote(
                    midi=60,
                    note_name="C4",
                    hand="RH",
                    finger=1,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=92,
                    articulation="accent",
                ),
                ActiveNote(
                    midi=66,
                    note_name="F#4",
                    hand="RH",
                    finger=3,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=90,
                    articulation="legato",
                ),
            ],
            pedals=PedalState(sustain=True, soft=True),
            lh_free_fingers=4,
            rh_free_fingers=3,
            current_stage="Strike & Polyphony",
        )

        idle_surf = render_piano_to_surface(idle_snap, width=1280, height=280)
        active_surf = render_piano_to_surface(active_snap, width=1280, height=280)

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

    def test_render_piano_handles_none_and_zero_dimensions(self) -> None:
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640, 180)
        ctx = cairo.Context(surf)
        render_piano(ctx, 0.0, 0.0, None)
        render_piano(ctx, 640.0, 180.0, None)
        surf.flush()
        self.assertGreater(len(set(bytes(surf.get_data()))), 5)

    def test_main_render_preview_png(self) -> None:
        snap = build_sample_preview_snapshot()
        self.assertEqual(snap.status, "playing")
        self.assertEqual(snap.beat, 1.5)
        self.assertEqual(getattr(snap, "subdivision_index", None), 2)
        self.assertEqual(getattr(snap, "subdivision_label", None), "1&")
        self.assertGreaterEqual(len(snap.active_notes), 6)
        self.assertEqual(getattr(snap, "lh_technique", None), "chord_roll")
        self.assertEqual(getattr(snap, "rh_technique", None), "independent_fingers")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "preview.png"
            out = render_preview_png(out_path)
            self.assertTrue(out.exists())
            raw = out.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(raw), 5000)

            cli_out = Path(tmpdir) / "cli_preview.png"
            rc = main_mod.main(["--render-preview", str(cli_out)])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.exists())
            self.assertTrue(cli_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_ten_finger_indicators_and_technique_labels_render_distinctly(self) -> None:
        self.assertEqual(format_technique_label("chord_block"), "Block Chord")
        self.assertEqual(format_technique_label("chord_block", compact=True), "Chord")
        self.assertEqual(format_technique_label("chord_roll", compact=True), "Roll")
        self.assertEqual(format_technique_label("independent_fingers"), "Indep. Fingers")
        self.assertEqual(format_technique_label("independent_fingers", compact=True), "Indep.")
        self.assertEqual(format_technique_label("single_note"), "Melody")
        self.assertEqual(format_technique_label("single_note", compact=True), "Note")
        self.assertEqual(format_technique_label("holding", compact=True), "Hold")
        self.assertEqual(format_technique_label("rest", compact=True), "Rest")

        snap_a = build_sample_preview_snapshot()
        snap_b = PianoStateSnapshot(
            status="playing",
            active_notes=[
                ActiveNote(
                    midi=48,
                    note_name="C3",
                    hand="LH",
                    finger=3,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=80,
                    articulation="legato",
                )
            ],
            lh_free_fingers=4,
            rh_free_fingers=5,
        )
        setattr(snap_b, "lh_technique", "single_note")
        setattr(snap_b, "rh_technique", "rest")

        surf_a = render_piano_to_surface(snap_a, width=1280, height=280)
        surf_b = render_piano_to_surface(snap_b, width=1280, height=280)
        surf_narrow = render_piano_to_surface(snap_a, width=800, height=240)

        self.assertNotEqual(bytes(surf_a.get_data()), bytes(surf_b.get_data()))
        self.assertGreater(len(set(bytes(surf_narrow.get_data()))), 10)

    def test_subdivision_hud_renders_distinctly_across_indices(self) -> None:
        snap_0 = build_sample_preview_snapshot()
        setattr(snap_0, "subdivision_index", 0)
        setattr(snap_0, "subdivision_label", "1")

        snap_2 = build_sample_preview_snapshot()
        setattr(snap_2, "subdivision_index", 2)
        setattr(snap_2, "subdivision_label", "1&")

        for width in (1100, 1280, 1400):
            surf_0 = render_piano_to_surface(snap_0, width=width, height=280)
            surf_2 = render_piano_to_surface(snap_2, width=width, height=280)
            self.assertNotEqual(
                bytes(surf_0.get_data()),
                bytes(surf_2.get_data()),
                f"HUD subdivision pip 0 vs 2 must differ visually at width={width}",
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
            main_mod.os.environ.pop("PIANO_DEMO_REEXEC", None)
            main_mod._maybe_reexec_system_python()
            mock_execve.assert_called_once()
            exec_path, exec_argv, exec_env = mock_execve.call_args[0]
            self.assertEqual(exec_path, "/usr/bin/python3")
            self.assertEqual(exec_argv[0], "/usr/bin/python3")
            self.assertEqual(exec_env["PIANO_DEMO_REEXEC"], "1")


class TestPianoUIController(unittest.TestCase):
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

    def test_helper_functions(self) -> None:
        self.assertEqual(status_display_text("thinking"), "Thinking...")
        self.assertEqual(status_display_text("buffering"), "Buffering...")
        self.assertEqual(status_display_text("buffering", 2, 3), "Buffering (2/3)")
        self.assertEqual(status_display_text("playing"), "Playing")
        self.assertEqual(format_clefs_text("Treble", "Bass"), "RH Treble / LH Bass")
        self.assertEqual(format_clefs_text("Bass", "Treble"), "RH Bass / LH Treble")
        self.assertEqual(format_position_text(1, 1.5, "1&"), "M1 · 1&")
        self.assertEqual(format_position_text(2, 3.0, "3a"), "M2 · 3a")
        self.assertEqual(format_position_text(1, 2.5, None), "M1 · B2.5")
        self.assertEqual(format_position_text(1, 2.5, ""), "M1 · B2.5")
        self.assertEqual(format_queue_text("buffering", 4, 8), "Buffer: 4/8")
        self.assertEqual(format_queue_text("playing", 8, 8), "Queue: 8t (2.0b)")
        self.assertEqual(format_queue_text("idle", 0, 8), "Queue: 0t (0.0b)")
        self.assertEqual(
            format_hands_technique_text("chord_roll", "independent_fingers"),
            "LH: Roll · RH: Indep. Fingers",
        )
        self.assertEqual(
            format_hands_technique_text("chord_block", "single_note"),
            "LH: Block Chord · RH: Melody",
        )
        self.assertEqual(
            format_stage_detail_text("Idle", "idle", "idle", 0.0),
            "Stage: Idle",
        )
        self.assertEqual(
            format_stage_detail_text("Playing", "chord_roll", "chord_block", 0.91),
            "Stage: Playing · LH: Roll · RH: Chord · Fit: 91%",
        )
        self.assertEqual(
            format_stage_detail_text(
                "Playing",
                "chord_roll",
                "chord_block",
                0.91,
                unresolved_tension_beats=2,
                superposition_retries=1,
            ),
            "Stage: Playing · LH: Roll · RH: Chord · Fit: 91% · Tension: 2b · Retries: 1",
        )
        snap_with_tension = PianoStateSnapshot(
            status="playing",
            current_stage="Super-Positioning",
        )
        setattr(snap_with_tension, "lh_technique", "chord_roll")
        setattr(snap_with_tension, "rh_technique", "single_note")
        setattr(snap_with_tension, "superposition_score", 0.85)
        setattr(snap_with_tension, "unresolved_tension_beats", 1)
        setattr(snap_with_tension, "superposition_retries", 2)
        self.assertEqual(
            format_stage_detail_text(snap_with_tension),
            "Stage: Super-Positioning · LH: Roll · RH: Note · Fit: 85% · Tension: 1b · Retries: 2",
        )
        stage_keys = [k for k, _ in FLOWCHART_STAGES]
        self.assertIn("superposition", stage_keys)
        self.assertLess(stage_keys.index("notes"), stage_keys.index("superposition"))
        self.assertLess(stage_keys.index("superposition"), stage_keys.index("span"))
        self.assertEqual(match_flowchart_stage("Setup & Tempo"), "setup")
        self.assertEqual(match_flowchart_stage("Event Count (0-10)"), "count")
        self.assertEqual(match_flowchart_stage("Super-Positioning"), "superposition")
        self.assertEqual(match_flowchart_stage("Superposition"), "superposition")
        self.assertEqual(match_flowchart_stage("Would this sound good?"), "superposition")
        self.assertEqual(match_flowchart_stage("Candidate 2"), "superposition")
        self.assertEqual(match_flowchart_stage("Hand-Span Adaptation"), "span")
        self.assertEqual(match_flowchart_stage("Pedals"), "pedals")
        self.assertEqual(match_flowchart_stage("Strike & Release"), "strike")
        self.assertEqual(match_flowchart_stage("Is Song Done?"), "nav")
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
        snapshots: list[PianoStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []
        controls: list[tuple[bool, bool]] = []

        controller = PianoUIController(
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
            PianoStateSnapshot(
                status="thinking",
                current_stage="Event Count",
                measure=1,
                beat=1.0,
            )
        )
        self.assertFalse(controller.start_enabled)
        self.assertTrue(controller.stop_enabled)
        self.assertEqual(controller.active_stage_key, "count")

        controller.on_engine_state(
            PianoStateSnapshot(
                status="buffering",
                current_stage="Buffering",
                lh_clef="Treble",
                rh_clef="Treble",
                queued_events=2,
                prebuffer_target=3,
                measure=1,
                beat=1.0,
            )
        )
        self.assertFalse(controller.start_enabled)
        self.assertTrue(controller.stop_enabled)
        self.assertEqual(controller.snapshot.queued_events, 2)
        self.assertEqual(controller.snapshot.lh_clef, "Treble")

        entry = DecisionTraceEntry(
            step_id=1,
            stage="Pedals",
            question="Right foot sustain pedal?",
            choice="down",
            confidence=0.88,
            probabilities={"down": 0.88, "up": 0.12},
        )
        controller.on_engine_decision(entry)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(controller.active_stage_key, "pedals")

        controller.stop_clicked()
        self.assertEqual(engine.stop_calls, 1)
        self.assertEqual(audio.stop_all_calls, 1)
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)
        self.assertEqual(controller.snapshot.status, "idle")

        controller.on_engine_state(PianoStateSnapshot(status="done", current_stage="Done"))
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)

        controller.on_engine_state(
            PianoStateSnapshot(status="error", error_message="API failure")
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
        snapshots: list[PianoStateSnapshot] = []
        decisions: list[DecisionTraceEntry] = []

        controller = PianoUIController(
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

        # Worker queues state + decision while session_gen == 1 (not yet run on main loop)
        stale_snap = PianoStateSnapshot(
            status="playing",
            measure=4,
            beat=2.0,
            queued_events=5,
            active_notes=[
                ActiveNote(
                    midi=60,
                    note_name="C4",
                    hand="RH",
                    finger=1,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=90,
                    articulation="legato",
                )
            ],
            current_stage="Strike & Polyphony",
        )
        setattr(stale_snap, "lh_technique", "chord_roll")
        setattr(stale_snap, "rh_technique", "chord_block")
        controller.on_engine_state(stale_snap)
        controller.on_engine_decision(
            DecisionTraceEntry(
                step_id=99,
                stage="Strike & Polyphony",
                question="Stale question",
                choice="C4",
                confidence=0.9,
            )
        )
        self.assertEqual(len(queued), 2)

        # User clicks Stop before main loop drains queued callbacks
        controller.stop_clicked()
        self.assertEqual(controller.session_gen, 2)
        self.assertEqual(audio.close_calls, 0)
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(getattr(controller.snapshot, "queued_events", 0), 0)
        self.assertEqual(getattr(controller.snapshot, "lh_technique", "idle"), "idle")
        self.assertEqual(getattr(controller.snapshot, "rh_technique", "idle"), "idle")

        # Drain stale queued callbacks — MUST be dropped!
        for fn, args in queued:
            fn(*args)
        queued.clear()

        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(len(decisions), 0)

        # Rapid Start -> Stop -> Start -> Stop cycle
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

        controller: PianoUIController

        def _on_snap(snap: PianoStateSnapshot) -> None:
            reentrant_seen.append(snap.status)
            if snap.status == "stopping":
                # Simulate re-entrant Stop click while already stopping
                controller.stop_clicked()

        controller = PianoUIController(
            engine=engine,
            config=self._make_config(),
            audio=audio,
            main_thread_dispatch=lambda fn, *args: fn(*args),
            on_snapshot_ui=_on_snap,
        )
        controller.start_clicked()
        controller.stop_clicked()
        # Re-entrant call inside _on_snap was ignored; engine.stop called once
        self.assertEqual(engine.stop_calls, 1)
        self.assertEqual(audio.stop_all_calls, 1)
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(controller.snapshot.active_notes, [])
        self.assertEqual(getattr(controller.snapshot, "queued_events", 0), 0)
        self.assertEqual(getattr(controller.snapshot, "lh_technique", "idle"), "idle")
        self.assertEqual(getattr(controller.snapshot, "rh_technique", "idle"), "idle")
        self.assertTrue(controller.start_enabled)
        self.assertFalse(controller.stop_enabled)

        # Repeated Stop when already idle is safe and idempotent
        controller.stop_clicked()
        controller.stop_clicked()
        self.assertEqual(controller.snapshot.status, "idle")
        self.assertEqual(reentrant_seen.count("stopping"), 3)

    def test_glib_idle_add_marshaling_from_worker_thread(self) -> None:
        engine = _MockEngine()
        received: list[str] = []
        done_evt = threading.Event()

        def _on_snap(snap: PianoStateSnapshot) -> None:
            received.append(snap.status)
            done_evt.set()

        controller = PianoUIController(
            engine=engine,
            config=self._make_config(),
            on_snapshot_ui=_on_snap,
        )

        worker = threading.Thread(
            target=lambda: controller.on_engine_state(
                PianoStateSnapshot(status="playing", current_stage="Strike")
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
    def test_gtk_window_and_canvas_when_display_available(self) -> None:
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
            application_id="ai.opencode.PianoDemo.Test",
            flags=Gio.ApplicationFlags.NON_UNIQUE,
        )
        app.register(None)
        engine = _MockEngine()
        audio = _MockAudio()
        win = PianoDemoWindow(application=app, config=cfg, engine=engine, audio=audio)
        self.assertIsInstance(win.piano_canvas, PianoCanvas)
        self.assertTrue(win.start_button.get_sensitive())
        self.assertFalse(win.stop_button.get_sensitive())
        self.assertEqual(win.bpm_label.get_text(), "—")
        self.assertEqual(win.clef_label.get_text(), "RH Treble / LH Bass")
        self.assertEqual(win.measure_label.get_text(), "M1 · 1")
        self.assertEqual(win.queue_label.get_text(), "Queue: 0t (0.0b)")

        win.start_button.emit("clicked")
        self.assertEqual(engine.start_calls, 1)
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())

        buffering_snap = PianoStateSnapshot(
            status="buffering",
            key_signature="D major",
            time_signature="3/4",
            bpm=120,
            lh_clef="Treble",
            rh_clef="Treble",
            queued_events=2,
            prebuffer_target=3,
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

        self.assertEqual(win.status_badge.get_text(), "Buffering (2/3)")
        self.assertTrue(win.status_badge.has_css_class("status-buffering"))
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())
        self.assertEqual(win.clef_label.get_text(), "RH Treble / LH Treble")
        self.assertEqual(win.queue_label.get_text(), "Buffer: 2/3")

        playing_snap = PianoStateSnapshot(
            status="playing",
            key_signature="D major",
            time_signature="3/4",
            bpm=120,
            lh_clef="Bass",
            rh_clef="Treble",
            queued_events=8,
            prebuffer_target=8,
            measure=2,
            beat=1.5,
            active_notes=[
                ActiveNote(
                    midi=62,
                    note_name="D4",
                    hand="RH",
                    finger=1,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=90,
                    articulation="legato",
                )
            ],
            current_stage="Strike & Polyphony",
        )
        setattr(playing_snap, "subdivision_index", 2)
        setattr(playing_snap, "subdivision_label", "1&")
        setattr(playing_snap, "lh_technique", "chord_roll")
        setattr(playing_snap, "rh_technique", "independent_fingers")
        setattr(playing_snap, "superposition_score", 0.91)
        setattr(playing_snap, "unresolved_tension_beats", 2)
        setattr(playing_snap, "superposition_retries", 1)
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
            if win.piano_canvas.snapshot.status == "playing" and len(win.controller.decision_history) == 1:
                break
            ctx.iteration(False)

        self.assertEqual(win.piano_canvas.snapshot.status, "playing")
        self.assertEqual(win.status_badge.get_text(), "Playing")
        self.assertTrue(win.status_badge.has_css_class("status-playing"))
        self.assertFalse(win.status_badge.has_css_class("status-buffering"))
        self.assertEqual(win.key_label.get_text(), "D major")
        self.assertEqual(win.bpm_label.get_text(), "120 BPM")
        self.assertEqual(win.clef_label.get_text(), "RH Treble / LH Bass")
        self.assertEqual(win.measure_label.get_text(), "M2 · 1&")
        self.assertEqual(win.queue_label.get_text(), "Queue: 8t (2.0b)")
        self.assertEqual(win.technique_label.get_text(), "LH: Roll · RH: Indep. Fingers")
        self.assertIn("Fit: 91%", win.stage_detail_label.get_text())
        self.assertIn("Tension: 2b", win.stage_detail_label.get_text())
        self.assertIn("Retries: 1", win.stage_detail_label.get_text())
        self.assertTrue(win._stage_labels["superposition"].has_css_class("stage-node-active"))
        self.assertIsNotNone(win.decision_feed_box.get_first_child())

        win.audio_switch.set_active(True)
        win.audio_switch.set_active(False)
        self.assertIn(False, audio.set_enabled_calls)

        # Queue a stale playing snapshot right before clicking Stop; it must be dropped
        stale_before_stop = PianoStateSnapshot(
            status="playing",
            measure=9,
            beat=4.0,
            queued_events=4,
            active_notes=[
                ActiveNote(
                    midi=64,
                    note_name="E4",
                    hand="RH",
                    finger=2,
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
        self.assertEqual(win.status_badge.get_text(), "Idle")
        self.assertEqual(win.technique_label.get_text(), "LH: Idle · RH: Idle")
        self.assertTrue(win.start_button.get_sensitive())
        self.assertFalse(win.stop_button.get_sensitive())

        # Second Start -> Stop cycle on live GTK4
        win.start_button.emit("clicked")
        self.assertEqual(engine.start_calls, 2)
        self.assertFalse(win.start_button.get_sensitive())
        self.assertTrue(win.stop_button.get_sensitive())

        second_play = PianoStateSnapshot(
            status="playing",
            key_signature="F major",
            time_signature="4/4",
            bpm=104,
            queued_events=2,
            prebuffer_target=3,
            measure=1,
            beat=1.0,
            active_notes=[
                ActiveNote(
                    midi=53,
                    note_name="F3",
                    hand="LH",
                    finger=5,
                    duration_beats=1.0,
                    remaining_beats=1.0,
                    velocity=82,
                    articulation="legato",
                )
            ],
            current_stage="Strike & Polyphony",
        )
        setattr(second_play, "lh_technique", "chord_block")
        setattr(second_play, "rh_technique", "single_note")
        win.controller.on_engine_state(second_play)
        for _ in range(30):
            if win.piano_canvas.snapshot.status == "playing":
                break
            ctx.iteration(False)
        self.assertEqual(win.technique_label.get_text(), "LH: Block Chord · RH: Melody")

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

            def run_sync(self, max_steps: int = 12) -> PianoStateSnapshot:
                self._on_state(
                    PianoStateSnapshot(
                        status="buffering",
                        lh_clef="Bass",
                        rh_clef="Treble",
                        queued_events=1,
                        prebuffer_target=3,
                    )
                )
                self._on_state(
                    PianoStateSnapshot(
                        status="buffering",
                        lh_clef="Bass",
                        rh_clef="Treble",
                        queued_events=1,
                        prebuffer_target=3,
                    )
                )
                self._on_state(
                    PianoStateSnapshot(
                        status="buffering",
                        lh_clef="Bass",
                        rh_clef="Treble",
                        queued_events=2,
                        prebuffer_target=3,
                    )
                )
                final = PianoStateSnapshot(
                    status="playing",
                    key_signature="G major",
                    time_signature="4/4",
                    bpm=108,
                    lh_clef="Bass",
                    rh_clef="Treble",
                    queued_events=3,
                    prebuffer_target=3,
                    measure=1,
                    beat=1.0,
                    active_notes=[
                        ActiveNote(
                            midi=67,
                            note_name="G4",
                            hand="RH",
                            finger=2,
                            duration_beats=1.0,
                            remaining_beats=1.0,
                            velocity=88,
                            articulation="legato",
                        )
                    ],
                )
                setattr(final, "subdivision_index", 2)
                setattr(final, "subdivision_label", "1&")
                setattr(final, "lh_technique", "chord_roll")
                setattr(final, "rh_technique", "independent_fingers")
                setattr(final, "superposition_score", 0.91)
                setattr(final, "unresolved_tension_beats", 2)
                setattr(final, "superposition_retries", 1)
                self._on_state(final)
                return PianoStateSnapshot(status="done", measure=1)

        buf = io.StringIO()
        with (
            mock.patch.object(main_mod, "load_config", return_value=cfg),
            mock.patch.object(main_mod, "SystemOneDecisionClient"),
            mock.patch.object(main_mod, "PianoAudioSynth"),
            mock.patch.object(main_mod, "PianoDecisionEngine", _StubEngine),
            mock.patch.object(sys, "stdout", buf),
        ):
            rc = main_mod.run_headless(None, max_steps=4)

        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertEqual(out.count("[Buffering 1/3"), 1)
        self.assertEqual(out.count("[Buffering 2/3"), 1)
        self.assertIn("[State M1 1& |", out)
        self.assertIn("Clefs=RH:Treble/LH:Bass", out)
        self.assertIn("Queue=3", out)
        self.assertIn("LH=chord_roll RH=independent_fingers | Fit=91% | Tension=2b | Retries=1", out)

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


if __name__ == "__main__":
    unittest.main()
