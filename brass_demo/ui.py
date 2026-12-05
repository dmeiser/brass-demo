"""GTK4 studio UI and testable controller for the Real-Time Brass Composition Studio."""

from __future__ import annotations

from collections import deque
from dataclasses import fields as dataclass_fields
from pathlib import Path
import threading
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from brass_demo.audio import BrassAudioSynth
from brass_demo.composition_scroll import CompositionScrollCanvas
from brass_demo.config import AppConfig, load_config
from brass_demo.decision_client import SystemOneDecisionClient
from brass_demo.decision_tree import BrassDecisionEngine
from brass_demo.models import (
    DecisionTraceEntry,
    BrassStateSnapshot,
)
try:
    from brass_demo.models import (
        BRASS_STYLE_OPTIONS,
        DEFAULT_STYLE_ID,
        get_style_spec,
        normalize_style_id,
    )
except ImportError:  # pragma: no cover - pre-merge fallback
    from dataclasses import dataclass as _dc

    @_dc(frozen=True)
    class _FallbackStyleSpec:
        id: str
        display_name: str
        guidance: str = ""
        key_pool: tuple[str, ...] = ()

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
    _FALLBACK_STYLE_MAP = {s.id: s for s in BRASS_STYLE_OPTIONS}

    def normalize_style_id(value: Optional[str]) -> str:
        raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        if not raw:
            return DEFAULT_STYLE_ID
        if raw in _FALLBACK_STYLE_MAP:
            return raw
        raise ValueError(f"Unknown brass style: {value!r}")

    def get_style_spec(style_id: Optional[str] = None) -> _FallbackStyleSpec:
        return _FALLBACK_STYLE_MAP[normalize_style_id(style_id)]
from brass_demo.brass_canvas import (
    DEFAULT_BRASS_INSTRUMENT_ID,
    BrassCanvas,
    format_style_label,
    get_brass_instrument_spec,
    list_brass_instruments,
    normalize_brass_instrument_id,
)

RUNNING_STATUSES = frozenset({"starting", "thinking", "buffering", "playing", "stopping"})
TERMINAL_OR_IDLE_STATUSES = frozenset({"idle", "done", "error"})

FLOWCHART_STAGES: List[Tuple[str, str]] = [
    ("setup", "Setup"),
    ("v1_rhythm", "Rhythm"),
    ("v1_notes", "Notes"),
    ("superposition", "Super-Positioning"),
    ("playback", "Playback"),
    ("ending", "Ending"),
]

STATUS_LABELS: Dict[str, str] = {
    "idle": "Idle",
    "starting": "Starting...",
    "thinking": "Thinking...",
    "buffering": "Buffering...",
    "playing": "Playing",
    "stopping": "Stopping...",
    "done": "Done",
    "error": "Error",
}

STUDIO_CSS = """
window.brass-studio {
    background-color: #0d1117;
    color: #e6edf3;
}
.studio-header {
    background-color: #161b22;
    border: 1px solid #262f3d;
    border-radius: 10px;
    padding: 10px 14px;
}
.studio-title {
    font-size: 15px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: 0.6px;
}
.studio-subtitle {
    font-size: 11px;
    color: #8b949e;
}
button.btn-start {
    background-image: none;
    background-color: #16a34a;
    color: #ffffff;
    font-weight: 700;
    border-radius: 8px;
    padding: 8px 18px;
    border: 1px solid #22c55e;
}
button.btn-start:hover:not(:disabled) {
    background-color: #15803d;
}
button.btn-start:disabled {
    background-color: #1b2822;
    color: #5b7565;
    border-color: #24362c;
}
button.btn-stop {
    background-image: none;
    background-color: #dc2626;
    color: #ffffff;
    font-weight: 700;
    border-radius: 8px;
    padding: 8px 18px;
    border: 1px solid #ef4444;
}
button.btn-stop:hover:not(:disabled) {
    background-color: #b91c1c;
}
button.btn-stop:disabled {
    background-color: #2a1c20;
    color: #7c585e;
    border-color: #3a2429;
}
.instrument-dropdown,
.style-dropdown {
    background-color: #0f141c;
    color: #f8fafc;
    border: 1px solid #d97706;
    border-radius: 8px;
    font-weight: 700;
}
.style-dropdown {
    border-color: #38bdf8;
}
.telemetry-pill {
    background-color: #0f141c;
    border: 1px solid #263041;
    border-radius: 7px;
    padding: 4px 10px;
}
.telemetry-key {
    font-size: 10px;
    color: #7d8590;
    font-weight: 700;
}
.telemetry-val {
    font-size: 12px;
    color: #e2e8f0;
    font-weight: 700;
}
.technique-pill {
    background-color: #161f2e;
    border: 1px solid #2b384d;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 700;
    color: #cbd5e1;
}
.status-badge {
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 800;
}
.status-idle {
    background-color: #1f2937;
    color: #cbd5e1;
    border: 1px solid #374151;
}
.status-starting, .status-thinking {
    background-color: #172554;
    color: #93c5fd;
    border: 1px solid #3b82f6;
}
.status-buffering {
    background-color: #2e1065;
    color: #d8b4fe;
    border: 1px solid #a855f7;
}
.status-playing {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #10b981;
}
.status-stopping {
    background-color: #451a03;
    color: #fcd34d;
    border: 1px solid #f59e0b;
}
.status-done {
    background-color: #1e293b;
    color: #38bdf8;
    border: 1px solid #0ea5e9;
}
.status-error {
    background-color: #450a0a;
    color: #fca5a5;
    border: 1px solid #ef4444;
}
.error-banner {
    background-color: #450a0a;
    border: 1px solid #ef4444;
    border-radius: 8px;
    padding: 8px 12px;
    color: #fecaca;
    font-weight: 600;
}
.brass-frame {
    background-color: #11151d;
    border: 1px solid #262f3d;
    border-radius: 10px;
    padding: 6px;
}
.decision-panel {
    background-color: #131820;
    border: 1px solid #262f3d;
    border-radius: 10px;
    padding: 12px;
}
.panel-heading {
    font-size: 13px;
    font-weight: 800;
    color: #f1f5f9;
    letter-spacing: 0.4px;
}
.stage-node {
    background-color: #1a212d;
    border: 1px solid #2b3648;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #8b949e;
}
.stage-node-active {
    background-color: #172554;
    border: 1px solid #38bdf8;
    color: #e0f2fe;
    font-weight: 800;
}
.stage-arrow {
    color: #475569;
    font-weight: 700;
}
.trace-card {
    background-color: #181f2a;
    border: 1px solid #273142;
    border-radius: 8px;
    padding: 8px 12px;
}
.trace-stage {
    background-color: #1e293b;
    color: #38bdf8;
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 800;
}
.trace-question {
    font-size: 12px;
    font-weight: 700;
    color: #e2e8f0;
}
.trace-choice {
    font-size: 12px;
    font-weight: 800;
    color: #fbbf24;
}
.trace-confidence {
    font-size: 11px;
    font-weight: 700;
    color: #34d399;
}
.trace-probs {
    font-size: 11px;
    color: #94a3b8;
}
"""


def status_display_text(
    status: str,
    queued_events: Optional[int] = None,
    prebuffer_target: Optional[int] = None,
) -> str:
    """Return a user-friendly status badge label."""
    key = (status or "idle").strip().lower()
    if (
        key == "buffering"
        and queued_events is not None
        and prebuffer_target is not None
        and prebuffer_target > 0
    ):
        return f"Buffering ({max(0, int(queued_events))}/{int(prebuffer_target)})"
    return STATUS_LABELS.get(key, key.capitalize())


def format_clefs_text(v1_clef: str = "Bass") -> str:
    """Format active clef for the telemetry strip."""
    v1 = (v1_clef or "Bass").strip() or "Bass"
    return v1


def format_position_text(
    measure: int,
    beat: float = 1.0,
    subdivision_label: Optional[str] = None,
) -> str:
    """Format measure and 16th-note subdivision position (falling back to beat float)."""
    sub = str(subdivision_label or "").strip()
    if sub:
        return f"M{int(measure)} · {sub}"
    return f"M{int(measure)} · B{float(beat):.1f}"


def format_queue_text(
    status: str = "idle",
    queued_events: int = 0,
    prebuffer_target: int = 8,
    tick_beats: float = 0.25,
) -> str:
    """Format playback queue depth in 16th-note ticks + beats, or pre-buffer progress."""
    norm = (status or "idle").strip().lower()
    queued = max(0, int(queued_events))
    target = max(1, int(prebuffer_target))
    if norm == "buffering":
        return f"Buffer: {queued}/{target}"
    beats = queued * max(0.0, float(tick_beats))
    return f"Queue: {queued}t ({beats:.1f}b)"


def format_voices_style_text(
    v1_style: Optional[str] = "idle",
) -> str:
    """Format the solo brass composition style concisely for the studio UI."""
    v1_lbl = format_style_label(v1_style, compact=False)
    return f"Solo: {v1_lbl}"


def format_stage_detail_text(
    current_stage: Optional[Any] = "Idle",
    v1_style: Optional[str] = "idle",
    superposition_score: float = 0.0,
    unresolved_tension_beats: int = 0,
    superposition_retries: int = 0,
    snapshot: Optional[Any] = None,
) -> str:
    """Format the stage detail subtitle, including solo style, Super-Positioning fit, tension, and retries."""
    if current_stage is not None and not isinstance(current_stage, str) and hasattr(current_stage, "current_stage"):
        snapshot = current_stage
        current_stage = getattr(snapshot, "current_stage", "Idle")
        v1_style = getattr(snapshot, "v1_style", v1_style)
        superposition_score = getattr(snapshot, "superposition_score", superposition_score)

    if snapshot is not None:
        if not unresolved_tension_beats:
            raw_t = getattr(snapshot, "unresolved_tension_beats", 0)
            unresolved_tension_beats = 0 if raw_t is None else int(raw_t)
        if not superposition_retries:
            raw_r = getattr(snapshot, "superposition_retries", 0)
            superposition_retries = 0 if raw_r is None else int(raw_r)
        if not superposition_score:
            raw_s = getattr(snapshot, "superposition_score", 0.0)
            superposition_score = 0.0 if raw_s is None else float(raw_s)

    stage_lbl = (str(current_stage or "Idle")).strip() or "Idle"
    score = float(superposition_score or 0.0)
    tension = int(unresolved_tension_beats or 0)
    retries = int(superposition_retries or 0)

    parts = [f"Stage: {stage_lbl}"]
    if score > 0.0:
        v1_lbl = format_style_label(v1_style, compact=True)
        parts.extend([f"Solo: {v1_lbl}", f"Fit: {score:.0%}"])
    if tension > 0:
        parts.append(f"Tension: {tension}b")
    if retries > 0:
        parts.append(f"Retries: {retries}")
    return " · ".join(parts)


def _make_snapshot(**kwargs: Any) -> BrassStateSnapshot:
    """Construct a BrassStateSnapshot safely across fields."""
    supported = {f.name for f in dataclass_fields(BrassStateSnapshot)}
    filtered = {k: v for k, v in kwargs.items() if k in supported}
    snap = BrassStateSnapshot(**filtered)
    for k, v in kwargs.items():
        if k not in supported:
            setattr(snap, k, v)
    return snap


def match_flowchart_stage(stage_text: str) -> str:
    """Map an arbitrary composition stage/trace label onto one of FLOWCHART_STAGES keys."""
    s = (stage_text or "").strip().lower()
    if not s or "idle" in s:
        return ""
    if any(
        tok in s
        for tok in ("superposition", "super-position", "sound good", "make sense", "makes sense", "candidate")
    ):
        return "superposition"
    if any(
        tok in s
        for tok in ("setup", "prep", "start", "init", "key", "tempo", "clef", "dynamic", "pickup", "buffer")
    ):
        return "setup"
    if "v1" in s or "rhythm" in s or "mask" in s:
        if any(tok in s for tok in ("rhythm", "mask")):
            return "v1_rhythm"
        return "v1_notes"
    if any(tok in s for tok in ("play", "strike", "release", "hold", "playback")):
        return "playback"
    if any(tok in s for tok in ("end", "done", "complete", "finish", "next", "form")):
        return "ending"
    return "v1_notes"


def format_probabilities(probabilities: Optional[Dict[str, float]], top_k: int = 3) -> str:
    """Format top probabilities concisely for display."""
    if not probabilities:
        return ""
    sorted_items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return " · ".join(f"{name}: {prob * 100:.0f}%" for name, prob in sorted_items)


def compute_button_states(status: str, engine_running: bool) -> Tuple[bool, bool]:
    """Compute (start_enabled, stop_enabled) sensitivity states."""
    norm = (status or "idle").strip().lower()
    is_active = engine_running or norm in RUNNING_STATUSES
    start_enabled = (norm in TERMINAL_OR_IDLE_STATUSES) and not engine_running
    stop_enabled = is_active
    return start_enabled, stop_enabled


def _glib_dispatch(fn: Callable[..., Any], *args: Any) -> int:
    """Schedule a one-shot callback on the GTK main loop via GLib.idle_add."""
    def _runner() -> bool:
        fn(*args)
        return GLib.SOURCE_REMOVE

    return GLib.idle_add(_runner)


class BrassUIController:
    """Thread-safe controller managing engine Start/Stop, audio toggle, and UI state."""

    def __init__(
        self,
        engine: Any = None,
        config: Optional[AppConfig] = None,
        audio: Optional[BrassAudioSynth] = None,
        main_thread_dispatch: Optional[Callable[..., Any]] = None,
        on_snapshot_ui: Optional[Callable[[BrassStateSnapshot], None]] = None,
        on_decision_ui: Optional[Callable[[DecisionTraceEntry], None]] = None,
        on_controls_ui: Optional[Callable[[bool, bool], None]] = None,
        max_history: int = 60,
    ) -> None:
        self.engine = engine
        self.config = config
        self.audio = audio
        self._dispatch = main_thread_dispatch or _glib_dispatch
        self.on_snapshot_ui = on_snapshot_ui
        self.on_decision_ui = on_decision_ui
        self.on_controls_ui = on_controls_ui

        self._gen_lock = threading.Lock()
        self._session_gen: int = 0
        self._stopping: bool = False
        init_inst = normalize_brass_instrument_id(
            getattr(config, "instrument", DEFAULT_BRASS_INSTRUMENT_ID)
            if config is not None
            else DEFAULT_BRASS_INSTRUMENT_ID
        )
        init_spec = get_brass_instrument_spec(init_inst)
        self.instrument: str = init_spec.id
        init_style = normalize_style_id(
            getattr(config, "style", DEFAULT_STYLE_ID)
            if config is not None
            else DEFAULT_STYLE_ID
        )
        init_style_spec = get_style_spec(init_style)
        self.style: str = init_style_spec.id
        self.snapshot = _make_snapshot(
            status="idle",
            instrument=init_spec.id,
            style=init_style_spec.id,
            bpm=0,
            queued_events=0,
            prebuffer_target=8,
            subdivision_index=0,
            subdivision_label="1",
            playhead_tick=0,
            v1_clef=init_spec.default_clef,
            v1_style="idle",
            v1_active_count=0,
            v1_max_notes=1,
        )
        self.decision_history: Deque[DecisionTraceEntry] = deque(maxlen=max_history)
        self.active_stage_key: str = ""
        self.audio_enabled: bool = config.audio_enabled if config is not None else True
        self.start_enabled: bool = True
        self.stop_enabled: bool = False

    @property
    def session_gen(self) -> int:
        """Current monotonically increasing Start/Stop session generation."""
        with self._gen_lock:
            return self._session_gen

    def bind_engine(self, engine: Any) -> None:
        """Attach the BrassDecisionEngine after construction."""
        self.engine = engine
        if self.engine is not None and hasattr(self.engine, "set_instrument"):
            try:
                self.engine.set_instrument(self.instrument)
            except Exception:
                pass
        if self.engine is not None and hasattr(self.engine, "set_style"):
            try:
                self.engine.set_style(self.style)
            except Exception:
                pass
        self._refresh_button_states()

    def set_style(self, style_id: Optional[str]) -> str:
        """Select the active musical style (random or a concrete style ID)."""
        spec = get_style_spec(style_id)
        self.style = spec.id
        if self.config is not None and hasattr(self.config, "style"):
            self.config.style = spec.id
        if self.engine is not None and hasattr(self.engine, "set_style"):
            try:
                self.engine.set_style(spec.id)
            except Exception:
                pass
        if not self._is_engine_running():
            idle_snap = _make_snapshot(
                status=self.snapshot.status if self.snapshot.status in TERMINAL_OR_IDLE_STATUSES else "idle",
                instrument=self.instrument,
                style=spec.id,
                key_signature=self.snapshot.key_signature,
                time_signature=self.snapshot.time_signature,
                bpm=0,
                v1_clef=str(getattr(self.snapshot, "v1_clef", "Bass") or "Bass"),
                active_notes=[],
                scroll_notes=[],
                abc_score="",
                playhead_tick=0,
                v1_active_count=0,
                v1_max_notes=1,
                subdivision_index=0,
                subdivision_label="1",
                queued_events=0,
                v1_style="idle",
                current_stage=self.snapshot.current_stage,
            )
            self._apply_snapshot_on_main(idle_snap)
        return spec.id

    def set_instrument(self, instrument_id: Optional[str]) -> str:
        """Select the active brass instrument (tuba, euphonium, trumpet)."""
        spec = get_brass_instrument_spec(instrument_id)
        self.instrument = spec.id
        if self.config is not None and hasattr(self.config, "instrument"):
            self.config.instrument = spec.id
        if self.audio is not None and hasattr(self.audio, "set_instrument"):
            try:
                self.audio.set_instrument(spec.id)
            except Exception:
                pass
        if self.engine is not None and hasattr(self.engine, "set_instrument"):
            try:
                self.engine.set_instrument(spec.id)
            except Exception:
                pass
        if not self._is_engine_running():
            idle_snap = _make_snapshot(
                status=self.snapshot.status if self.snapshot.status in TERMINAL_OR_IDLE_STATUSES else "idle",
                instrument=spec.id,
                style=self.style,
                key_signature=self.snapshot.key_signature,
                time_signature=self.snapshot.time_signature,
                bpm=0,
                v1_clef=spec.default_clef,
                active_notes=[],
                scroll_notes=[],
                abc_score="",
                playhead_tick=0,
                v1_active_count=0,
                v1_max_notes=1,
                subdivision_index=0,
                subdivision_label="1",
                queued_events=0,
                v1_style="idle",
                current_stage=self.snapshot.current_stage,
            )
            self._apply_snapshot_on_main(idle_snap)
        return spec.id

    def _is_engine_running(self) -> bool:
        if self.engine is None:
            return False
        try:
            return bool(self.engine.is_running())
        except Exception:
            return False

    def _refresh_button_states(self) -> None:
        start_en, stop_en = compute_button_states(
            self.snapshot.status,
            self._is_engine_running(),
        )
        self.start_enabled = start_en
        self.stop_enabled = stop_en
        if self.on_controls_ui is not None:
            self.on_controls_ui(start_en, stop_en)

    def _apply_snapshot_on_main(self, snapshot: BrassStateSnapshot) -> None:
        self.snapshot = snapshot
        stage_src = snapshot.current_stage or (
            snapshot.last_decision.stage if snapshot.last_decision else ""
        )
        self.active_stage_key = match_flowchart_stage(stage_src)
        self._refresh_button_states()
        if self.on_snapshot_ui is not None:
            self.on_snapshot_ui(snapshot)

    def _apply_decision_on_main(self, entry: DecisionTraceEntry) -> None:
        self.decision_history.appendleft(entry)
        mapped = match_flowchart_stage(entry.stage)
        if mapped:
            self.active_stage_key = mapped
        if self.on_decision_ui is not None:
            self.on_decision_ui(entry)

    def _apply_snapshot_if_current(self, gen: int, snapshot: BrassStateSnapshot) -> None:
        """Drop stale worker snapshots whose session_gen no longer matches."""
        with self._gen_lock:
            if gen != self._session_gen or self._stopping:
                return
        self._apply_snapshot_on_main(snapshot)

    def _apply_decision_if_current(self, gen: int, entry: DecisionTraceEntry) -> None:
        """Drop stale worker decisions whose session_gen no longer matches."""
        with self._gen_lock:
            if gen != self._session_gen or self._stopping:
                return
        self._apply_decision_on_main(entry)

    def on_engine_state(self, snapshot: BrassStateSnapshot) -> None:
        """Engine callback (any thread): marshals state snapshot to the GTK main thread."""
        with self._gen_lock:
            if self._stopping:
                return
            gen = self._session_gen
        self._dispatch(self._apply_snapshot_if_current, gen, snapshot)

    def on_engine_decision(self, entry: DecisionTraceEntry) -> None:
        """Engine callback (any thread): marshals decision trace entry to GTK main thread."""
        with self._gen_lock:
            if self._stopping:
                return
            gen = self._session_gen
        self._dispatch(self._apply_decision_if_current, gen, entry)

    def start_clicked(self) -> None:
        """Start button handler: starts engine and updates sensitivity."""
        if self._stopping or self.engine is None or self._is_engine_running():
            return
        with self._gen_lock:
            self._session_gen += 1
        starting_snap = _make_snapshot(
            status="starting",
            instrument=self.instrument,
            style=self.style,
            key_signature=self.snapshot.key_signature,
            time_signature=self.snapshot.time_signature,
            bpm=0,
            v1_clef=str(getattr(self.snapshot, "v1_clef", "Bass") or "Bass"),
            measure=1,
            beat=1.0,
            subdivision_index=0,
            subdivision_label="1",
            playhead_tick=0,
            active_notes=[],
            scroll_notes=[],
            abc_score="",
            queued_events=0,
            v1_active_count=0,
            v1_max_notes=1,
            v1_style="idle",
            current_stage="Setup",
        )
        self._apply_snapshot_on_main(starting_snap)
        # Immediately disable Start / enable Stop while engine boots
        self.start_enabled = False
        self.stop_enabled = True
        if self.on_controls_ui is not None:
            self.on_controls_ui(False, True)
        try:
            self.engine.start()
        except Exception as exc:
            err_snap = _make_snapshot(
                status="error",
                key_signature=self.snapshot.key_signature,
                time_signature=self.snapshot.time_signature,
                bpm=self.snapshot.bpm,
                queued_events=0,
                v1_style="idle",
                current_stage="Error",
                error_message=str(exc),
            )
            self._apply_snapshot_on_main(err_snap)

    def stop_clicked(self) -> None:
        """Stop button handler: idempotently stops engine, halts audio, and resets to idle."""
        if self._stopping:
            return
        self._stopping = True
        try:
            with self._gen_lock:
                self._session_gen += 1

            if self.engine is not None:
                stopping_snap = _make_snapshot(
                    status="stopping",
                    instrument=self.instrument,
                    style=self.style,
                    key_signature=self.snapshot.key_signature,
                    time_signature=self.snapshot.time_signature,
                    bpm=self.snapshot.bpm,
                    v1_clef=str(getattr(self.snapshot, "v1_clef", "Bass") or "Bass"),
                    measure=self.snapshot.measure,
                    beat=self.snapshot.beat,
                    subdivision_index=int(getattr(self.snapshot, "subdivision_index", 0) or 0),
                    subdivision_label=str(getattr(self.snapshot, "subdivision_label", "1") or "1"),
                    playhead_tick=int(getattr(self.snapshot, "playhead_tick", 0) or 0),
                    active_notes=list(self.snapshot.active_notes),
                    scroll_notes=list(getattr(self.snapshot, "scroll_notes", []) or []),
                    abc_score=str(getattr(self.snapshot, "abc_score", "") or ""),
                    v1_active_count=int(getattr(self.snapshot, "v1_active_count", 0) or 0),
                    v1_max_notes=int(getattr(self.snapshot, "v1_max_notes", 1) or 1),
                    v1_style=str(getattr(self.snapshot, "v1_style", "idle") or "idle"),
                    queued_events=0,
                    current_stage="Stopping",
                    last_decision=self.snapshot.last_decision,
                )
                self._apply_snapshot_on_main(stopping_snap)
                try:
                    self.engine.stop()
                except Exception:
                    pass

            if self.audio is not None:
                try:
                    self.audio.stop_all()
                except Exception:
                    pass

            idle_snap = _make_snapshot(
                status="idle",
                instrument=self.instrument,
                style=self.style,
                key_signature=self.snapshot.key_signature,
                time_signature=self.snapshot.time_signature,
                bpm=0,
                v1_clef=str(getattr(self.snapshot, "v1_clef", "Bass") or "Bass"),
                active_notes=[],
                scroll_notes=[],
                abc_score="",
                playhead_tick=0,
                v1_active_count=0,
                v1_max_notes=1,
                subdivision_index=0,
                subdivision_label="1",
                queued_events=0,
                v1_style="idle",
                current_stage="Idle",
            )
            self._apply_snapshot_on_main(idle_snap)
        finally:
            self._stopping = False

    def set_audio_enabled(self, enabled: bool) -> None:
        """Toggle synthesizer audio output."""
        self.audio_enabled = bool(enabled)
        if self.audio is not None:
            self.audio.set_enabled(self.audio_enabled)

    def handle_close(self) -> None:
        """Clean shutdown when the window closes."""
        with self._gen_lock:
            self._session_gen += 1
        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
        if self.audio is not None:
            try:
                self.audio.stop_all()
            except Exception:
                pass
            if hasattr(self.audio, "close"):
                try:
                    self.audio.close()
                except Exception:
                    pass


class BrassDemoWindow(Gtk.ApplicationWindow):
    """Main GTK4 window housing brass instrument selector, controls, Composition Scroll, range keyboard, and Decision Panel."""

    def __init__(
        self,
        application: Gtk.Application,
        config: Optional[AppConfig] = None,
        config_path: Optional[Path | str] = None,
        engine: Optional[BrassDecisionEngine] = None,
        audio: Optional[BrassAudioSynth] = None,
        instrument: Optional[str] = None,
        style: Optional[str] = None,
    ) -> None:
        super().__init__(application=application, title="Real-Time Brass Composition Studio")
        self.set_default_size(1340, 860)
        self.add_css_class("brass-studio")
        self._apply_css()

        self.config: AppConfig = config or load_config(config_path)
        if instrument is not None and str(instrument).strip():
            self.config.instrument = normalize_brass_instrument_id(instrument)
        if style is not None and str(style).strip():
            self.config.style = normalize_style_id(style)
        init_inst = normalize_brass_instrument_id(
            getattr(self.config, "instrument", DEFAULT_BRASS_INSTRUMENT_ID)
        )
        if audio is None:
            try:
                self.audio: BrassAudioSynth = BrassAudioSynth(
                    enabled=self.config.audio_enabled,
                    instrument=init_inst,
                )
            except TypeError:
                self.audio = BrassAudioSynth(enabled=self.config.audio_enabled)
        else:
            self.audio = audio

        self.controller = BrassUIController(
            engine=None,
            config=self.config,
            audio=self.audio,
            on_snapshot_ui=self._render_snapshot,
            on_decision_ui=self._append_decision_row,
            on_controls_ui=self._apply_control_sensitivity,
        )

        self._stage_labels: Dict[str, Gtk.Label] = {}
        self._instrument_specs = list(list_brass_instruments())
        self._syncing_instrument_ui: bool = False
        self._style_specs = list(BRASS_STYLE_OPTIONS)
        self._syncing_style_ui: bool = False
        self._build_ui()

        if engine is None:
            client = SystemOneDecisionClient(self.config)
            engine = BrassDecisionEngine(
                client=client,
                audio=self.audio,
                config=self.config,
                on_state=self.controller.on_engine_state,
                on_decision=self.controller.on_engine_decision,
            )
        self.engine = engine
        self.controller.bind_engine(self.engine)
        self.connect("close-request", self._on_close_request)
        self._render_snapshot(self.controller.snapshot)

    def _apply_css(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_string(STUDIO_CSS)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display,
                provider,
                Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
            )

    def _make_telemetry_pill(self, title: str, initial_val: str) -> Tuple[Gtk.Box, Gtk.Label]:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
        box.add_css_class("telemetry-pill")
        k_lbl = Gtk.Label(label=title)
        k_lbl.add_css_class("telemetry-key")
        k_lbl.set_xalign(0.0)
        v_lbl = Gtk.Label(label=initial_val)
        v_lbl.add_css_class("telemetry-val")
        v_lbl.set_xalign(0.0)
        box.append(k_lbl)
        box.append(v_lbl)
        return box, v_lbl

    def _build_ui(self) -> None:
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        root.set_margin_top(12)
        root.set_margin_bottom(12)
        root.set_margin_start(14)
        root.set_margin_end(14)
        self.set_child(root)

        # 1. Header / Transport & Telemetry Bar
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        header.add_css_class("studio-header")

        title_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        title_lbl = Gtk.Label(label="BRASS COMPOSITION STUDIO")
        title_lbl.add_css_class("studio-title")
        title_lbl.set_xalign(0.0)
        subtitle_lbl = Gtk.Label(label=f"System One · {self.config.model}")
        subtitle_lbl.add_css_class("studio-subtitle")
        subtitle_lbl.set_xalign(0.0)
        title_box.append(title_lbl)
        title_box.append(subtitle_lbl)
        header.append(title_box)

        # Brass instrument selector (Tuba default, Euphonium, Trumpet)
        inst_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        inst_box.add_css_class("telemetry-pill")
        inst_lbl = Gtk.Label(label="INSTRUMENT")
        inst_lbl.add_css_class("telemetry-key")
        inst_lbl.set_xalign(0.0)
        inst_names = Gtk.StringList.new([spec.display_name for spec in self._instrument_specs])
        self.instrument_dropdown = Gtk.DropDown(model=inst_names)
        self.instrument_dropdown.add_css_class("instrument-dropdown")
        init_idx = next(
            (i for i, spec in enumerate(self._instrument_specs) if spec.id == self.controller.instrument),
            0,
        )
        self.instrument_dropdown.set_selected(init_idx)
        self.instrument_dropdown.connect("notify::selected", self._on_instrument_selected)
        inst_box.append(inst_lbl)
        inst_box.append(self.instrument_dropdown)
        header.append(inst_box)

        # Musical style selector (Random default, or specific brass style)
        style_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        style_box.add_css_class("telemetry-pill")
        style_lbl = Gtk.Label(label="STYLE")
        style_lbl.add_css_class("telemetry-key")
        style_lbl.set_xalign(0.0)
        style_names = Gtk.StringList.new([spec.display_name for spec in self._style_specs])
        self.style_dropdown = Gtk.DropDown(model=style_names)
        self.style_dropdown.add_css_class("style-dropdown")
        init_style_idx = next(
            (i for i, spec in enumerate(self._style_specs) if spec.id == self.controller.style),
            0,
        )
        self.style_dropdown.set_selected(init_style_idx)
        self.style_dropdown.connect("notify::selected", self._on_style_selected)
        style_box.append(style_lbl)
        style_box.append(self.style_dropdown)
        header.append(style_box)

        # Prominent Start & Stop buttons
        self.start_button = Gtk.Button(label="▶  Start")
        self.start_button.add_css_class("btn-start")
        self.start_button.connect("clicked", lambda _b: self.controller.start_clicked())
        header.append(self.start_button)

        self.stop_button = Gtk.Button(label="■  Stop")
        self.stop_button.add_css_class("btn-stop")
        self.stop_button.set_sensitive(False)
        self.stop_button.connect("clicked", lambda _b: self.controller.stop_clicked())
        header.append(self.stop_button)

        self.status_badge = Gtk.Label(label="Idle")
        self.status_badge.add_css_class("status-badge")
        self.status_badge.add_css_class("status-idle")
        header.append(self.status_badge)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        header.append(spacer)

        # Telemetry pills (range is shown on the Brass Canvas register bar; model in subtitle)
        init_spec = get_brass_instrument_spec(self.controller.instrument)
        key_pill, self.key_label = self._make_telemetry_pill("KEY", "C major")
        meter_pill, self.meter_label = self._make_telemetry_pill("METER", "4/4")
        bpm_pill, self.bpm_label = self._make_telemetry_pill("TEMPO", "—")
        clef_pill, self.clef_label = self._make_telemetry_pill(
            "CLEF",
            format_clefs_text(init_spec.default_clef),
        )
        measure_pill, self.measure_label = self._make_telemetry_pill("POS", "M1 · 1")
        queue_pill, self.queue_label = self._make_telemetry_pill("QUEUE", "Queue: 0t (0.0b)")

        for pill in (
            key_pill,
            meter_pill,
            bpm_pill,
            clef_pill,
            measure_pill,
            queue_pill,
        ):
            header.append(pill)

        # Audio toggle
        audio_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        audio_box.add_css_class("telemetry-pill")
        audio_lbl = Gtk.Label(label="Audio")
        audio_lbl.add_css_class("telemetry-val")
        self.audio_switch = Gtk.Switch()
        self.audio_switch.set_active(self.config.audio_enabled)
        self.audio_switch.set_valign(Gtk.Align.CENTER)
        self.audio_switch.connect("notify::active", self._on_audio_toggled)
        audio_box.append(audio_lbl)
        audio_box.append(self.audio_switch)
        header.append(audio_box)

        root.append(header)

        # 2. Error banner (hidden unless status == "error")
        self.error_banner = Gtk.Label(label="")
        self.error_banner.add_css_class("error-banner")
        self.error_banner.set_xalign(0.0)
        self.error_banner.set_wrap(True)
        self.error_banner.set_visible(False)
        root.append(self.error_banner)

        # 3. Live Composition Scroll directly above the Brass Instrument Canvas
        scroll_frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        scroll_frame.add_css_class("brass-frame")
        self.composition_scroll = CompositionScrollCanvas(self.controller.snapshot)
        scroll_frame.append(self.composition_scroll)
        root.append(scroll_frame)

        # 4. Live Brass Instrument Canvas
        brass_frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        brass_frame.add_css_class("brass-frame")
        self.brass_canvas = BrassCanvas(self.controller.snapshot)
        brass_frame.append(self.brass_canvas)
        root.append(brass_frame)

        # 5. Live Decision Tree Panel
        decision_panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        decision_panel.add_css_class("decision-panel")
        decision_panel.set_vexpand(True)

        stage_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        panel_title = Gtk.Label(label="LIVE DECISION TREE")
        panel_title.add_css_class("panel-heading")
        panel_title.set_xalign(0.0)
        stage_header.append(panel_title)

        self.stage_detail_label = Gtk.Label(label="Stage: Idle")
        self.stage_detail_label.add_css_class("studio-subtitle")
        self.stage_detail_label.set_xalign(0.0)
        stage_header.append(self.stage_detail_label)

        decision_panel.append(stage_header)

        # Flowchart Stage Pipeline bar
        pipeline_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        for idx, (stage_key, stage_label) in enumerate(FLOWCHART_STAGES):
            if idx > 0:
                arrow = Gtk.Label(label="→")
                arrow.add_css_class("stage-arrow")
                pipeline_box.append(arrow)
            node_lbl = Gtk.Label(label=stage_label)
            node_lbl.add_css_class("stage-node")
            self._stage_labels[stage_key] = node_lbl
            pipeline_box.append(node_lbl)
        decision_panel.append(pipeline_box)

        # Scrollable feed of DecisionTraceEntry items
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_vexpand(True)
        scrolled.set_hexpand(True)
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        self.decision_feed_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        scrolled.set_child(self.decision_feed_box)
        decision_panel.append(scrolled)

        root.append(decision_panel)

    def _on_audio_toggled(self, switch: Gtk.Switch, _pspec: Any) -> None:
        self.controller.set_audio_enabled(switch.get_active())

    def _on_instrument_selected(self, dropdown: Gtk.DropDown, _pspec: Any) -> None:
        if self._syncing_instrument_ui:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._instrument_specs):
            self.controller.set_instrument(self._instrument_specs[idx].id)

    def _on_style_selected(self, dropdown: Gtk.DropDown, _pspec: Any) -> None:
        if self._syncing_style_ui:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._style_specs):
            self.controller.set_style(self._style_specs[idx].id)

    def _on_close_request(self, _window: Gtk.Window) -> bool:
        self.controller.handle_close()
        if (
            self.audio is not None
            and self.controller.audio is not self.audio
            and hasattr(self.audio, "close")
        ):
            try:
                self.audio.close()
            except Exception:
                pass
        return False

    def _apply_control_sensitivity(self, start_enabled: bool, stop_enabled: bool) -> None:
        self.start_button.set_sensitive(start_enabled)
        self.stop_button.set_sensitive(stop_enabled)
        if hasattr(self, "instrument_dropdown"):
            self.instrument_dropdown.set_sensitive(start_enabled)
        if hasattr(self, "style_dropdown"):
            self.style_dropdown.set_sensitive(start_enabled)

    def _render_snapshot(self, snapshot: BrassStateSnapshot) -> None:
        self.composition_scroll.update_snapshot(snapshot)
        self.brass_canvas.update_snapshot(snapshot)

        snap_inst = normalize_brass_instrument_id(
            getattr(snapshot, "instrument", self.controller.instrument)
        )
        target_idx = next(
            (i for i, s in enumerate(self._instrument_specs) if s.id == snap_inst),
            0,
        )
        if int(self.instrument_dropdown.get_selected()) != target_idx:
            self._syncing_instrument_ui = True
            try:
                self.instrument_dropdown.set_selected(target_idx)
            finally:
                self._syncing_instrument_ui = False

        snap_style = normalize_style_id(
            getattr(snapshot, "style", self.controller.style)
        )
        style_idx = next(
            (i for i, s in enumerate(self._style_specs) if s.id == snap_style),
            0,
        )
        if hasattr(self, "style_dropdown") and int(self.style_dropdown.get_selected()) != style_idx:
            self._syncing_style_ui = True
            try:
                self.style_dropdown.set_selected(style_idx)
            finally:
                self._syncing_style_ui = False

        v1_clef = str(getattr(snapshot, "v1_clef", "Bass") or "Bass")
        v1_style = str(getattr(snapshot, "v1_style", "idle") or "idle")
        raw_queued = getattr(snapshot, "queued_events", 0)
        queued_events = 0 if raw_queued is None else int(raw_queued)
        raw_target = getattr(snapshot, "prebuffer_target", 8)
        prebuffer_target = 8 if raw_target is None else int(raw_target)

        # Update status badge
        for cls in (
            "status-idle",
            "status-starting",
            "status-thinking",
            "status-buffering",
            "status-playing",
            "status-stopping",
            "status-done",
            "status-error",
        ):
            self.status_badge.remove_css_class(cls)
        norm_status = (snapshot.status or "idle").strip().lower()
        self.status_badge.add_css_class(f"status-{norm_status}")
        self.status_badge.set_text(
            status_display_text(norm_status, queued_events, prebuffer_target)
        )

        # Update telemetry labels
        self.key_label.set_text(snapshot.key_signature or "C major")
        self.meter_label.set_text(snapshot.time_signature or "4/4")
        self.bpm_label.set_text(f"{snapshot.bpm} BPM" if (snapshot.bpm or 0) > 0 else "—")
        self.clef_label.set_text(format_clefs_text(v1_clef))
        sub_label = getattr(snapshot, "subdivision_label", None)
        self.measure_label.set_text(
            format_position_text(snapshot.measure, snapshot.beat, sub_label)
        )
        self.queue_label.set_text(
            format_queue_text(norm_status, queued_events, prebuffer_target)
        )
        raw_score = getattr(snapshot, "superposition_score", 0.0)
        superposition_score = 0.0 if raw_score is None else float(raw_score)
        raw_tension = getattr(snapshot, "unresolved_tension_beats", 0)
        unresolved_tension_beats = 0 if raw_tension is None else int(raw_tension)
        raw_retries = getattr(snapshot, "superposition_retries", 0)
        superposition_retries = 0 if raw_retries is None else int(raw_retries)
        self.stage_detail_label.set_text(
            format_stage_detail_text(
                snapshot.current_stage,
                v1_style,
                superposition_score=superposition_score,
                unresolved_tension_beats=unresolved_tension_beats,
                superposition_retries=superposition_retries,
                snapshot=snapshot,
            )
        )

        # Highlight active flowchart stage
        active_key = self.controller.active_stage_key
        for key, lbl in self._stage_labels.items():
            if key == active_key:
                lbl.add_css_class("stage-node-active")
            else:
                lbl.remove_css_class("stage-node-active")

        # Show/hide error banner
        if norm_status == "error" and snapshot.error_message:
            self.error_banner.set_text(f"Error: {snapshot.error_message}")
            self.error_banner.set_visible(True)
        else:
            self.error_banner.set_visible(False)

    def _append_decision_row(self, entry: DecisionTraceEntry) -> None:
        # Highlight active stage immediately when a decision arrives
        mapped = match_flowchart_stage(entry.stage)
        if mapped:
            for key, lbl in self._stage_labels.items():
                if key == mapped:
                    lbl.add_css_class("stage-node-active")
                else:
                    lbl.remove_css_class("stage-node-active")

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        card.add_css_class("trace-card")

        top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        stage_lbl = Gtk.Label(label=f"#{entry.step_id} · {entry.stage}")
        stage_lbl.add_css_class("trace-stage")
        top_row.append(stage_lbl)

        q_lbl = Gtk.Label(label=entry.question)
        q_lbl.add_css_class("trace-question")
        q_lbl.set_xalign(0.0)
        q_lbl.set_hexpand(True)
        q_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        top_row.append(q_lbl)

        choice_lbl = Gtk.Label(label=f"→ {entry.choice}")
        choice_lbl.add_css_class("trace-choice")
        top_row.append(choice_lbl)

        conf_lbl = Gtk.Label(label=f"{entry.confidence * 100:.0f}%")
        conf_lbl.add_css_class("trace-confidence")
        top_row.append(conf_lbl)

        card.append(top_row)

        prob_str = format_probabilities(entry.probabilities)
        sub_parts = [part for part in (prob_str, entry.detail) if part]
        if sub_parts:
            sub_lbl = Gtk.Label(label="  |  ".join(sub_parts))
            sub_lbl.add_css_class("trace-probs")
            sub_lbl.set_xalign(0.0)
            sub_lbl.set_wrap(True)
            card.append(sub_lbl)

        self.decision_feed_box.prepend(card)

        # Keep UI feed bounded
        children_count = 0
        child = self.decision_feed_box.get_first_child()
        last_child = None
        while child is not None:
            children_count += 1
            last_child = child
            child = child.get_next_sibling()
        if children_count > 60 and last_child is not None:
            self.decision_feed_box.remove(last_child)


class BrassDemoApp(Gtk.Application):
    """GTK4 Application entrypoint for the Real-Time Brass Composition Studio."""

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        instrument: Optional[str] = None,
        style: Optional[str] = None,
    ) -> None:
        super().__init__(
            application_id="ai.opencode.BrassDemo",
            flags=Gio.ApplicationFlags.FLAGS_NONE,
        )
        self.config_path = config_path
        self.instrument = instrument
        self.style = style
        self.window: Optional[BrassDemoWindow] = None

    def do_activate(self) -> None:
        win = self.get_active_window()
        if win is None:
            win = BrassDemoWindow(
                application=self,
                config_path=self.config_path,
                instrument=self.instrument,
                style=self.style,
            )
            self.window = win
        win.present()
