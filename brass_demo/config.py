"""Configuration loading and OpenCode auth bootstrapping for brass_demo."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brass_demo.models import (
    DEFAULT_INSTRUMENT_ID,
    DEFAULT_STYLE_ID,
    normalize_instrument_id,
    normalize_style_id,
)

DEFAULT_PROVIDER = "opencode"
DEFAULT_MODEL = "opencode/jev-1.13-free"
DEFAULT_INSTRUMENT = DEFAULT_INSTRUMENT_ID
DEFAULT_STYLE = DEFAULT_STYLE_ID
DEFAULT_API_BASE_URL = "https://opencode.ai/inference/systemone/v1"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_AUDIO_ENABLED = True
DEFAULT_PREBUFFER_EVENTS = 8
DEFAULT_QUEUE_MAXSIZE = 32
DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS = 64
DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS = 12000
DEFAULT_SUPERPOSITION_CANDIDATES = 3
DEFAULT_SUPERPOSITION_MAX_RETRIES = 2
DEFAULT_MAX_TENSION_BEATS = 2
DEFAULT_SAMPLING_TEMPERATURE = 0.0
DEFAULT_SAMPLING_TOP_P = 0.92
DEFAULT_SPECULATIVE_PREFETCH = True
DEFAULT_COMPOSITION_PRINCIPLES = (
    "Featured Solo Performance: This is an unaccompanied solo brass performance—carry "
    "the foreground melody with expressive, singable phrases and natural breathing pauses.\n"
    "Form & Phrase Arc: Multi-measure phrases (e.g., 4- or 8-bar arcs) with exposition, "
    "variation, contrasting sections or modulations, climax, return, and cadential closure.\n"
    "Motif & Development: Establish a recognizable melodic/rhythmic motif early and develop "
    "it through sequence, variation, fragmentation, contour inversion, and contrast rather than "
    "wandering randomly or looping verbatim.\n"
    "Implied Harmony & Line: Outline clear harmonic progressions and cadences through arpeggiations, "
    "guide tones, scalar passing motion, and step-wise tension resolution within a single monophonic line.\n"
    "Breath & Phrasing: Maintain continuous, lyrical melodic lines; take only brief 1-2 beat "
    "catch breaths at phrase boundaries when air capacity runs low, avoiding whole bars of silence. "
    "Balance sustained tones (quarter, dotted quarter, half, dotted half, whole) with crisp "
    "subdivisions (eighth, dotted eighth, sixteenth).\n"
    "Expression & Register: Shape musical arcs within the instrument's comfortable brass tessitura, "
    "reserving extreme registers for well-supported climaxes, with idiomatic dynamics (pp-ff) and "
    "brass articulations (legato, non_legato, staccato, tenuto, accent, marcato)."
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / ".config"
DEFAULT_AUTH_PATH = Path.home() / ".local" / "share" / "opencode" / "auth.json"


def normalize_model_name(model: str, provider: str | None = None) -> tuple[str, str]:
    """Normalize a model identifier into `(canonical_model, api_model)`.

    Normalizes the typo prefix ``ooencode/`` to ``opencode/`` and strips the
    OpenCode provider prefix for the wire ``api_model`` field, while preserving
    vendor-prefixed model IDs (such as ``typesafe/jev-1.14`` on OpenRouter).
    """
    if not isinstance(model, str):
        raise ValueError("Model name must be a string")
    stripped = model.strip()
    if not stripped:
        raise ValueError("Model name cannot be empty")

    lower = stripped.lower()
    if lower.startswith("ooencode/") or lower.startswith("opencode/"):
        _, rest = stripped.split("/", 1)
        api_model = rest.strip()
        if not api_model:
            raise ValueError(f"Invalid model name without model suffix: {model!r}")
        return f"opencode/{api_model}", api_model

    norm_provider = _normalize_provider(provider).lower() if provider else ""
    if norm_provider and norm_provider not in ("opencode", "ooencode"):
        prefix = f"{norm_provider}/"
        if lower.startswith(prefix):
            stripped = stripped[len(prefix) :].strip()
            if not stripped:
                raise ValueError(f"Invalid model name without model suffix: {model!r}")

    if "/" in stripped:
        vendor, rest = stripped.split("/", 1)
        vendor_clean = vendor.strip()
        rest_clean = rest.strip()
        if not vendor_clean or not rest_clean:
            raise ValueError(f"Invalid model name: {model!r}")
        full_model = f"{vendor_clean}/{rest_clean}"
        return full_model, full_model

    return f"opencode/{stripped}", stripped


def _normalize_provider(provider: str | None) -> str:
    if not provider:
        return DEFAULT_PROVIDER
    cleaned = provider.strip()
    if cleaned.lower() in ("opencode", "ooencode"):
        return DEFAULT_PROVIDER
    return cleaned


def _normalize_composition_principles(value: Any) -> str:
    if value is None:
        return DEFAULT_COMPOSITION_PRINCIPLES
    cleaned = str(value).strip()
    return cleaned if cleaned else DEFAULT_COMPOSITION_PRINCIPLES


@dataclass
class AppConfig:
    """Application configuration for the Brass Demo."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    api_model: str = ""
    api_base_url: str = DEFAULT_API_BASE_URL
    api_key: str = ""
    fallback_api_key: str = ""
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    audio_enabled: bool = DEFAULT_AUDIO_ENABLED
    prebuffer_events: int = DEFAULT_PREBUFFER_EVENTS
    queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE
    composition_context_max_beats: int = DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS
    composition_context_max_chars: int = DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS
    superposition_candidates: int = DEFAULT_SUPERPOSITION_CANDIDATES
    superposition_max_retries: int = DEFAULT_SUPERPOSITION_MAX_RETRIES
    max_tension_beats: int = DEFAULT_MAX_TENSION_BEATS
    sampling_temperature: float = DEFAULT_SAMPLING_TEMPERATURE
    sampling_top_p: float = DEFAULT_SAMPLING_TOP_P
    speculative_prefetch: bool = DEFAULT_SPECULATIVE_PREFETCH
    composition_principles: str = DEFAULT_COMPOSITION_PRINCIPLES
    instrument: str = DEFAULT_INSTRUMENT
    style: str = DEFAULT_STYLE

    def __post_init__(self) -> None:
        self.provider = _normalize_provider(self.provider)
        canonical_model, derived_api_model = normalize_model_name(
            self.model, provider=self.provider
        )
        self.model = canonical_model
        if not self.api_model or self.api_model.lower().startswith(("opencode/", "ooencode/")):
            self.api_model = derived_api_model
        self.api_base_url = str(self.api_base_url).rstrip("/")
        self.api_key = str(self.api_key) if self.api_key is not None else ""
        self.fallback_api_key = (
            str(self.fallback_api_key) if self.fallback_api_key is not None else ""
        )
        self.timeout_seconds = float(self.timeout_seconds)
        self.audio_enabled = bool(self.audio_enabled)
        self.prebuffer_events = max(1, int(self.prebuffer_events))
        self.queue_maxsize = max(self.prebuffer_events, int(self.queue_maxsize))
        self.composition_context_max_beats = max(4, int(self.composition_context_max_beats))
        self.composition_context_max_chars = max(512, int(self.composition_context_max_chars))
        self.superposition_candidates = max(1, min(5, int(self.superposition_candidates)))
        self.superposition_max_retries = max(0, min(5, int(self.superposition_max_retries)))
        self.max_tension_beats = max(1, min(8, int(self.max_tension_beats)))
        self.sampling_temperature = max(0.0, min(2.0, float(self.sampling_temperature)))
        self.sampling_top_p = max(0.1, min(1.0, float(self.sampling_top_p)))
        self.speculative_prefetch = bool(self.speculative_prefetch)
        self.composition_principles = _normalize_composition_principles(
            self.composition_principles
        )
        self.instrument = normalize_instrument_id(self.instrument)
        self.style = normalize_style_id(self.style)

    def to_dict(self, include_api_key: bool = True) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base_url": self.api_base_url,
            "api_key": self.api_key if include_api_key else ("***" if self.api_key else ""),
            "fallback_api_key": (
                self.fallback_api_key
                if include_api_key
                else ("***" if self.fallback_api_key else "")
            ),
            "timeout_seconds": self.timeout_seconds,
            "audio_enabled": self.audio_enabled,
            "prebuffer_events": self.prebuffer_events,
            "queue_maxsize": self.queue_maxsize,
            "composition_context_max_beats": self.composition_context_max_beats,
            "composition_context_max_chars": self.composition_context_max_chars,
            "superposition_candidates": self.superposition_candidates,
            "superposition_max_retries": self.superposition_max_retries,
            "max_tension_beats": self.max_tension_beats,
            "sampling_temperature": self.sampling_temperature,
            "sampling_top_p": self.sampling_top_p,
            "speculative_prefetch": self.speculative_prefetch,
            "composition_principles": self.composition_principles,
            "instrument": self.instrument,
            "style": self.style,
        }

    def __repr__(self) -> str:
        redacted = "<set>" if self.api_key else "<empty>"
        redacted_fallback = "<set>" if self.fallback_api_key else "<empty>"
        principles_tag = (
            "<default>"
            if self.composition_principles == DEFAULT_COMPOSITION_PRINCIPLES
            else f"<custom:{len(self.composition_principles)}ch>"
        )
        return (
            f"AppConfig(provider={self.provider!r}, model={self.model!r}, "
            f"api_model={self.api_model!r}, api_base_url={self.api_base_url!r}, "
            f"api_key={redacted!r}, fallback_api_key={redacted_fallback!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, "
            f"audio_enabled={self.audio_enabled!r}, "
            f"prebuffer_events={self.prebuffer_events!r}, "
            f"queue_maxsize={self.queue_maxsize!r}, "
            f"composition_context_max_beats={self.composition_context_max_beats!r}, "
            f"composition_context_max_chars={self.composition_context_max_chars!r}, "
            f"superposition_candidates={self.superposition_candidates!r}, "
            f"superposition_max_retries={self.superposition_max_retries!r}, "
            f"max_tension_beats={self.max_tension_beats!r}, "
            f"sampling_temperature={self.sampling_temperature!r}, "
            f"sampling_top_p={self.sampling_top_p!r}, "
            f"speculative_prefetch={self.speculative_prefetch!r}, "
            f"composition_principles={principles_tag!r}, "
            f"instrument={self.instrument!r}, "
            f"style={self.style!r})"
        )


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load `AppConfig` from a JSON config file (defaults to `<repo_root>/.config`)."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a JSON object")

    provider = _normalize_provider(data.get("provider"))
    raw_model = str(data.get("model") or DEFAULT_MODEL)
    canonical_model, api_model = normalize_model_name(raw_model, provider=provider)

    raw_prebuffer = data.get("prebuffer_events")
    prebuffer_events = (
        DEFAULT_PREBUFFER_EVENTS if raw_prebuffer is None else int(raw_prebuffer)
    )
    raw_queue_maxsize = data.get("queue_maxsize")
    queue_maxsize = (
        DEFAULT_QUEUE_MAXSIZE if raw_queue_maxsize is None else int(raw_queue_maxsize)
    )
    raw_max_beats = data.get("composition_context_max_beats")
    composition_context_max_beats = (
        DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS
        if raw_max_beats is None
        else int(raw_max_beats)
    )
    raw_max_chars = data.get("composition_context_max_chars")
    composition_context_max_chars = (
        DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS
        if raw_max_chars is None
        else int(raw_max_chars)
    )
    raw_superposition_candidates = data.get("superposition_candidates")
    superposition_candidates = (
        DEFAULT_SUPERPOSITION_CANDIDATES
        if raw_superposition_candidates is None
        else int(raw_superposition_candidates)
    )
    raw_superposition_max_retries = data.get("superposition_max_retries")
    superposition_max_retries = (
        DEFAULT_SUPERPOSITION_MAX_RETRIES
        if raw_superposition_max_retries is None
        else int(raw_superposition_max_retries)
    )
    raw_max_tension_beats = data.get("max_tension_beats")
    max_tension_beats = (
        DEFAULT_MAX_TENSION_BEATS
        if raw_max_tension_beats is None
        else int(raw_max_tension_beats)
    )
    raw_sampling_temperature = data.get("sampling_temperature")
    sampling_temperature = (
        DEFAULT_SAMPLING_TEMPERATURE
        if raw_sampling_temperature is None
        else float(raw_sampling_temperature)
    )
    raw_sampling_top_p = data.get("sampling_top_p")
    sampling_top_p = (
        DEFAULT_SAMPLING_TOP_P
        if raw_sampling_top_p is None
        else float(raw_sampling_top_p)
    )
    raw_speculative_prefetch = data.get("speculative_prefetch")
    speculative_prefetch = (
        DEFAULT_SPECULATIVE_PREFETCH
        if raw_speculative_prefetch is None
        else bool(raw_speculative_prefetch)
    )
    composition_principles = _normalize_composition_principles(
        data.get("composition_principles")
    )
    raw_instrument = data.get("instrument")
    instrument = (
        DEFAULT_INSTRUMENT
        if raw_instrument is None
        else normalize_instrument_id(str(raw_instrument))
    )
    raw_style = data.get("style")
    style = (
        DEFAULT_STYLE
        if raw_style is None
        else normalize_style_id(str(raw_style))
    )

    return AppConfig(
        provider=provider,
        model=canonical_model,
        api_model=api_model,
        api_base_url=str(data.get("api_base_url") or DEFAULT_API_BASE_URL),
        api_key=str(data.get("api_key") or ""),
        fallback_api_key=str(data.get("fallback_api_key") or ""),
        timeout_seconds=float(data.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        audio_enabled=bool(data.get("audio_enabled", DEFAULT_AUDIO_ENABLED)),
        prebuffer_events=prebuffer_events,
        queue_maxsize=queue_maxsize,
        composition_context_max_beats=composition_context_max_beats,
        composition_context_max_chars=composition_context_max_chars,
        superposition_candidates=superposition_candidates,
        superposition_max_retries=superposition_max_retries,
        max_tension_beats=max_tension_beats,
        sampling_temperature=sampling_temperature,
        sampling_top_p=sampling_top_p,
        speculative_prefetch=speculative_prefetch,
        composition_principles=composition_principles,
        instrument=instrument,
        style=style,
    )


def _extract_opencode_key(auth_path: Path) -> str:
    if not auth_path.exists():
        return ""
    with auth_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        return ""
    for section_name in ("opencode", "ooencode"):
        section = data.get(section_name)
        if isinstance(section, dict):
            key = section.get("key")
            if isinstance(key, str) and key.strip():
                return key.strip()
    return ""


def _extract_opencode_go_key(auth_path: Path) -> str:
    if not auth_path.exists():
        return ""
    with auth_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        return ""
    for section_name in ("opencode-go", "ooencode-go"):
        section = data.get(section_name)
        if isinstance(section, dict):
            key = section.get("key")
            if isinstance(key, str) and key.strip():
                return key.strip()
    return ""


def bootstrap_config_from_opencode(
    config_path: Path | str | None = None,
    auth_path: Path | str | None = None,
    model: str = DEFAULT_MODEL,
) -> AppConfig:
    """Create or update `.config` from OpenCode `auth.json` with mode `0600`."""
    target_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    source_auth = Path(auth_path) if auth_path is not None else DEFAULT_AUTH_PATH

    canonical_model, api_model = normalize_model_name(model)
    api_key = _extract_opencode_key(source_auth)
    fallback_api_key = _extract_opencode_go_key(source_auth)

    config = AppConfig(
        provider=DEFAULT_PROVIDER,
        model=canonical_model,
        api_model=api_model,
        api_base_url=DEFAULT_API_BASE_URL,
        api_key=api_key,
        fallback_api_key=fallback_api_key,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        audio_enabled=DEFAULT_AUDIO_ENABLED,
        prebuffer_events=DEFAULT_PREBUFFER_EVENTS,
        queue_maxsize=DEFAULT_QUEUE_MAXSIZE,
        composition_context_max_beats=DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS,
        composition_context_max_chars=DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS,
        superposition_candidates=DEFAULT_SUPERPOSITION_CANDIDATES,
        superposition_max_retries=DEFAULT_SUPERPOSITION_MAX_RETRIES,
        max_tension_beats=DEFAULT_MAX_TENSION_BEATS,
        sampling_temperature=DEFAULT_SAMPLING_TEMPERATURE,
        sampling_top_p=DEFAULT_SAMPLING_TOP_P,
        speculative_prefetch=DEFAULT_SPECULATIVE_PREFETCH,
        composition_principles=DEFAULT_COMPOSITION_PRINCIPLES,
        instrument=DEFAULT_INSTRUMENT,
        style=DEFAULT_STYLE,
    )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(config.to_dict(include_api_key=True), indent=2) + "\n"
    target_path.write_text(serialized, encoding="utf-8")
    os.chmod(target_path, 0o600)
    return config
