"""OpenCode System One decision model HTTP client."""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from brass_demo.config import AppConfig
from brass_demo.models import get_instrument_spec, get_style_spec, midi_to_note_name


def build_instrument_prompt(instrument_id: str | None = None) -> str:
    """Return a concise model-facing prompt describing the selected solo brass instrument, range, and musicality."""
    spec = get_instrument_spec(instrument_id)
    guidance = f" Musicality: {spec.musicality_guidance}" if spec.musicality_guidance else ""
    tess_str = ""
    if spec.tessitura_min and spec.tessitura_max:
        tess_str = (
            f" Comfortable tessitura: {midi_to_note_name(spec.tessitura_min, key_signature='Bb major')} to "
            f"{midi_to_note_name(spec.tessitura_max, key_signature='Bb major')}."
        )
    return (
        f"Selected solo brass instrument: {spec.display_name} (id={spec.id}). "
        f"This is a featured unaccompanied monophonic solo performance—play expressive, "
        f"breathable melodic phrases with natural breathing pauses. "
        f"Expected concert pitch range: {spec.note_min} to {spec.note_max} "
        f"(MIDI {spec.midi_min}..{spec.midi_max}, ABC {spec.abc_min}..{spec.abc_max}),"
        f"{tess_str} default clef: {spec.default_clef}, {spec.transposition}."
        f"{guidance} "
        f"Rhythmic palette spans whole down to sixteenth notes on the 16th-note grid."
    )


def build_style_prompt(style_id: str | None = None) -> str:
    """Return a concise model-facing prompt describing the active musical style and phrasing guidance."""
    spec = get_style_spec(style_id)
    guidance = f" {spec.guidance}" if spec.guidance else ""
    return f"Musical style: {spec.display_name} (id={spec.id}).{guidance}"

try:
    import httpx
except ImportError:  # pragma: no cover - exercised in environments without httpx
    httpx = None  # type: ignore[assignment]


_STALE_STDLIB_ERRORS: tuple[type[BaseException], ...] = (
    http.client.RemoteDisconnected,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
)

if httpx is not None:
    _STALE_HTTPX_ERRORS: tuple[type[BaseException], ...] = (
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
    )
    _NETWORK_ERRORS: tuple[type[BaseException], ...] = (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        httpx.HTTPError,
    )
else:
    _STALE_HTTPX_ERRORS = ()
    _NETWORK_ERRORS = (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
    )


def _is_stale_connection_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a dropped/stale keep-alive socket."""
    if isinstance(exc, _STALE_STDLIB_ERRORS):
        return True
    if _STALE_HTTPX_ERRORS and isinstance(exc, _STALE_HTTPX_ERRORS):
        return True
    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError)):
        if httpx is not None and isinstance(exc, (httpx.ConnectError, httpx.TimeoutException)):
            return False
        return True
    return False


def _is_h2_available() -> bool:
    """Return True if the ``h2`` package is importable for HTTP/2 support."""
    try:
        return importlib.util.find_spec("h2") is not None
    except (ImportError, ValueError):
        return False


class DecisionModelError(RuntimeError):
    """Raised when a System One decision request fails, is cancelled, or returns invalid data."""


@dataclass
class DecisionQuestion:
    """Single structured question sent to the System One decision endpoint."""

    key: str
    qtype: str
    instructions: str
    criteria: Any = None

    def to_wire_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.qtype,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = self.criteria
        return payload


@dataclass
class DecisionAnswer:
    """Parsed answer for a single question from the System One response."""

    key: str
    qtype: str
    choice: str | None = None
    noul: float | None = None
    score: int | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    refusal: str | None = None


@dataclass
class DecisionResponse:
    """Full response returned by `SystemOneDecisionClient.decide`."""

    model: str
    answers: dict[str, DecisionAnswer]
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


def _normalize_questions(
    questions: Sequence[DecisionQuestion] | Mapping[str, DecisionQuestion],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    wire_questions: dict[str, dict[str, Any]] = {}
    qtypes: dict[str, str] = {}

    if isinstance(questions, Mapping):
        items = list(questions.items())
    elif isinstance(questions, Sequence) and not isinstance(questions, (str, bytes)):
        items = [(q.key, q) for q in questions]
    else:
        raise DecisionModelError("questions must be a sequence or mapping of DecisionQuestion")

    for key, question in items:
        if not isinstance(question, DecisionQuestion):
            raise DecisionModelError(f"Question {key!r} must be a DecisionQuestion instance")
        qkey = str(key or question.key)
        wire_questions[qkey] = question.to_wire_dict()
        qtypes[qkey] = question.qtype

    if not wire_questions:
        raise DecisionModelError("At least one DecisionQuestion is required")

    return wire_questions, qtypes


def _parse_answer(key: str, raw_answer: Any, default_qtype: str) -> DecisionAnswer:
    if not isinstance(raw_answer, dict):
        raise DecisionModelError(f"Answer for {key!r} must be a JSON object")

    qtype = str(raw_answer.get("type") or default_qtype)

    raw_probs = raw_answer.get("probabilities")
    probabilities: dict[str, float] = {}
    if isinstance(raw_probs, dict):
        for prob_key, prob_val in raw_probs.items():
            try:
                probabilities[str(prob_key)] = float(prob_val)
            except (TypeError, ValueError):
                continue

    confidence = 0.0
    if raw_answer.get("confidence") is not None:
        try:
            confidence = float(raw_answer["confidence"])
        except (TypeError, ValueError):
            confidence = 0.0

    choice: str | None = None
    if raw_answer.get("choice") is not None:
        choice = str(raw_answer["choice"])

    noul: float | None = None
    if raw_answer.get("noul") is not None:
        try:
            noul = float(raw_answer["noul"])
        except (TypeError, ValueError) as exc:
            raise DecisionModelError(f"Invalid noul value for {key!r}") from exc

    score: int | None = None
    if raw_answer.get("score") is not None:
        try:
            score = int(raw_answer["score"])
        except (TypeError, ValueError) as exc:
            raise DecisionModelError(f"Invalid score value for {key!r}") from exc

    refusal: str | None = None
    if qtype == "refusal" or "message" in raw_answer or "refusal" in raw_answer:
        raw_msg = raw_answer.get("message")
        if raw_msg is None:
            raw_msg = raw_answer.get("refusal")
        if raw_msg is not None:
            refusal = str(raw_msg)
        elif qtype == "refusal":
            refusal = "Model refused to answer"

    return DecisionAnswer(
        key=str(key),
        qtype=qtype,
        choice=choice,
        noul=noul,
        score=score,
        probabilities=probabilities,
        confidence=confidence,
        refusal=refusal,
    )


class SystemOneDecisionClient:
    """Persistent keep-alive HTTP/TLS client for the OpenCode System One endpoint."""

    _MAX_CONNECTIONS = 16
    _MAX_KEEPALIVE_CONNECTIONS = 16

    def __init__(
        self,
        config: AppConfig,
        *,
        use_httpx: bool | None = None,
        transport: Any = None,
    ) -> None:
        self.config = config
        base = config.api_base_url.rstrip("/")
        self.endpoint = base if base.lower().endswith("/systemone") else f"{base}/systemone"
        self._parsed_endpoint = urllib.parse.urlsplit(self.endpoint)
        self._lock = threading.Lock()
        self._token_lock = threading.Lock()
        self._active_api_key = config.api_key.strip()
        self._closed = False
        self._transport = transport
        self._use_httpx = (
            (httpx is not None) if use_httpx is None else bool(use_httpx and httpx is not None)
        )
        self._httpx_client: Any = None
        self._thread_local = threading.local()
        self._stdlib_connections: set[http.client.HTTPConnection] = set()

    def __enter__(self) -> SystemOneDecisionClient:
        return self

    @property
    def instrument_prompt(self) -> str:
        """Model-facing prompt describing the configured brass instrument and range."""
        return build_instrument_prompt(getattr(self.config, "instrument", None))

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all pooled HTTP/TLS connections held by this client."""
        with self._lock:
            self._closed = True
            httpx_client = self._httpx_client
            self._httpx_client = None
            conns = list(self._stdlib_connections)
            self._stdlib_connections.clear()

        if getattr(self._thread_local, "conn", None) is not None:
            self._thread_local.conn = None

        if httpx_client is not None:
            try:
                httpx_client.close()
            except Exception:
                pass
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def _get_active_token(self) -> str:
        with self._token_lock:
            token = self._active_api_key or self.config.api_key.strip()
        return token or "public"

    def _try_switch_to_fallback_key(self, failed_token: str) -> bool:
        fallback = getattr(self.config, "fallback_api_key", "").strip()
        if not fallback or fallback == failed_token:
            return False
        with self._token_lock:
            if self._active_api_key == fallback:
                return True
            self._active_api_key = fallback
            return True

    def _build_headers(self, token: str | None = None) -> dict[str, str]:
        resolved_token = (token if token is not None else self._get_active_token()) or "public"
        return {
            "Authorization": f"Bearer {resolved_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "opencode/latest/2.3.0/opencode",
            "TypeSafe-Danger-Zone-Images": "true",
        }

    def _build_request(
        self,
        payload: dict[str, Any],
        *,
        token: str | None = None,
    ) -> urllib.request.Request:
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            url=self.endpoint,
            data=body,
            method="POST",
            headers=self._build_headers(token=token),
        )

    def _get_httpx_client(self) -> Any:
        with self._lock:
            if self._closed:
                raise DecisionModelError("Decision client is closed")
            if self._httpx_client is None:
                kwargs: dict[str, Any] = {
                    "timeout": self.config.timeout_seconds,
                    "limits": httpx.Limits(
                        max_connections=self._MAX_CONNECTIONS,
                        max_keepalive_connections=self._MAX_KEEPALIVE_CONNECTIONS,
                    ),
                }
                if httpx is not None and isinstance(self._transport, httpx.BaseTransport):
                    kwargs["transport"] = self._transport
                if _is_h2_available():
                    try:
                        self._httpx_client = httpx.Client(http2=True, **kwargs)
                        return self._httpx_client
                    except ImportError:
                        pass
                self._httpx_client = httpx.Client(**kwargs)
            return self._httpx_client

    def _create_stdlib_conn(self) -> http.client.HTTPConnection:
        host = self._parsed_endpoint.hostname
        if not host:
            raise DecisionModelError(f"Invalid System One endpoint URL: {self.endpoint!r}")
        scheme = (self._parsed_endpoint.scheme or "https").lower()
        timeout = self.config.timeout_seconds
        if scheme == "https":
            port = self._parsed_endpoint.port or 443
            return http.client.HTTPSConnection(host, port=port, timeout=timeout)
        if scheme == "http":
            port = self._parsed_endpoint.port or 80
            return http.client.HTTPConnection(host, port=port, timeout=timeout)
        raise DecisionModelError(f"Unsupported URL scheme for System One endpoint: {scheme!r}")

    def _acquire_stdlib_conn(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._thread_local, "conn", None)
        with self._lock:
            if self._closed:
                raise DecisionModelError("Decision client is closed")
        if conn is not None:
            return conn

        new_conn = self._create_stdlib_conn()
        with self._lock:
            if self._closed:
                try:
                    new_conn.close()
                except OSError:
                    pass
                raise DecisionModelError("Decision client is closed")
            self._stdlib_connections.add(new_conn)
        self._thread_local.conn = new_conn
        return new_conn

    def _discard_stdlib_conn(self, conn: http.client.HTTPConnection) -> None:
        if getattr(self._thread_local, "conn", None) is conn:
            self._thread_local.conn = None
        with self._lock:
            self._stdlib_connections.discard(conn)
        try:
            conn.close()
        except OSError:
            pass

    def _send_httpx(self, req: urllib.request.Request) -> bytes:
        client = self._get_httpx_client()
        headers = dict(req.header_items())
        resp = client.post(
            req.full_url,
            content=req.data or b"",
            headers=headers,
        )
        if resp.status_code >= 400:
            detail = resp.content.decode("utf-8", errors="replace").strip()[:300]
            raise DecisionModelError(
                f"System One HTTP {resp.status_code}: {detail or resp.reason_phrase}"
            )
        return resp.content

    def _send_stdlib(self, req: urllib.request.Request) -> bytes:
        parsed = urllib.parse.urlsplit(req.full_url)
        target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        headers = dict(req.header_items())
        headers.setdefault("Connection", "keep-alive")

        conn = self._acquire_stdlib_conn()
        try:
            conn.request("POST", target, body=req.data or b"", headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
        except BaseException:
            self._discard_stdlib_conn(conn)
            raise

        conn_hdr = (resp.getheader("Connection") or "").lower()
        should_close = ("close" in conn_hdr) or (resp.version == 10 and "keep-alive" not in conn_hdr)

        if resp.status >= 400:
            if should_close or resp.status >= 500:
                self._discard_stdlib_conn(conn)
            detail = raw_bytes.decode("utf-8", errors="replace").strip()[:300]
            raise DecisionModelError(
                f"System One HTTP {resp.status}: {detail or resp.reason}"
            )

        if should_close:
            self._discard_stdlib_conn(conn)
        return raw_bytes

    def _send_custom_transport(self, req: urllib.request.Request) -> bytes:
        result = self._transport(req)
        if isinstance(result, tuple):
            status, body = result
            body_bytes = bytes(body)
            status_code = int(status)
            if status_code >= 400:
                detail = body_bytes.decode("utf-8", errors="replace").strip()[:300]
                raise DecisionModelError(
                    f"System One HTTP {status_code}: {detail or 'HTTP error'}"
                )
            return body_bytes
        return bytes(result)

    def _send_once(self, req: urllib.request.Request) -> bytes:
        with self._lock:
            if self._closed:
                raise DecisionModelError("Decision client is closed")

        if self._transport is not None and not (
            httpx is not None and isinstance(self._transport, httpx.BaseTransport)
        ):
            if callable(self._transport):
                return self._send_custom_transport(req)
            raise DecisionModelError("Invalid transport provided to SystemOneDecisionClient")

        if self._use_httpx:
            return self._send_httpx(req)
        return self._send_stdlib(req)

    def _send_with_retry(
        self,
        req: urllib.request.Request,
        cancel_event: threading.Event | None,
    ) -> bytes:
        for attempt in range(2):
            if cancel_event is not None and cancel_event.is_set():
                raise DecisionModelError("Decision request cancelled")
            try:
                return self._send_once(req)
            except DecisionModelError:
                raise
            except BaseException as exc:
                if attempt == 0 and _is_stale_connection_error(exc):
                    if cancel_event is not None and cancel_event.is_set():
                        raise DecisionModelError("Decision request cancelled") from exc
                    continue
                raise
        raise DecisionModelError("System One request failed after retry")  # pragma: no cover

    def _execute_http(
        self,
        req: urllib.request.Request,
        cancel_event: threading.Event | None,
    ) -> bytes:
        if cancel_event is None:
            return self._send_with_retry(req, None)

        if cancel_event.is_set():
            raise DecisionModelError("Decision request cancelled")

        done_event = threading.Event()
        result: dict[str, Any] = {}

        def _worker() -> None:
            try:
                result["body"] = self._send_with_retry(req, cancel_event)
            except BaseException as exc:  # noqa: BLE001 - forwarded to caller thread
                result["error"] = exc
            finally:
                local_conn = getattr(self._thread_local, "conn", None)
                if local_conn is not None:
                    self._discard_stdlib_conn(local_conn)
                done_event.set()

        thread = threading.Thread(target=_worker, name="systemone-http", daemon=True)
        thread.start()

        while not done_event.wait(timeout=0.02):
            if cancel_event.is_set():
                raise DecisionModelError("Decision request cancelled")

        if cancel_event.is_set():
            raise DecisionModelError("Decision request cancelled")

        if "error" in result:
            raise result["error"]
        return result.get("body", b"")

    def decide(
        self,
        state: str | dict[str, Any],
        questions: Sequence[DecisionQuestion] | Mapping[str, DecisionQuestion],
        cancel_event: threading.Event | None = None,
    ) -> DecisionResponse:
        """Query the System One decision model and return parsed `DecisionResponse`."""
        if cancel_event is not None and cancel_event.is_set():
            raise DecisionModelError("Decision request cancelled")

        wire_questions, qtypes = _normalize_questions(questions)
        payload = {
            "model": self.config.api_model,
            "state": state,
            "questions": wire_questions,
        }

        started = time.monotonic()
        raw_bytes = b""
        for key_attempt in range(2):
            used_token = self._get_active_token()
            req = self._build_request(payload, token=used_token)
            try:
                raw_bytes = self._execute_http(req, cancel_event)
                break
            except DecisionModelError as exc:
                if (
                    key_attempt == 0
                    and "System One HTTP 429" in str(exc)
                    and self._try_switch_to_fallback_key(used_token)
                ):
                    continue
                raise
            except urllib.error.HTTPError as exc:
                if (
                    key_attempt == 0
                    and exc.code == 429
                    and self._try_switch_to_fallback_key(used_token)
                ):
                    continue
                detail = ""
                try:
                    err_bytes = exc.read()
                    detail = err_bytes.decode("utf-8", errors="replace").strip()[:300]
                except OSError:
                    detail = str(exc.reason)
                raise DecisionModelError(
                    f"System One HTTP {exc.code}: {detail or exc.reason}"
                ) from exc
            except _NETWORK_ERRORS as exc:
                raise DecisionModelError(f"System One request failed: {exc}") from exc

        elapsed_ms = (time.monotonic() - started) * 1000.0

        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DecisionModelError(f"Invalid JSON response from System One: {exc}") from exc

        if not isinstance(decoded, dict):
            raise DecisionModelError("System One response must be a JSON object")

        if decoded.get("error"):
            raise DecisionModelError(f"System One error: {decoded['error']}")

        raw_answers = decoded.get("answers")
        if not isinstance(raw_answers, dict):
            raise DecisionModelError("System One response missing 'answers' object")

        answers: dict[str, DecisionAnswer] = {}
        for key, raw_ans in raw_answers.items():
            answers[str(key)] = _parse_answer(
                str(key),
                raw_ans,
                qtypes.get(str(key), "choice"),
            )

        return DecisionResponse(
            model=str(decoded.get("model") or self.config.api_model),
            answers=answers,
            latency_ms=elapsed_ms,
            raw=decoded,
        )
