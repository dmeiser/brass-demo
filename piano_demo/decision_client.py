"""OpenCode System One decision model HTTP client."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from piano_demo.config import AppConfig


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
    """Stdlib HTTP client for the OpenCode System One decision endpoint."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.endpoint = f"{config.api_base_url.rstrip('/')}/systemone"

    def _build_request(self, payload: dict[str, Any]) -> urllib.request.Request:
        token = self.config.api_key.strip() or "public"
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            url=self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "opencode/latest/2.3.0/opencode",
                "TypeSafe-Danger-Zone-Images": "true",
            },
        )

    def _execute_http(
        self,
        req: urllib.request.Request,
        cancel_event: threading.Event | None,
    ) -> bytes:
        if cancel_event is None:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                return resp.read()

        done_event = threading.Event()
        result: dict[str, Any] = {}

        def _worker() -> None:
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    result["body"] = resp.read()
            except BaseException as exc:  # noqa: BLE001 - forwarded to caller thread
                result["error"] = exc
            finally:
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
        req = self._build_request(payload)

        started = time.monotonic()
        try:
            raw_bytes = self._execute_http(req, cancel_event)
        except DecisionModelError:
            raise
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                err_bytes = exc.read()
                detail = err_bytes.decode("utf-8", errors="replace").strip()[:300]
            except OSError:
                detail = str(exc.reason)
            raise DecisionModelError(
                f"System One HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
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
