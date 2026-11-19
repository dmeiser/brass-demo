"""Unit tests for piano_demo.config and piano_demo.decision_client."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from piano_demo.config import (
    DEFAULT_API_BASE_URL,
    AppConfig,
    bootstrap_config_from_opencode,
    load_config,
    normalize_model_name,
)
from piano_demo.decision_client import (
    DecisionModelError,
    DecisionQuestion,
    SystemOneDecisionClient,
)


class TestConfig(unittest.TestCase):
    def test_normalize_model_name_variants(self) -> None:
        self.assertEqual(
            normalize_model_name("opencode/jev-1.13-free"),
            ("opencode/jev-1.13-free", "jev-1.13-free"),
        )
        self.assertEqual(
            normalize_model_name("ooencode/jev-1.13-free"),
            ("opencode/jev-1.13-free", "jev-1.13-free"),
        )
        self.assertEqual(
            normalize_model_name("  OOENCODE/jev-1.13-free  "),
            ("opencode/jev-1.13-free", "jev-1.13-free"),
        )
        self.assertEqual(
            normalize_model_name("jev-1.13-free"),
            ("opencode/jev-1.13-free", "jev-1.13-free"),
        )
        with self.assertRaises(ValueError):
            normalize_model_name("")
        with self.assertRaises(ValueError):
            normalize_model_name("opencode/")

    def test_app_config_redacts_api_key_in_repr(self) -> None:
        secret = "sk-super-secret-do-not-leak"
        cfg = AppConfig(provider="ooencode", model="ooencode/jev-1.13-free", api_key=secret)
        self.assertEqual(cfg.provider, "opencode")
        self.assertEqual(cfg.model, "opencode/jev-1.13-free")
        self.assertEqual(cfg.api_model, "jev-1.13-free")
        self.assertNotIn(secret, repr(cfg))
        self.assertNotIn(secret, json.dumps(cfg.to_dict(include_api_key=False)))

    def test_load_repo_dot_config_without_leaking_secret(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        dot_config = repo_root / ".config"
        self.assertTrue(dot_config.exists(), ".config should exist in repo root")
        mode = stat.S_IMODE(os.stat(dot_config).st_mode)
        self.assertEqual(mode, 0o600)

        cfg = load_config()
        self.assertEqual(cfg.provider, "opencode")
        self.assertEqual(cfg.model, "opencode/jev-1.13-free")
        self.assertEqual(cfg.api_model, "jev-1.13-free")
        self.assertEqual(cfg.api_base_url, DEFAULT_API_BASE_URL)
        self.assertGreater(len(cfg.api_key), 0)
        self.assertEqual(cfg.timeout_seconds, 30.0)
        self.assertTrue(cfg.audio_enabled)
        self.assertEqual(cfg.default_bpm, 100)
        self.assertEqual(cfg.max_measures, 16)
        self.assertNotIn(cfg.api_key, repr(cfg))

    def test_load_config_normalizes_typo_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".config"
            cfg_path.write_text(
                json.dumps(
                    {
                        "provider": "ooencode",
                        "model": "ooencode/jev-1.13-free",
                        "api_base_url": "https://opencode.ai/inference/systemone/v1/",
                        "api_key": "test-key",
                        "timeout_seconds": 12.5,
                        "audio_enabled": False,
                        "default_bpm": 88,
                        "max_measures": 8,
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.provider, "opencode")
            self.assertEqual(cfg.model, "opencode/jev-1.13-free")
            self.assertEqual(cfg.api_model, "jev-1.13-free")
            self.assertEqual(cfg.api_base_url, "https://opencode.ai/inference/systemone/v1")
            self.assertEqual(cfg.api_key, "test-key")
            self.assertEqual(cfg.timeout_seconds, 12.5)
            self.assertFalse(cfg.audio_enabled)
            self.assertEqual(cfg.default_bpm, 88)
            self.assertEqual(cfg.max_measures, 8)

    def test_bootstrap_config_from_opencode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            auth_path = tmp / "auth.json"
            cfg_path = tmp / ".config"
            auth_path.write_text(
                json.dumps({"opencode": {"type": "api", "key": "fake-opencode-key"}}),
                encoding="utf-8",
            )

            cfg = bootstrap_config_from_opencode(
                config_path=cfg_path,
                auth_path=auth_path,
                model="ooencode/jev-1.13-free",
            )
            self.assertEqual(cfg.model, "opencode/jev-1.13-free")
            self.assertEqual(cfg.api_model, "jev-1.13-free")
            self.assertEqual(cfg.api_key, "fake-opencode-key")
            self.assertEqual(stat.S_IMODE(os.stat(cfg_path).st_mode), 0o600)

            reloaded = load_config(cfg_path)
            self.assertEqual(reloaded.api_key, "fake-opencode-key")

    def test_bootstrap_missing_auth_falls_back_to_empty_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / ".config"
            cfg = bootstrap_config_from_opencode(
                config_path=cfg_path,
                auth_path=tmp / "missing-auth.json",
            )
            self.assertEqual(cfg.api_key, "")


class TestSystemOneDecisionClient(unittest.TestCase):
    def _start_server(self, handler_cls: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        return server

    def test_decide_list_and_dict_questions_wire_protocol(self) -> None:
        captured: list[dict[str, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "content_type": self.headers.get("Content-Type"),
                        "accept": self.headers.get("Accept"),
                        "user_agent": self.headers.get("User-Agent"),
                        "typesafe_header": self.headers.get("TypeSafe-Danger-Zone-Images"),
                        "body": body,
                    }
                )
                resp = {
                    "model": "jev-1.13-free",
                    "answers": {
                        "q1": {
                            "type": "choice",
                            "choice": "opt_a",
                            "probabilities": {"opt_a": 0.85, "opt_b": 0.15},
                            "confidence": 0.85,
                        },
                        "q2": {"type": "noul", "noul": 0.72},
                        "q3": {
                            "type": "score",
                            "score": 1,
                            "probabilities": {"0": 0.2, "1": 0.8},
                            "confidence": 0.8,
                        },
                        "q4": {"type": "refusal", "message": "Cannot determine"},
                    },
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = self._start_server(Handler)
        base_url = f"http://127.0.0.1:{server.server_port}/inference/systemone/v1"

        cfg = AppConfig(
            model="ooencode/jev-1.13-free",
            api_base_url=base_url,
            api_key="unit-test-token",
            timeout_seconds=5.0,
        )
        client = SystemOneDecisionClient(cfg)

        questions_list = [
            DecisionQuestion("q1", "choice", "Pick option", {"opt_a": "first", "opt_b": None}),
            DecisionQuestion("q2", "noul", "Rate likelihood", "optional"),
            DecisionQuestion("q3", "score", "Score quality", ["0: low", "1: high"]),
            DecisionQuestion("q4", "choice", "Ambiguous", {"x": None}),
        ]
        res = client.decide(state={"measure": 1}, questions=questions_list)

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["path"], "/inference/systemone/v1/systemone")
        self.assertEqual(captured[0]["auth"], "Bearer unit-test-token")
        self.assertEqual(captured[0]["content_type"], "application/json")
        self.assertEqual(captured[0]["accept"], "application/json")
        self.assertEqual(captured[0]["user_agent"], "opencode/latest/2.3.0/opencode")
        self.assertEqual(captured[0]["typesafe_header"], "true")
        self.assertEqual(captured[0]["body"]["model"], "jev-1.13-free")
        self.assertEqual(captured[0]["body"]["state"], {"measure": 1})
        self.assertEqual(
            captured[0]["body"]["questions"]["q1"],
            {
                "type": "choice",
                "instructions": "Pick option",
                "criteria": {"opt_a": "first", "opt_b": None},
            },
        )

        self.assertEqual(res.model, "jev-1.13-free")
        self.assertGreaterEqual(res.latency_ms, 0.0)
        self.assertEqual(res.answers["q1"].choice, "opt_a")
        self.assertAlmostEqual(res.answers["q1"].confidence, 0.85)
        self.assertAlmostEqual(res.answers["q2"].noul or 0.0, 0.72)
        self.assertEqual(res.answers["q3"].score, 1)
        self.assertEqual(res.answers["q4"].qtype, "refusal")
        self.assertEqual(res.answers["q4"].refusal, "Cannot determine")

        # Test dict[str, DecisionQuestion] and empty API key fallback to "public"
        public_cfg = AppConfig(
            model="opencode/jev-1.13-free",
            api_base_url=base_url,
            api_key="",
        )
        public_client = SystemOneDecisionClient(public_cfg)
        questions_dict = {
            "q1": DecisionQuestion("q1", "choice", "Pick again", {"opt_a": None, "opt_b": None}),
        }
        res2 = public_client.decide(state="Measure 2", questions=questions_dict)
        self.assertEqual(captured[1]["auth"], "Bearer public")
        self.assertEqual(captured[1]["body"]["state"], "Measure 2")
        self.assertEqual(res2.answers["q1"].choice, "opt_a")

    def test_build_request_includes_opencode_headers(self) -> None:
        cfg = AppConfig(api_base_url="https://opencode.ai/inference/systemone/v1", api_key="tok")
        client = SystemOneDecisionClient(cfg)
        req = client._build_request({"model": "jev-1.13-free", "state": "s", "questions": {}})
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["authorization"], "Bearer tok")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertEqual(headers["accept"], "application/json")
        self.assertEqual(headers["user-agent"], "opencode/latest/2.3.0/opencode")
        self.assertEqual(headers["typesafe-danger-zone-images"], "true")

    def test_http_and_network_error_wrapping(self) -> None:
        cfg = AppConfig(api_base_url="http://127.0.0.1:9", api_key="secret")
        client = SystemOneDecisionClient(cfg)
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None, "b": None})]

        http_err = urllib.error.HTTPError(
            url=client.endpoint,
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )
        try:
            with patch("urllib.request.urlopen", side_effect=http_err):
                with self.assertRaises(DecisionModelError) as ctx:
                    client.decide("state", q)
                self.assertIn("503", str(ctx.exception))
                self.assertNotIn("secret", str(ctx.exception))
        finally:
            http_err.close()

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            with self.assertRaises(DecisionModelError):
                client.decide("state", q)

    def test_invalid_json_and_missing_answers_raise(self) -> None:
        class BadResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self) -> BadResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        cfg = AppConfig(api_base_url="http://localhost/v1", api_key="k")
        client = SystemOneDecisionClient(cfg)
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None})]

        with patch("urllib.request.urlopen", return_value=BadResp(b"not-json")):
            with self.assertRaises(DecisionModelError):
                client.decide("s", q)

        with patch("urllib.request.urlopen", return_value=BadResp(b'{"error": "bad model"}')):
            with self.assertRaises(DecisionModelError):
                client.decide("s", q)

        with patch("urllib.request.urlopen", return_value=BadResp(b'{"model": "jev-1.13-free"}')):
            with self.assertRaises(DecisionModelError):
                client.decide("s", q)

        with self.assertRaises(DecisionModelError):
            client.decide("s", [])

    def test_cancellation_before_and_during_request(self) -> None:
        cfg = AppConfig(api_base_url="http://localhost/v1", api_key="k", timeout_seconds=5.0)
        client = SystemOneDecisionClient(cfg)
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None})]

        pre_cancel = threading.Event()
        pre_cancel.set()
        with patch("urllib.request.urlopen") as mock_open:
            with self.assertRaises(DecisionModelError):
                client.decide("s", q, cancel_event=pre_cancel)
            mock_open.assert_not_called()

        # Mid-flight cancellation against slow server
        release_server = threading.Event()

        class SlowHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                release_server.wait(timeout=3.0)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"model":"jev-1.13-free","answers":{}}')

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = self._start_server(SlowHandler)
        slow_client = SystemOneDecisionClient(
            AppConfig(
                api_base_url=f"http://127.0.0.1:{server.server_port}",
                api_key="k",
                timeout_seconds=5.0,
            )
        )
        mid_cancel = threading.Event()
        timer = threading.Timer(0.08, mid_cancel.set)
        timer.start()
        try:
            with self.assertRaises(DecisionModelError):
                slow_client.decide("s", q, cancel_event=mid_cancel)
        finally:
            timer.cancel()
            release_server.set()


if __name__ == "__main__":
    unittest.main()
