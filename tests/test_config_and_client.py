"""Unit tests for brass_demo.config and brass_demo.decision_client."""

from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import brass_demo.config as config_mod
from brass_demo.config import (
    DEFAULT_API_BASE_URL,
    DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS,
    DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS,
    DEFAULT_COMPOSITION_PRINCIPLES,
    DEFAULT_MAX_TENSION_BEATS,
    DEFAULT_PREBUFFER_EVENTS,
    DEFAULT_QUEUE_MAXSIZE,
    DEFAULT_SAMPLING_TEMPERATURE,
    DEFAULT_SAMPLING_TOP_P,
    DEFAULT_SPECULATIVE_PREFETCH,
    DEFAULT_SUPERPOSITION_CANDIDATES,
    DEFAULT_SUPERPOSITION_MAX_RETRIES,
    AppConfig,
    bootstrap_config_from_opencode,
    load_config,
    normalize_model_name,
)
from brass_demo.decision_client import (
    DecisionModelError,
    DecisionQuestion,
    SystemOneDecisionClient,
    httpx,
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
        self.assertEqual(
            normalize_model_name("typesafe/jev-1.14"),
            ("typesafe/jev-1.14", "typesafe/jev-1.14"),
        )
        self.assertEqual(
            normalize_model_name("openrouter/typesafe/jev-1.14", provider="openrouter"),
            ("typesafe/jev-1.14", "typesafe/jev-1.14"),
        )
        with self.assertRaises(ValueError):
            normalize_model_name("")
        with self.assertRaises(ValueError):
            normalize_model_name("opencode/")

    def test_app_config_redacts_api_key_in_repr(self) -> None:
        secret = "sk-super-secret-do-not-leak"
        fallback_secret = "sk-fallback-secret-do-not-leak"
        cfg = AppConfig(
            provider="ooencode",
            model="ooencode/jev-1.13-free",
            api_key=secret,
            fallback_api_key=fallback_secret,
        )
        self.assertEqual(cfg.provider, "opencode")
        self.assertEqual(cfg.model, "opencode/jev-1.13-free")
        self.assertEqual(cfg.api_model, "jev-1.13-free")
        self.assertNotIn(secret, repr(cfg))
        self.assertNotIn(fallback_secret, repr(cfg))
        self.assertNotIn(secret, json.dumps(cfg.to_dict(include_api_key=False)))
        self.assertNotIn(fallback_secret, json.dumps(cfg.to_dict(include_api_key=False)))

    def test_load_repo_dot_config_without_leaking_secret(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        dot_config = repo_root / ".config"
        self.assertTrue(dot_config.exists(), ".config should exist in repo root")
        mode = stat.S_IMODE(os.stat(dot_config).st_mode)
        self.assertEqual(mode, 0o600)

        cfg = load_config()
        self.assertIn(cfg.provider, ("opencode", "opencode-go", "openrouter"))
        self.assertTrue(cfg.model)
        self.assertTrue(cfg.api_model)
        self.assertTrue(cfg.api_base_url.startswith("https://"))
        self.assertGreater(len(cfg.api_key), 0)
        self.assertEqual(cfg.timeout_seconds, 30.0)
        self.assertTrue(cfg.audio_enabled)
        self.assertEqual(cfg.prebuffer_events, DEFAULT_PREBUFFER_EVENTS)
        self.assertEqual(cfg.queue_maxsize, DEFAULT_QUEUE_MAXSIZE)
        self.assertEqual(cfg.composition_context_max_beats, DEFAULT_COMPOSITION_CONTEXT_MAX_BEATS)
        self.assertEqual(cfg.composition_context_max_chars, DEFAULT_COMPOSITION_CONTEXT_MAX_CHARS)
        self.assertEqual(cfg.superposition_candidates, DEFAULT_SUPERPOSITION_CANDIDATES)
        self.assertEqual(cfg.superposition_max_retries, DEFAULT_SUPERPOSITION_MAX_RETRIES)
        self.assertEqual(cfg.max_tension_beats, DEFAULT_MAX_TENSION_BEATS)
        self.assertGreaterEqual(cfg.sampling_temperature, 0.0)
        self.assertLessEqual(cfg.sampling_temperature, 2.0)
        self.assertGreaterEqual(cfg.sampling_top_p, 0.1)
        self.assertLessEqual(cfg.sampling_top_p, 1.0)
        self.assertTrue(bool(cfg.composition_principles.strip()))
        legacy_bpm_key = "default_" + "bpm"
        legacy_measures_key = "max_" + "measures"
        self.assertFalse(hasattr(cfg, legacy_bpm_key))
        self.assertFalse(hasattr(cfg, legacy_measures_key))
        self.assertFalse(hasattr(cfg, "parallel_hands"))
        self.assertNotIn(legacy_bpm_key, cfg.to_dict())
        self.assertNotIn(legacy_measures_key, cfg.to_dict())
        self.assertNotIn("parallel_hands", cfg.to_dict())
        self.assertNotIn(cfg.api_key, repr(cfg))
        if cfg.fallback_api_key:
            self.assertNotIn(cfg.fallback_api_key, repr(cfg))

    def test_prebuffer_and_queue_maxsize_defaults_loading_and_clamping(self) -> None:
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.prebuffer_events, 8)
        self.assertEqual(default_cfg.queue_maxsize, 32)

        clamped_cfg = AppConfig(prebuffer_events=0, queue_maxsize=2)
        self.assertEqual(clamped_cfg.prebuffer_events, 1)
        self.assertEqual(clamped_cfg.queue_maxsize, 2)

        clamped_queue = AppConfig(prebuffer_events=5, queue_maxsize=2)
        self.assertEqual(clamped_queue.prebuffer_events, 5)
        self.assertEqual(clamped_queue.queue_maxsize, 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            legacy_cfg_path = tmp / ".config.legacy"
            legacy_cfg_path.write_text(
                json.dumps({"model": "opencode/jev-1.13-free", "api_key": "k"}),
                encoding="utf-8",
            )
            legacy_cfg = load_config(legacy_cfg_path)
            self.assertEqual(legacy_cfg.prebuffer_events, 8)
            self.assertEqual(legacy_cfg.queue_maxsize, 32)

            custom_cfg_path = tmp / ".config.custom"
            custom_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "prebuffer_events": 4,
                        "queue_maxsize": 12,
                    }
                ),
                encoding="utf-8",
            )
            custom_cfg = load_config(custom_cfg_path)
            self.assertEqual(custom_cfg.prebuffer_events, 4)
            self.assertEqual(custom_cfg.queue_maxsize, 12)
            self.assertEqual(custom_cfg.to_dict()["prebuffer_events"], 4)
            self.assertEqual(custom_cfg.to_dict()["queue_maxsize"], 12)

    def test_config_example_has_queue_fields_and_placeholder_key(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        example_data = json.loads((repo_root / ".config.example").read_text(encoding="utf-8"))
        self.assertEqual(example_data["prebuffer_events"], 8)
        self.assertEqual(example_data["queue_maxsize"], 32)
        self.assertEqual(example_data["composition_context_max_beats"], 64)
        self.assertEqual(example_data["composition_context_max_chars"], 12000)
        self.assertEqual(example_data["superposition_candidates"], 3)
        self.assertEqual(example_data["superposition_max_retries"], 2)
        self.assertEqual(example_data["max_tension_beats"], 2)
        self.assertEqual(example_data["sampling_temperature"], 0.0)
        self.assertEqual(example_data["sampling_top_p"], 0.92)
        self.assertTrue(example_data["speculative_prefetch"])
        self.assertIsInstance(example_data["composition_principles"], str)
        self.assertTrue(example_data["composition_principles"].strip())
        self.assertNotIn("parallel_hands", example_data)
        self.assertNotIn("max_" + "measures", example_data)
        self.assertNotIn("default_" + "bpm", example_data)
        self.assertEqual(example_data["api_key"], "YOUR_OPENCODE_API_KEY")

    def test_speculative_prefetch_and_legacy_unknown_keys_ignored(self) -> None:
        self.assertFalse(hasattr(config_mod, "DEFAULT_PARALLEL_HANDS"))
        default_cfg = AppConfig()
        self.assertTrue(DEFAULT_SPECULATIVE_PREFETCH)
        self.assertFalse(hasattr(default_cfg, "parallel_hands"))
        self.assertTrue(default_cfg.speculative_prefetch)
        self.assertNotIn("parallel_hands", default_cfg.to_dict())
        self.assertTrue(default_cfg.to_dict()["speculative_prefetch"])
        self.assertNotIn("parallel_hands", repr(default_cfg))
        self.assertIn("speculative_prefetch=True", repr(default_cfg))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            legacy_cfg_path = tmp / ".config.legacy"
            legacy_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "parallel_hands": False,
                        "max_" + "measures": 16,
                        "default_" + "bpm": 120,
                        "legacy_unused_flag": "ignore-me",
                    }
                ),
                encoding="utf-8",
            )
            legacy_cfg = load_config(legacy_cfg_path)
            self.assertFalse(hasattr(legacy_cfg, "parallel_hands"))
            self.assertFalse(hasattr(legacy_cfg, "legacy_unused_flag"))
            self.assertNotIn("parallel_hands", legacy_cfg.to_dict())
            self.assertNotIn("legacy_unused_flag", legacy_cfg.to_dict())
            self.assertTrue(legacy_cfg.speculative_prefetch)

            custom_cfg_path = tmp / ".config.custom"
            custom_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "speculative_prefetch": False,
                    }
                ),
                encoding="utf-8",
            )
            custom_cfg = load_config(custom_cfg_path)
            self.assertFalse(custom_cfg.speculative_prefetch)
            self.assertFalse(custom_cfg.to_dict()["speculative_prefetch"])
            self.assertIn("speculative_prefetch=False", repr(custom_cfg))

            auth_path = tmp / "auth.json"
            auth_path.write_text(
                json.dumps({"opencode": {"type": "api", "key": "k"}}),
                encoding="utf-8",
            )
            boot_path = tmp / ".config.boot"
            boot_cfg = bootstrap_config_from_opencode(config_path=boot_path, auth_path=auth_path)
            self.assertTrue(boot_cfg.speculative_prefetch)
            self.assertFalse(hasattr(boot_cfg, "parallel_hands"))
            boot_json = json.loads(boot_path.read_text(encoding="utf-8"))
            self.assertNotIn("parallel_hands", boot_json)
            self.assertTrue(boot_json["speculative_prefetch"])

    def test_sampling_temperature_and_top_p_defaults_loading_and_clamping(self) -> None:
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.sampling_temperature, 0.0)
        self.assertEqual(default_cfg.sampling_top_p, 0.92)

        clamped_low = AppConfig(sampling_temperature=-1.5, sampling_top_p=-0.2)
        self.assertEqual(clamped_low.sampling_temperature, 0.0)
        self.assertEqual(clamped_low.sampling_top_p, 0.1)

        clamped_high = AppConfig(sampling_temperature=5.0, sampling_top_p=1.5)
        self.assertEqual(clamped_high.sampling_temperature, 2.0)
        self.assertEqual(clamped_high.sampling_top_p, 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            legacy_cfg_path = tmp / ".config.legacy"
            legacy_cfg_path.write_text(
                json.dumps({"model": "opencode/jev-1.13-free", "api_key": "k"}),
                encoding="utf-8",
            )
            legacy_cfg = load_config(legacy_cfg_path)
            self.assertEqual(legacy_cfg.sampling_temperature, 0.0)
            self.assertEqual(legacy_cfg.sampling_top_p, 0.92)

            custom_cfg_path = tmp / ".config.custom"
            custom_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "sampling_temperature": 0.85,
                        "sampling_top_p": 0.9,
                    }
                ),
                encoding="utf-8",
            )
            custom_cfg = load_config(custom_cfg_path)
            self.assertAlmostEqual(custom_cfg.sampling_temperature, 0.85)
            self.assertAlmostEqual(custom_cfg.sampling_top_p, 0.9)
            self.assertAlmostEqual(custom_cfg.to_dict()["sampling_temperature"], 0.85)
            self.assertAlmostEqual(custom_cfg.to_dict()["sampling_top_p"], 0.9)
            self.assertIn("sampling_temperature=0.85", repr(custom_cfg))
            self.assertIn("sampling_top_p=0.9", repr(custom_cfg))

    def test_composition_context_and_superposition_defaults_loading_and_clamping(self) -> None:
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.composition_context_max_beats, 64)
        self.assertEqual(default_cfg.composition_context_max_chars, 12000)
        self.assertEqual(default_cfg.superposition_candidates, 3)
        self.assertEqual(default_cfg.superposition_max_retries, 2)
        self.assertEqual(default_cfg.max_tension_beats, 2)

        clamped_low = AppConfig(
            composition_context_max_beats=1,
            composition_context_max_chars=100,
            superposition_candidates=0,
            superposition_max_retries=-3,
            max_tension_beats=0,
        )
        self.assertEqual(clamped_low.composition_context_max_beats, 4)
        self.assertEqual(clamped_low.composition_context_max_chars, 512)
        self.assertEqual(clamped_low.superposition_candidates, 1)
        self.assertEqual(clamped_low.superposition_max_retries, 0)
        self.assertEqual(clamped_low.max_tension_beats, 1)

        clamped_high = AppConfig(
            superposition_candidates=99,
            superposition_max_retries=99,
            max_tension_beats=99,
        )
        self.assertEqual(clamped_high.superposition_candidates, 5)
        self.assertEqual(clamped_high.superposition_max_retries, 5)
        self.assertEqual(clamped_high.max_tension_beats, 8)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            legacy_cfg_path = tmp / ".config.legacy"
            legacy_cfg_path.write_text(
                json.dumps({"model": "opencode/jev-1.13-free", "api_key": "k"}),
                encoding="utf-8",
            )
            legacy_cfg = load_config(legacy_cfg_path)
            self.assertEqual(legacy_cfg.composition_context_max_beats, 64)
            self.assertEqual(legacy_cfg.composition_context_max_chars, 12000)
            self.assertEqual(legacy_cfg.superposition_candidates, 3)
            self.assertEqual(legacy_cfg.superposition_max_retries, 2)
            self.assertEqual(legacy_cfg.max_tension_beats, 2)

            custom_cfg_path = tmp / ".config.custom"
            custom_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "composition_context_max_beats": 48,
                        "composition_context_max_chars": 8000,
                        "superposition_candidates": 4,
                        "superposition_max_retries": 3,
                        "max_tension_beats": 4,
                    }
                ),
                encoding="utf-8",
            )
            custom_cfg = load_config(custom_cfg_path)
            self.assertEqual(custom_cfg.composition_context_max_beats, 48)
            self.assertEqual(custom_cfg.composition_context_max_chars, 8000)
            self.assertEqual(custom_cfg.superposition_candidates, 4)
            self.assertEqual(custom_cfg.superposition_max_retries, 3)
            self.assertEqual(custom_cfg.max_tension_beats, 4)
            self.assertEqual(custom_cfg.to_dict()["composition_context_max_beats"], 48)
            self.assertEqual(custom_cfg.to_dict()["composition_context_max_chars"], 8000)
            self.assertEqual(custom_cfg.to_dict()["superposition_candidates"], 4)
            self.assertEqual(custom_cfg.to_dict()["superposition_max_retries"], 3)
            self.assertEqual(custom_cfg.to_dict()["max_tension_beats"], 4)

    def test_composition_principles_defaults_override_and_fallback(self) -> None:
        self.assertTrue(DEFAULT_COMPOSITION_PRINCIPLES.strip())
        for heading in (
            "Featured Solo Performance",
            "Form & Phrase Arc",
            "Motif & Development",
            "Implied Harmony & Line",
            "Breath & Phrasing",
            "Expression & Register",
        ):
            self.assertIn(heading, DEFAULT_COMPOSITION_PRINCIPLES)
        self.assertNotIn("Ped.", DEFAULT_COMPOSITION_PRINCIPLES)
        self.assertNotIn("una corda", DEFAULT_COMPOSITION_PRINCIPLES)
        self.assertNotIn("V:2", DEFAULT_COMPOSITION_PRINCIPLES)

        default_cfg = AppConfig()
        self.assertEqual(default_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)
        self.assertEqual(
            default_cfg.to_dict()["composition_principles"], DEFAULT_COMPOSITION_PRINCIPLES
        )
        self.assertIn("composition_principles='<default>'", repr(default_cfg))

        blank_cfg = AppConfig(composition_principles="   \n\t  ")
        self.assertEqual(blank_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)
        none_cfg = AppConfig(composition_principles=None)  # type: ignore[arg-type]
        self.assertEqual(none_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)

        custom_cfg = AppConfig(composition_principles="  Counterpoint & clear cadences  ")
        self.assertEqual(custom_cfg.composition_principles, "Counterpoint & clear cadences")
        self.assertEqual(
            custom_cfg.to_dict()["composition_principles"], "Counterpoint & clear cadences"
        )
        self.assertIn("composition_principles='<custom:29ch>'", repr(custom_cfg))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            legacy_cfg_path = tmp / ".config.legacy"
            legacy_cfg_path.write_text(
                json.dumps({"model": "opencode/jev-1.13-free", "api_key": "k"}),
                encoding="utf-8",
            )
            legacy_cfg = load_config(legacy_cfg_path)
            self.assertEqual(legacy_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)

            whitespace_cfg_path = tmp / ".config.blank"
            whitespace_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "composition_principles": "   \t\n ",
                    }
                ),
                encoding="utf-8",
            )
            whitespace_cfg = load_config(whitespace_cfg_path)
            self.assertEqual(whitespace_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)

            null_cfg_path = tmp / ".config.null"
            null_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "composition_principles": None,
                    }
                ),
                encoding="utf-8",
            )
            null_cfg = load_config(null_cfg_path)
            self.assertEqual(null_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)

            custom_cfg_path = tmp / ".config.custom"
            custom_cfg_path.write_text(
                json.dumps(
                    {
                        "model": "opencode/jev-1.13-free",
                        "api_key": "k",
                        "composition_principles": "  Baroque two-part invention style  ",
                    }
                ),
                encoding="utf-8",
            )
            loaded_custom = load_config(custom_cfg_path)
            self.assertEqual(
                loaded_custom.composition_principles, "Baroque two-part invention style"
            )

            auth_path = tmp / "auth.json"
            auth_path.write_text(
                json.dumps({"opencode": {"type": "api", "key": "k"}}),
                encoding="utf-8",
            )
            boot_path = tmp / ".config.boot"
            boot_cfg = bootstrap_config_from_opencode(config_path=boot_path, auth_path=auth_path)
            self.assertEqual(boot_cfg.composition_principles, DEFAULT_COMPOSITION_PRINCIPLES)
            boot_json = json.loads(boot_path.read_text(encoding="utf-8"))
            self.assertEqual(boot_json["composition_principles"], DEFAULT_COMPOSITION_PRINCIPLES)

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

    def test_bootstrap_config_from_opencode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            auth_path = tmp / "auth.json"
            cfg_path = tmp / ".config"
            auth_path.write_text(
                json.dumps(
                    {
                        "opencode": {"type": "api", "key": "fake-opencode-key"},
                        "opencode-go": {"type": "api", "key": "fake-opencode-go-key"},
                    }
                ),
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
            self.assertEqual(cfg.fallback_api_key, "fake-opencode-go-key")
            self.assertEqual(stat.S_IMODE(os.stat(cfg_path).st_mode), 0o600)

            reloaded = load_config(cfg_path)
            self.assertEqual(reloaded.api_key, "fake-opencode-key")
            self.assertEqual(reloaded.fallback_api_key, "fake-opencode-go-key")

    def test_bootstrap_missing_auth_falls_back_to_empty_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / ".config"
            cfg = bootstrap_config_from_opencode(
                config_path=cfg_path,
                auth_path=tmp / "missing-auth.json",
            )
            self.assertEqual(cfg.api_key, "")

    def test_instrument_config_defaults_loading_and_prompt(self) -> None:
        from brass_demo.config import DEFAULT_INSTRUMENT
        from brass_demo.decision_client import build_instrument_prompt

        self.assertEqual(DEFAULT_INSTRUMENT, "tuba")
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.instrument, "tuba")
        self.assertEqual(default_cfg.to_dict()["instrument"], "tuba")

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".config"
            cfg_path.write_text(json.dumps({"instrument": "trumpet"}), encoding="utf-8")
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.instrument, "trumpet")

        client = SystemOneDecisionClient(AppConfig(instrument="euphonium"))
        self.addCleanup(client.close)
        self.assertIn("Euphonium", client.instrument_prompt)
        self.assertIn("E2 to Bb4", client.instrument_prompt)
        self.assertIn("conical-bore", client.instrument_prompt)
        self.assertIn("breathable", client.instrument_prompt)
        self.assertIn("sixteenth notes", client.instrument_prompt)
        self.assertIn("Tuba", build_instrument_prompt("tuba"))
        self.assertIn("E1 to C4", build_instrument_prompt("tuba"))
        self.assertIn("BBb contrabass", build_instrument_prompt("tuba"))
        self.assertIn("Agile, bright lead brass voice", build_instrument_prompt("trumpet"))
        with self.assertRaises(ValueError):
            AppConfig(instrument="baritone_euphonium")

    def test_style_config_defaults_loading_and_prompt(self) -> None:
        from brass_demo.config import DEFAULT_STYLE
        from brass_demo.decision_client import build_style_prompt

        self.assertEqual(DEFAULT_STYLE, "random")
        default_cfg = AppConfig()
        self.assertEqual(default_cfg.style, "random")
        self.assertEqual(default_cfg.to_dict()["style"], "random")
        self.assertIn("style='random'", repr(default_cfg))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / ".config"
            cfg_path.write_text(json.dumps({"style": "Big band"}), encoding="utf-8")
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.style, "big_band")

            cfg_path.write_text(json.dumps({"style": "brass-fanfare"}), encoding="utf-8")
            loaded_fanfare = load_config(cfg_path)
            self.assertEqual(loaded_fanfare.style, "brass_fanfare")

        big_band_prompt = build_style_prompt("big_band")
        self.assertIn("Big band", big_band_prompt)
        self.assertIn("id=big_band", big_band_prompt)
        self.assertIn("syncopated", big_band_prompt.lower())

        with self.assertRaises(ValueError):
            AppConfig(style="polka_march")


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
        self.addCleanup(client.close)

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
        self.addCleanup(public_client.close)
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
        self.addCleanup(client.close)
        self.assertEqual(client.endpoint, "https://opencode.ai/inference/systemone/v1/systemone")
        req = client._build_request({"model": "jev-1.13-free", "state": "s", "questions": {}})
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["authorization"], "Bearer tok")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertEqual(headers["accept"], "application/json")
        self.assertEqual(headers["user-agent"], "opencode/latest/2.3.0/opencode")
        self.assertEqual(headers["typesafe-danger-zone-images"], "true")

    def test_openrouter_endpoint_and_vendor_prefixed_model(self) -> None:
        cfg = AppConfig(
            provider="openrouter",
            model="typesafe/jev-1.14",
            api_base_url="https://openrouter.ai/api/v1/systemone",
            api_key="or-test-key",
        )
        self.assertEqual(cfg.provider, "openrouter")
        self.assertEqual(cfg.model, "typesafe/jev-1.14")
        self.assertEqual(cfg.api_model, "typesafe/jev-1.14")

        captured_urls: list[str] = []
        captured_models: list[str] = []

        def transport(req: urllib.request.Request) -> bytes:
            captured_urls.append(req.full_url)
            body = json.loads((req.data or b"{}").decode("utf-8"))
            captured_models.append(body.get("model", ""))
            return b'{"model":"typesafe/jev-1.14","answers":{"q1":{"type":"choice","choice":"a"}}}'

        client = SystemOneDecisionClient(cfg, transport=transport)
        self.addCleanup(client.close)
        self.assertEqual(client.endpoint, "https://openrouter.ai/api/v1/systemone")
        res = client.decide(
            state={"measure": 1},
            questions=[DecisionQuestion("q1", "choice", "Pick", {"a": None, "b": None})],
        )
        self.assertEqual(captured_urls, ["https://openrouter.ai/api/v1/systemone"])
        self.assertEqual(captured_models, ["typesafe/jev-1.14"])
        self.assertEqual(res.model, "typesafe/jev-1.14")
        self.assertEqual(res.answers["q1"].choice, "a")

    def test_http_and_network_error_wrapping(self) -> None:
        cfg = AppConfig(api_base_url="http://127.0.0.1:9", api_key="secret")
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None, "b": None})]

        http_err = urllib.error.HTTPError(
            url=f"{cfg.api_base_url}/systemone",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )
        try:
            def raise_http(_req: Any) -> bytes:
                raise http_err

            client = SystemOneDecisionClient(cfg, transport=raise_http)
            self.addCleanup(client.close)
            with self.assertRaises(DecisionModelError) as ctx:
                client.decide("state", q)
            self.assertIn("503", str(ctx.exception))
            self.assertNotIn("secret", str(ctx.exception))
        finally:
            http_err.close()

        status_client = SystemOneDecisionClient(
            cfg,
            transport=lambda _req: (502, b"bad gateway upstream"),
        )
        self.addCleanup(status_client.close)
        with self.assertRaises(DecisionModelError) as ctx2:
            status_client.decide("state", q)
        self.assertIn("502", str(ctx2.exception))
        self.assertNotIn("secret", str(ctx2.exception))

        def raise_url(_req: Any) -> bytes:
            raise urllib.error.URLError("connection refused")

        net_client = SystemOneDecisionClient(cfg, transport=raise_url)
        self.addCleanup(net_client.close)
        with self.assertRaises(DecisionModelError):
            net_client.decide("state", q)

    def test_http_429_switches_to_fallback_api_key_and_retries_once(self) -> None:
        cfg = AppConfig(
            api_base_url="http://127.0.0.1:9/v1",
            api_key="primary-free-key",
            fallback_api_key="fallback-go-key",
        )
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None, "b": None})]
        seen_auth: list[str] = []

        def transport(req: urllib.request.Request) -> tuple[int, bytes]:
            headers = {k.lower(): v for k, v in req.header_items()}
            auth = headers.get("authorization", "")
            seen_auth.append(auth)
            if auth == "Bearer primary-free-key":
                return (429, b'{"error":{"type":"FreeUsageLimitError","message":"Free usage limit"}}')
            return (
                200,
                b'{"model":"jev-1.13-free","answers":{"q1":{"type":"choice","choice":"b"}}}',
            )

        client = SystemOneDecisionClient(cfg, transport=transport)
        self.addCleanup(client.close)
        res1 = client.decide("step-1", q)
        self.assertEqual(res1.answers["q1"].choice, "b")
        self.assertEqual(
            seen_auth,
            ["Bearer primary-free-key", "Bearer fallback-go-key"],
        )

        # Subsequent call uses fallback key directly without re-hitting the exhausted primary key
        res2 = client.decide("step-2", q)
        self.assertEqual(res2.answers["q1"].choice, "b")
        self.assertEqual(
            seen_auth,
            ["Bearer primary-free-key", "Bearer fallback-go-key", "Bearer fallback-go-key"],
        )

    def test_invalid_json_and_missing_answers_raise(self) -> None:
        cfg = AppConfig(api_base_url="http://localhost/v1", api_key="k")
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None})]

        for payload in (
            b"not-json",
            b'{"error": "bad model"}',
            b'{"model": "jev-1.13-free"}',
        ):
            client = SystemOneDecisionClient(cfg, transport=lambda _req, p=payload: p)
            with self.assertRaises(DecisionModelError):
                client.decide("s", q)
            client.close()

        empty_client = SystemOneDecisionClient(cfg)
        self.addCleanup(empty_client.close)
        with self.assertRaises(DecisionModelError):
            empty_client.decide("s", [])

    def test_keepalive_connection_reuse_httpx_and_stdlib(self) -> None:
        backends = [False]
        if httpx is not None:
            backends.insert(0, True)

        for use_httpx in backends:
            with self.subTest(use_httpx=use_httpx):
                connection_count = 0
                request_count = 0
                captured_headers: list[dict[str, str | None]] = []

                class KeepAliveHandler(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def setup(self) -> None:
                        nonlocal connection_count
                        connection_count += 1
                        super().setup()

                    def do_POST(self) -> None:  # noqa: N802
                        nonlocal request_count
                        request_count += 1
                        length = int(self.headers.get("Content-Length", "0"))
                        _ = self.rfile.read(length)
                        captured_headers.append(
                            {
                                "auth": self.headers.get("Authorization"),
                                "ua": self.headers.get("User-Agent"),
                                "ts": self.headers.get("TypeSafe-Danger-Zone-Images"),
                                "conn": self.headers.get("Connection"),
                            }
                        )
                        body = json.dumps(
                            {
                                "model": "jev-1.13-free",
                                "answers": {"q1": {"type": "choice", "choice": "opt_a"}},
                            }
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                        return

                server = self._start_server(KeepAliveHandler)
                cfg = AppConfig(
                    api_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                    api_key="keepalive-tok",
                    timeout_seconds=5.0,
                )
                client = SystemOneDecisionClient(cfg, use_httpx=use_httpx)
                q = [DecisionQuestion("q1", "choice", "Pick", {"opt_a": None})]

                for idx in range(3):
                    res = client.decide(state=f"step-{idx}", questions=q)
                    self.assertEqual(res.answers["q1"].choice, "opt_a")

                self.assertEqual(request_count, 3)
                self.assertEqual(connection_count, 1)
                self.assertEqual(captured_headers[0]["auth"], "Bearer keepalive-tok")
                self.assertEqual(captured_headers[0]["ua"], "opencode/latest/2.3.0/opencode")
                self.assertEqual(captured_headers[0]["ts"], "true")

                client.close()
                with self.assertRaises(DecisionModelError):
                    client.decide(state="after-close", questions=q)

    def test_stale_keepalive_socket_retries_once_and_recovers(self) -> None:
        cfg = AppConfig(api_base_url="http://localhost/v1", api_key="k")
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None})]

        # 1) Transport-seam stale error assertions (RemoteDisconnected, BrokenPipeError, ConnectionResetError)
        for stale_exc in (
            http.client.RemoteDisconnected("peer closed"),
            BrokenPipeError("broken pipe"),
            ConnectionResetError("reset by peer"),
        ):
            with self.subTest(exc=type(stale_exc).__name__):
                attempts = 0

                def flaky_transport(_req: Any, err: BaseException = stale_exc) -> bytes:
                    nonlocal attempts
                    attempts += 1
                    if attempts == 1:
                        raise err
                    return b'{"model":"jev-1.13-free","answers":{"q1":{"type":"choice","choice":"a"}}}'

                client = SystemOneDecisionClient(cfg, transport=flaky_transport)
                self.addCleanup(client.close)
                res = client.decide("s", q)
                self.assertEqual(attempts, 2)
                self.assertEqual(res.answers["q1"].choice, "a")

        # 2) Persistent stale disconnects fail cleanly after 1 retry (2 total attempts)
        persistent_attempts = 0

        def always_stale(_req: Any) -> bytes:
            nonlocal persistent_attempts
            persistent_attempts += 1
            raise http.client.RemoteDisconnected("always closed")

        failing_client = SystemOneDecisionClient(cfg, transport=always_stale)
        self.addCleanup(failing_client.close)
        with self.assertRaises(DecisionModelError):
            failing_client.decide("s", q)
        self.assertEqual(persistent_attempts, 2)

        # 3) Real socket test for stdlib keep-alive pool dropping mid-request and recovering on retry
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(5)
        port = srv.getsockname()[1]
        self.addCleanup(srv.close)

        def serve_drop_then_recover() -> None:
            ok_body = b'{"model":"jev-1.13-free","answers":{"q1":{"type":"choice","choice":"a"}}}'
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(ok_body)}\r\n\r\n".encode("ascii")
                + ok_body
            )
            c1, _ = srv.accept()
            c1.recv(4096)
            c1.sendall(resp)
            # Read 2nd request on same pooled socket, then abruptly drop without replying
            c1.recv(4096)
            c1.close()

            c2, _ = srv.accept()
            c2.recv(4096)
            c2.sendall(resp)
            c2.close()

        thread = threading.Thread(target=serve_drop_then_recover, daemon=True)
        thread.start()

        stdlib_client = SystemOneDecisionClient(
            AppConfig(api_base_url=f"http://127.0.0.1:{port}/v1", api_key="k", timeout_seconds=3.0),
            use_httpx=False,
        )
        self.addCleanup(stdlib_client.close)
        r1 = stdlib_client.decide("first", q)
        r2 = stdlib_client.decide("second", q)
        self.assertEqual(r1.answers["q1"].choice, "a")
        self.assertEqual(r2.answers["q1"].choice, "a")

    def test_cancellation_before_and_during_request(self) -> None:
        cfg = AppConfig(api_base_url="http://localhost/v1", api_key="k", timeout_seconds=5.0)
        q = [DecisionQuestion("q1", "choice", "Pick", {"a": None})]

        called = False

        def fail_if_called(_req: Any) -> bytes:
            nonlocal called
            called = True
            return b"{}"

        client = SystemOneDecisionClient(cfg, transport=fail_if_called)
        self.addCleanup(client.close)

        pre_cancel = threading.Event()
        pre_cancel.set()
        with self.assertRaises(DecisionModelError):
            client.decide("s", q, cancel_event=pre_cancel)
        self.assertFalse(called)

        # Mid-flight cancellation against slow server
        release_server = threading.Event()

        class SlowHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                release_server.wait(timeout=3.0)
                self.close_connection = True
                body = b'{"model":"jev-1.13-free","answers":{}}'
                try:
                    self.send_response(200)
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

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
        self.addCleanup(slow_client.close)
        mid_cancel = threading.Event()
        timer = threading.Timer(0.08, mid_cancel.set)
        timer.start()
        try:
            with self.assertRaises(DecisionModelError):
                slow_client.decide("s", q, cancel_event=mid_cancel)
        finally:
            timer.cancel()
            release_server.set()

    def test_concurrent_thread_safety_and_httpx_mock_transport(self) -> None:
        q = [DecisionQuestion("q1", "choice", "Pick", {"opt_a": None})]

        class ConcurrentHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                body = json.dumps(
                    {
                        "model": "jev-1.13-free",
                        "answers": {
                            "q1": {"type": "choice", "choice": str(req_json["state"])}
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = self._start_server(ConcurrentHandler)
        for use_httpx in ([True, False] if httpx is not None else [False]):
            with self.subTest(use_httpx=use_httpx):
                client = SystemOneDecisionClient(
                    AppConfig(
                        api_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                        api_key="thread-tok",
                        timeout_seconds=5.0,
                    ),
                    use_httpx=use_httpx,
                )
                self.addCleanup(client.close)
                results: dict[int, str | None] = {}
                errors: list[BaseException] = []
                lock = threading.Lock()

                def worker(idx: int) -> None:
                    try:
                        res = client.decide(state=f"s-{idx}", questions=q)
                        with lock:
                            results[idx] = res.answers["q1"].choice
                    except BaseException as exc:  # noqa: BLE001
                        with lock:
                            errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)

                self.assertEqual(errors, [])
                self.assertEqual(results, {i: f"s-{i}" for i in range(6)})

        if httpx is not None:
            mock_calls = 0

            def handler(request: Any) -> Any:
                nonlocal mock_calls
                mock_calls += 1
                self.assertEqual(request.headers["authorization"], "Bearer mock-tok")
                self.assertEqual(request.headers["user-agent"], "opencode/latest/2.3.0/opencode")
                self.assertEqual(request.headers["typesafe-danger-zone-images"], "true")
                return httpx.Response(
                    200,
                    json={
                        "model": "jev-1.13-free",
                        "answers": {"q1": {"type": "choice", "choice": "opt_a"}},
                    },
                )

            mock_client = SystemOneDecisionClient(
                AppConfig(api_base_url="https://opencode.ai/inference/systemone/v1", api_key="mock-tok"),
                transport=httpx.MockTransport(handler),
            )
            self.addCleanup(mock_client.close)
            res = mock_client.decide("mock-state", q)
            self.assertEqual(mock_calls, 1)
            self.assertEqual(res.answers["q1"].choice, "opt_a")

    def test_concurrent_decide_calls_execute_in_parallel(self) -> None:
        q = [DecisionQuestion("q1", "choice", "Pick", {"opt_a": None})]

        class SlowParallelHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(length).decode("utf-8"))
                time.sleep(0.10)
                body = json.dumps(
                    {
                        "model": "jev-1.13-free",
                        "answers": {
                            "q1": {"type": "choice", "choice": str(req_json["state"])}
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = self._start_server(SlowParallelHandler)
        for use_httpx in ([True, False] if httpx is not None else [False]):
            with self.subTest(use_httpx=use_httpx):
                client = SystemOneDecisionClient(
                    AppConfig(
                        api_base_url=f"http://127.0.0.1:{server.server_port}/v1",
                        api_key="parallel-tok",
                        timeout_seconds=5.0,
                    ),
                    use_httpx=use_httpx,
                )
                self.addCleanup(client.close)

                # Warm pool/thread-local check not needed for parallel timing; 3 calls at 100ms each
                # would take >= 300ms if serialized, and ~100ms when truly concurrent.
                started = time.monotonic()
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(client.decide, f"p-{i}", q) for i in range(3)]
                    choices = [f.result(timeout=5.0).answers["q1"].choice for f in futures]
                elapsed_ms = (time.monotonic() - started) * 1000.0

                self.assertEqual(choices, ["p-0", "p-1", "p-2"])
                self.assertLess(elapsed_ms, 220.0)

                if use_httpx:
                    httpx_client = client._get_httpx_client()
                    pool_limits = httpx_client._transport._pool._max_connections
                    keepalive_limits = httpx_client._transport._pool._max_keepalive_connections
                    self.assertEqual(pool_limits, 16)
                    self.assertEqual(keepalive_limits, 16)
                else:
                    self.assertEqual(len(client._stdlib_connections), 3)
                    client.close()
                    self.assertEqual(len(client._stdlib_connections), 0)

        if httpx is not None:
            def mock_handler(request: Any) -> Any:
                payload = json.loads(request.content.decode("utf-8"))
                time.sleep(0.10)
                return httpx.Response(
                    200,
                    json={
                        "model": "jev-1.13-free",
                        "answers": {
                            "q1": {"type": "choice", "choice": str(payload["state"])}
                        },
                    },
                )

            mock_client = SystemOneDecisionClient(
                AppConfig(api_base_url="https://opencode.ai/inference/systemone/v1", api_key="mock-tok"),
                transport=httpx.MockTransport(mock_handler),
            )
            self.addCleanup(mock_client.close)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(mock_client.decide, f"m-{i}", q) for i in range(3)]
                mock_choices = [f.result(timeout=5.0).answers["q1"].choice for f in futures]
            elapsed_ms = (time.monotonic() - started) * 1000.0
            self.assertEqual(mock_choices, ["m-0", "m-1", "m-2"])
            self.assertLess(elapsed_ms, 220.0)


if __name__ == "__main__":
    unittest.main()
