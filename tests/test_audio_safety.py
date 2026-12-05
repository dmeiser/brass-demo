"""Thread-safety and monophonic transition tests for piano_demo.audio."""

from __future__ import annotations

import math
import struct
import sys
import threading
import time
import types
import unittest
from unittest import mock

from piano_demo.audio import (
    _MAX_CLI_PROCS,
    _MAX_NOTE_DURATION_SEC,
    _TRANSITION_FADE_SEC,
    PianoAudioSynth,
    synthesize_brass_pcm,
    synthesize_chord_pcm,
)
from piano_demo.models import ActiveNote, midi_to_freq, midi_to_note_name


def _make_note(
    midi: int,
    duration_beats: float = 1.0,
    velocity: int = 100,
    articulation: str = "legato",
) -> ActiveNote:
    return ActiveNote(
        midi=midi,
        note_name=midi_to_note_name(midi),
        voice="V1",
        duration_beats=duration_beats,
        remaining_beats=duration_beats,
        velocity=velocity,
        articulation=articulation,
    )


def _goertzel_power(samples: tuple[int, ...], freq_hz: float, sample_rate: int) -> float:
    """Compute narrowband power at freq_hz over a PCM window."""
    if not samples:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / sample_rate
    coeff = 2.0 * math.cos(omega)
    q1 = 0.0
    q2 = 0.0
    for s in samples:
        q0 = coeff * q1 - q2 + float(s)
        q2 = q1
        q1 = q0
    power = q1 * q1 + q2 * q2 - coeff * q1 * q2
    return power / (len(samples) * len(samples))


class _StrictMockStream:
    """Mock PortAudio stream enforcing single-thread access and no double-close."""

    def __init__(
        self,
        tracker: _StrictCallTracker,
        write_delay_sec: float = 0.002,
        capture_pcm: bool = False,
    ) -> None:
        self._tracker = tracker
        self._write_delay_sec = write_delay_sec
        self._capture_pcm = capture_pcm
        self._stopped = False
        self._closed = False
        self.write_sizes: list[int] = []
        self.written_frames: list[bytes] = []

    def write(self, data: bytes) -> None:
        self._tracker.record("stream.write")
        if self._closed:
            raise AssertionError("stream.write() called after stream.close()!")
        self.write_sizes.append(len(data))
        if self._capture_pcm:
            self.written_frames.append(data)
        self._tracker.first_write_event.set()
        if self._write_delay_sec > 0:
            time.sleep(self._write_delay_sec)

    def stop_stream(self) -> None:
        self._tracker.record("stream.stop_stream")
        if self._closed:
            raise AssertionError("stream.stop_stream() called after stream.close()!")
        if self._stopped:
            raise AssertionError("stream.stop_stream() called twice on same stream!")
        self._stopped = True

    def close(self) -> None:
        self._tracker.record("stream.close")
        if self._closed:
            raise AssertionError("Double-close detected on PyAudio stream!")
        self._closed = True


class _StrictMockPyAudio:
    """Mock PyAudio instance enforcing single-thread ownership and clean termination."""

    def __init__(
        self,
        tracker: _StrictCallTracker,
        write_delay_sec: float = 0.002,
        fail_open: bool = False,
        capture_pcm: bool = False,
    ) -> None:
        self._tracker = tracker
        self._write_delay_sec = write_delay_sec
        self._fail_open = fail_open
        self._capture_pcm = capture_pcm
        self._terminated = False
        self.streams: list[_StrictMockStream] = []
        self._tracker.record("PyAudio.__init__")

    def open(self, **_kwargs: object) -> _StrictMockStream:
        self._tracker.record("PyAudio.open")
        if self._terminated:
            raise AssertionError("PyAudio.open() called after terminate()!")
        if self._fail_open:
            raise RuntimeError("Simulated PortAudio open failure")
        stream = _StrictMockStream(
            self._tracker,
            write_delay_sec=self._write_delay_sec,
            capture_pcm=self._capture_pcm,
        )
        self.streams.append(stream)
        return stream

    def terminate(self) -> None:
        self._tracker.record("PyAudio.terminate")
        if self._terminated:
            raise AssertionError("Double-terminate detected on PyAudio instance!")
        self._terminated = True


class _StrictCallTracker:
    """Records every PortAudio call and verifies single-thread ownership."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[tuple[str, int, str]] = []
        self.instances: list[_StrictMockPyAudio] = []
        self.first_write_event = threading.Event()
        self.violations: list[str] = []

    def record(self, method: str) -> None:
        tid = threading.get_ident()
        tname = threading.current_thread().name
        with self._lock:
            self.calls.append((method, tid, tname))
            if tname != "piano-audio-worker":
                self.violations.append(f"{method} called on non-worker thread {tname!r} ({tid})")

    def assert_single_worker_thread(self, test: unittest.TestCase) -> None:
        test.assertEqual(self.violations, [], f"Thread violations: {self.violations}")
        tids = {tid for _, tid, _ in self.calls}
        test.assertEqual(len(tids), 1, f"PortAudio touched by multiple threads: {self.calls}")
        for inst in self.instances:
            test.assertTrue(inst._terminated, "PyAudio instance was never terminated")
            for stream in inst.streams:
                test.assertTrue(stream._closed, "PyAudio stream was never closed")


def _make_fake_pyaudio_module(
    tracker: _StrictCallTracker,
    write_delay_sec: float = 0.002,
    fail_open: bool = False,
    capture_pcm: bool = False,
) -> types.ModuleType:
    mod = types.ModuleType("pyaudio")
    mod.paInt16 = 8  # type: ignore[attr-defined]

    def _factory() -> _StrictMockPyAudio:
        inst = _StrictMockPyAudio(
            tracker,
            write_delay_sec=write_delay_sec,
            fail_open=fail_open,
            capture_pcm=capture_pcm,
        )
        tracker.instances.append(inst)
        return inst

    mod.PyAudio = _factory  # type: ignore[attr-defined]
    return mod


class TestAudioThreadSafety(unittest.TestCase):
    def test_stop_all_never_touches_stream_and_halts_promptly(self) -> None:
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(tracker, write_delay_sec=0.01)

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=22050)
            long_note = _make_note(60, duration_beats=4.0)
            synth.play_notes([long_note], bpm=60)

            self.assertTrue(
                tracker.first_write_event.wait(timeout=2.0),
                "Audio worker never reached stream.write()",
            )

            t0 = time.monotonic()
            synth.stop_all()
            stop_elapsed = time.monotonic() - t0
            self.assertLess(stop_elapsed, 0.05)

            # Wait briefly to confirm stream closes cleanly on worker without further writes.
            time.sleep(0.05)
            writes_after_stop = sum(len(s.write_sizes) for inst in tracker.instances for s in inst.streams)
            self.assertLess(writes_after_stop, 15)

            synth.close()
            # Idempotent second close and post-close play_notes should be safe no-ops.
            synth.close()
            synth.play_notes([long_note], bpm=120)

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)
        self.assertEqual(len(tracker.instances[0].streams), 1)
        for sz in tracker.instances[0].streams[0].write_sizes:
            self.assertLessEqual(sz, 1024)

    def test_multithreaded_play_and_stop_stress_strict_single_thread(self) -> None:
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(tracker, write_delay_sec=0.002)

        errors: list[BaseException] = []
        notes_c = [_make_note(60, duration_beats=1.0)]
        notes_g = [_make_note(55, duration_beats=1.0)]

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=22050)

            def player_worker(idx: int) -> None:
                try:
                    for i in range(60):
                        synth.play_notes(
                            notes_c if (i + idx) % 2 == 0 else notes_g,
                            bpm=120,
                        )
                        time.sleep(0.001)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            def stopper_worker(idx: int) -> None:
                try:
                    for i in range(60):
                        if i % 15 == 0 and idx == 0:
                            synth.set_enabled(False)
                            synth.set_enabled(True)
                        else:
                            synth.stop_all()
                        time.sleep(0.0015)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [
                threading.Thread(target=player_worker, args=(0,)),
                threading.Thread(target=player_worker, args=(1,)),
                threading.Thread(target=player_worker, args=(2,)),
                threading.Thread(target=stopper_worker, args=(0,)),
                threading.Thread(target=stopper_worker, args=(1,)),
                threading.Thread(target=stopper_worker, args=(2,)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
                self.assertFalse(t.is_alive(), "Stress thread hung")

            # Trigger one clean final playback so at least one stream is guaranteed exercised.
            synth.set_enabled(True)
            tracker.first_write_event.clear()
            synth.play_notes(notes_c, bpm=180)
            self.assertTrue(tracker.first_write_event.wait(timeout=2.0))

            synth.close()
            synth.close()

        self.assertEqual(errors, [])
        tracker.assert_single_worker_thread(self)
        all_streams = [s for inst in tracker.instances for s in inst.streams]
        self.assertGreaterEqual(len(all_streams), 1)
        all_write_sizes = [sz for s in all_streams for sz in s.write_sizes]
        self.assertGreater(len(all_write_sizes), 0)
        self.assertTrue(all(0 < sz <= 1024 for sz in all_write_sizes))

    def test_pyaudio_open_failure_terminates_on_worker_thread_only(self) -> None:
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(tracker, fail_open=True)

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            with mock.patch("piano_demo.audio.shutil.which", return_value=None):
                synth = PianoAudioSynth(enabled=True, sample_rate=22050)
                synth.play_notes([_make_note(60)], bpm=120)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not tracker.instances:
                    time.sleep(0.01)
                time.sleep(0.03)
                synth.close()

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)

    def test_monophonic_mixer_cuts_off_prior_note_cleanly_on_new_note(self) -> None:
        sr = 22050
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(
            tracker,
            write_delay_sec=0.008,
            capture_pcm=True,
        )

        # Use non-harmonic pitches (F2=41 ~87.31 Hz and E5=76 ~659.25 Hz) so harmonics don't collide.
        f2 = _make_note(41, duration_beats=2.0)   # 1.0s at 120 BPM
        e5 = _make_note(76, duration_beats=1.0)   # 0.5s at 120 BPM

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=sr, instrument="euphonium")
            synth.play_notes([f2], bpm=120)

            self.assertTrue(
                tracker.first_write_event.wait(timeout=2.0),
                "Audio worker never reached stream.write()",
            )
            time.sleep(0.04)

            stream = tracker.instances[0].streams[0]
            strike_frame_idx = len(stream.written_frames)
            self.assertGreaterEqual(strike_frame_idx, 2)

            synth.play_notes([e5], bpm=120)

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not stream._closed:
                time.sleep(0.01)
            self.assertTrue(stream._closed, "Stream did not finish and close naturally")

            synth.close()

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)
        self.assertEqual(len(tracker.instances[0].streams), 1)

        freq_f2 = midi_to_freq(41)
        freq_e5 = midi_to_freq(76)

        # Pre-transition frames: only F2 should be sounding.
        pre_pcm = b"".join(stream.written_frames[:strike_frame_idx])
        pre_samples = struct.unpack(f"<{len(pre_pcm) // 2}h", pre_pcm)
        p_pre_f2 = _goertzel_power(pre_samples, freq_f2, sr)
        p_pre_e5 = _goertzel_power(pre_samples, freq_e5, sr)
        self.assertGreater(p_pre_f2, 1e5)
        self.assertGreater(p_pre_f2, p_pre_e5 * 20.0)

        # Steady frames after the ~18ms transition fade-out: E5 dominates and F2 is silenced!
        post_frames = stream.written_frames[strike_frame_idx + 3 : strike_frame_idx + 12]
        self.assertGreaterEqual(len(post_frames), 5)
        post_pcm = b"".join(post_frames)
        post_samples = struct.unpack(f"<{len(post_pcm) // 2}h", post_pcm)
        p_post_f2 = _goertzel_power(post_samples, freq_f2, sr)
        p_post_e5 = _goertzel_power(post_samples, freq_e5, sr)
        self.assertGreater(p_post_e5, 1e5)
        self.assertGreater(p_post_e5, p_post_f2 * 25.0)

    def test_legato_slur_continuous_air_and_rapid_retrigger_no_click(self) -> None:
        sr = 22050
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(
            tracker,
            write_delay_sec=0.004,
            capture_pcm=True,
        )
        self.assertLessEqual(_TRANSITION_FADE_SEC, 0.005)
        self.assertGreaterEqual(_MAX_NOTE_DURATION_SEC, 8.0)

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=sr, instrument="euphonium")
            synth.play_notes([_make_note(48, duration_beats=2.0, articulation="legato")], bpm=120)
            self.assertTrue(tracker.first_write_event.wait(timeout=2.0))
            time.sleep(0.03)

            stream = tracker.instances[0].streams[0]
            pre_slur_idx = len(stream.written_frames)

            # Legato slur should reuse the active voice without creating fading voices.
            synth.play_notes([_make_note(55, duration_beats=1.0, articulation="legato")], bpm=120)
            time.sleep(0.03)

            # Rapid retrigger with non-legato articulations within 2ms should not drop fading voices.
            for midi in (57, 59, 60):
                synth.play_notes([_make_note(midi, duration_beats=0.5, articulation="non_legato")], bpm=120)
                time.sleep(0.001)

            # Empty play_notes([]) on rest/end should stop playback cleanly.
            synth.play_notes([], bpm=120)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not stream._closed:
                time.sleep(0.01)
            self.assertTrue(stream._closed, "Stream did not stop cleanly on rest/empty play_notes")
            synth.close()

        tracker.assert_single_worker_thread(self)
        # Verify slur transition frames have no abrupt full-scale click.
        slur_pcm = b"".join(stream.written_frames[max(0, pre_slur_idx - 1) : pre_slur_idx + 3])
        slur_samples = struct.unpack(f"<{len(slur_pcm) // 2}h", slur_pcm)
        max_step = max(abs(slur_samples[i] - slur_samples[i - 1]) for i in range(1, len(slur_samples)))
        self.assertLess(max_step, 6000)

    def test_cli_fallback_enforces_single_proc_and_terminates_prior(self) -> None:
        self.assertEqual(_MAX_CLI_PROCS, 1)
        spawned: list[mock.MagicMock] = []
        events: list[tuple[str, int]] = []

        def fake_popen(cmd: list[str], **_kwargs: object) -> mock.MagicMock:
            idx = len(spawned)
            proc = mock.MagicMock()
            proc.returncode = None
            proc.poll.return_value = None

            def _wait(timeout: float | None = None) -> int:
                raise subprocess.TimeoutExpired(cmd, timeout or 0.04)

            def _terminate() -> None:
                events.append(("terminate", idx))
                proc.returncode = 0
                proc.poll.return_value = 0

            proc.wait.side_effect = _wait
            proc.terminate.side_effect = _terminate
            events.append(("spawn", idx))
            spawned.append(proc)
            return proc

        import subprocess

        with mock.patch.dict(sys.modules, {"pyaudio": None}):
            with mock.patch("piano_demo.audio.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c == "aplay" else None):
                with mock.patch("piano_demo.audio.subprocess.Popen", side_effect=fake_popen):
                    synth = PianoAudioSynth(enabled=True, sample_rate=22050, instrument="tuba")
                    synth.play_notes([_make_note(40, duration_beats=2.0)], bpm=120)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and len(spawned) < 1:
                        time.sleep(0.01)
                    self.assertEqual(len(spawned), 1)

                    synth.play_notes([_make_note(45, duration_beats=1.0)], bpm=120)
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and len(spawned) < 2:
                        time.sleep(0.01)
                    self.assertEqual(len(spawned), 2)
                    synth.close()

        # Prior CLI proc 0 must be terminated before proc 1 is spawned.
        term0_idx = events.index(("terminate", 0))
        spawn1_idx = events.index(("spawn", 1))
        self.assertLess(term0_idx, spawn1_idx)


class TestMonophonicBrassSynthesis(unittest.TestCase):
    def test_synthesize_enforces_strict_monophony_and_clean_taper(self) -> None:
        sr = 22050
        dur = 0.25
        # Use non-harmonic pitches (C3=48 ~130.81Hz, F#4=66 ~369.99Hz)
        n1 = _make_note(48)
        n2 = _make_note(66)

        pcm_single = synthesize_brass_pcm([n1], dur, sample_rate=sr, instrument="euphonium")
        pcm_multi = synthesize_chord_pcm([n1, n2], dur, sample_rate=sr, instrument="euphonium")

        expected_bytes = int(round(dur * sr)) * 2
        self.assertEqual(len(pcm_single), expected_bytes)
        self.assertEqual(pcm_single, pcm_multi)

        samples = struct.unpack(f"<{len(pcm_single) // 2}h", pcm_single)
        p_c3 = _goertzel_power(samples, midi_to_freq(48), sr)
        p_fs4 = _goertzel_power(samples, midi_to_freq(66), sr)
        self.assertGreater(p_c3, 1e5)
        self.assertGreater(p_c3, p_fs4 * 25.0)

        # Clean attack from 0 and clean release taper to near-zero at the end.
        self.assertLess(abs(samples[0]), 50)
        self.assertLess(max(abs(s) for s in samples[-16:]), 350)


if __name__ == "__main__":
    unittest.main()
