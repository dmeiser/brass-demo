"""Thread-safety and staggered chord roll tests for piano_demo.audio."""

from __future__ import annotations

import math
import struct
import sys
import threading
import time
import types
import unittest
from unittest import mock

from piano_demo.audio import PianoAudioSynth, synthesize_chord_pcm
from piano_demo.models import ActiveNote, PedalState, midi_to_freq, midi_to_note_name


def _make_note(midi: int, onset_offset_sec: float = 0.0, duration_beats: float = 1.0) -> ActiveNote:
    note = ActiveNote(
        midi=midi,
        note_name=midi_to_note_name(midi),
        hand="RH",
        finger=1,
        duration_beats=duration_beats,
        remaining_beats=duration_beats,
        velocity=100,
        articulation="legato",
    )
    setattr(note, "onset_offset_sec", onset_offset_sec)
    return note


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
            synth.play_notes([long_note], bpm=60, pedals=PedalState(sustain=True))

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
            # 2.5s @ 22050Hz 16-bit mono = 110250 bytes (~108 chunks of 1024); stop should halt very early.
            self.assertLess(writes_after_stop, 15)

            synth.close()
            # Idempotent second close and post-close play_notes should be safe no-ops.
            synth.close()
            synth.play_notes([long_note], bpm=120, pedals=PedalState())

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)
        self.assertEqual(len(tracker.instances[0].streams), 1)
        for sz in tracker.instances[0].streams[0].write_sizes:
            self.assertLessEqual(sz, 1024)

    def test_multithreaded_play_and_stop_stress_strict_single_thread(self) -> None:
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(tracker, write_delay_sec=0.002)

        errors: list[BaseException] = []
        notes_c = [_make_note(60, duration_beats=1.0), _make_note(64, onset_offset_sec=0.04, duration_beats=1.0)]
        notes_g = [_make_note(55, duration_beats=1.0), _make_note(67, duration_beats=1.0)]

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=22050)

            def player_worker(idx: int) -> None:
                try:
                    for i in range(60):
                        synth.play_notes(
                            notes_c if (i + idx) % 2 == 0 else notes_g,
                            bpm=120,
                            pedals=PedalState(sustain=(i % 3 == 0), soft=(i % 5 == 0)),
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
            synth.play_notes(notes_c, bpm=180, pedals=PedalState())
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
                synth.play_notes([_make_note(60)], bpm=120, pedals=PedalState())
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not tracker.instances:
                    time.sleep(0.01)
                time.sleep(0.03)
                synth.close()

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)

    def test_polyphonic_mixer_overlaps_16th_note_strikes_without_cutting_off_held_bass(self) -> None:
        sr = 22050
        tracker = _StrictCallTracker()
        fake_pyaudio = _make_fake_pyaudio_module(
            tracker,
            write_delay_sec=0.008,
            capture_pcm=True,
        )

        c2 = _make_note(36, duration_beats=2.0)   # C2 (~65.41 Hz), 1.0s at 120 BPM
        e5 = _make_note(76, duration_beats=0.25)  # E5 (~659.25 Hz), 16th note (clamped >= 0.15s)

        with mock.patch.dict(sys.modules, {"pyaudio": fake_pyaudio}):
            synth = PianoAudioSynth(enabled=True, sample_rate=sr)
            synth.play_notes([c2], bpm=120, pedals=PedalState(sustain=False, soft=False))

            self.assertTrue(
                tracker.first_write_event.wait(timeout=2.0),
                "Audio worker never reached stream.write()",
            )
            time.sleep(0.04)

            stream = tracker.instances[0].streams[0]
            strike_frame_idx = len(stream.written_frames)
            self.assertGreaterEqual(strike_frame_idx, 2)

            synth.play_notes([e5], bpm=120, pedals=PedalState(sustain=False, soft=False))

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not stream._closed:
                time.sleep(0.01)
            self.assertTrue(stream._closed, "Stream did not finish and close naturally")

            synth.close()

        tracker.assert_single_worker_thread(self)
        self.assertEqual(len(tracker.instances), 1)
        self.assertEqual(len(tracker.instances[0].streams), 1)

        f_c2 = midi_to_freq(36)
        f_e5 = midi_to_freq(76)

        # Pre-strike frames: only C2 should be sounding.
        pre_pcm = b"".join(stream.written_frames[:strike_frame_idx])
        pre_samples = struct.unpack(f"<{len(pre_pcm) // 2}h", pre_pcm)
        p_pre_c2 = _goertzel_power(pre_samples, f_c2, sr)
        p_pre_e5 = _goertzel_power(pre_samples, f_e5, sr)
        self.assertGreater(p_pre_c2, 1e5)
        self.assertGreater(p_pre_c2, p_pre_e5 * 20.0)

        # Overlapping frames right after E5 strike: BOTH C2 and E5 must sound simultaneously!
        overlap_frames = stream.written_frames[strike_frame_idx + 1 : strike_frame_idx + 6]
        self.assertEqual(len(overlap_frames), 5)
        ov_pcm = b"".join(overlap_frames)
        ov_samples = struct.unpack(f"<{len(ov_pcm) // 2}h", ov_pcm)
        p_ov_c2 = _goertzel_power(ov_samples, f_c2, sr)
        p_ov_e5 = _goertzel_power(ov_samples, f_e5, sr)
        self.assertGreater(p_ov_c2, 1e4)
        self.assertGreater(p_ov_e5, 1e4)

        # Post-E5 tail frames: C2 must continue ringing after the short 16th-note E5 decays.
        tail_frames = stream.written_frames[strike_frame_idx + 10 : strike_frame_idx + 20]
        self.assertGreaterEqual(len(tail_frames), 5)
        tail_pcm = b"".join(tail_frames)
        tail_samples = struct.unpack(f"<{len(tail_pcm) // 2}h", tail_pcm)
        p_tail_c2 = _goertzel_power(tail_samples, f_c2, sr)
        p_tail_e5 = _goertzel_power(tail_samples, f_e5, sr)
        self.assertGreater(p_tail_c2, 1e4)
        self.assertGreater(p_tail_c2, p_tail_e5 * 20.0)


class TestStaggeredChordRollSynthesis(unittest.TestCase):
    def test_zero_onset_backward_compatible(self) -> None:
        plain = [
            ActiveNote(60, "C4", "RH", 1, 1.0, 1.0, 100, "legato"),
            ActiveNote(64, "E4", "RH", 3, 1.0, 1.0, 100, "legato"),
        ]
        with_zero = [
            _make_note(60, onset_offset_sec=0.0),
            _make_note(64, onset_offset_sec=0.0),
        ]
        with_negative = [
            _make_note(60, onset_offset_sec=-0.05),
            _make_note(64, onset_offset_sec=-0.10),
        ]
        sr = 22050
        dur = 0.25
        pcm_plain = synthesize_chord_pcm(plain, dur, sample_rate=sr)
        pcm_zero = synthesize_chord_pcm(with_zero, dur, sample_rate=sr)
        pcm_neg = synthesize_chord_pcm(with_negative, dur, sample_rate=sr)

        expected_bytes = int(round(dur * sr)) * 2
        self.assertEqual(len(pcm_plain), expected_bytes)
        self.assertEqual(pcm_plain, pcm_zero)
        self.assertEqual(pcm_plain, pcm_neg)

    def test_staggered_chord_roll_timing_and_spectrum(self) -> None:
        sr = 22050
        dur = 0.25
        n1 = _make_note(48, onset_offset_sec=0.00)  # C3 ~130.81 Hz
        n2 = _make_note(64, onset_offset_sec=0.05)  # E4 ~329.63 Hz
        n3 = _make_note(79, onset_offset_sec=0.10)  # G5 ~783.99 Hz

        pcm = synthesize_chord_pcm([n1, n2, n3], dur, sample_rate=sr)
        expected_samples = int(round(dur * sr)) + int(round(0.10 * sr))
        self.assertEqual(len(pcm), expected_samples * 2)

        samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)

        # Window 1: [0.00s .. 0.048s) -> ONLY C3 has struck; E4 & G5 must be absent.
        w1 = samples[0 : int(0.048 * sr)]
        p_w1_c3 = _goertzel_power(w1, midi_to_freq(48), sr)
        p_w1_e4 = _goertzel_power(w1, midi_to_freq(64), sr)
        p_w1_g5 = _goertzel_power(w1, midi_to_freq(79), sr)
        self.assertGreater(p_w1_c3, 1e5)
        self.assertGreater(p_w1_c3, p_w1_e4 * 25.0)
        self.assertGreater(p_w1_c3, p_w1_g5 * 50.0)

        # Window 2: [0.055s .. 0.098s) -> C3 and E4 sounding; G5 still absent.
        w2 = samples[int(0.055 * sr) : int(0.098 * sr)]
        p_w2_c3 = _goertzel_power(w2, midi_to_freq(48), sr)
        p_w2_e4 = _goertzel_power(w2, midi_to_freq(64), sr)
        p_w2_g5 = _goertzel_power(w2, midi_to_freq(79), sr)
        self.assertGreater(p_w2_c3, 1e4)
        self.assertGreater(p_w2_e4, 1e5)
        self.assertGreater(p_w2_e4, p_w2_g5 * 25.0)

        # Window 3: [0.105s .. 0.22s) -> All three notes (C3, E4, G5) sounding!
        w3 = samples[int(0.105 * sr) : int(0.22 * sr)]
        p_w3_c3 = _goertzel_power(w3, midi_to_freq(48), sr)
        p_w3_e4 = _goertzel_power(w3, midi_to_freq(64), sr)
        p_w3_g5 = _goertzel_power(w3, midi_to_freq(79), sr)
        self.assertGreater(p_w3_c3, 1e4)
        self.assertGreater(p_w3_e4, 1e4)
        self.assertGreater(p_w3_g5, 1e5)

        # Last staggered note (G5 at 0.10s) tapers cleanly to near-zero at the end.
        self.assertLess(max(abs(s) for s in samples[-16:]), 350)


if __name__ == "__main__":
    unittest.main()
