"""Pure-Python additive piano PCM synthesis and non-blocking audio playback."""

from __future__ import annotations

from array import array
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave

from piano_demo.models import ActiveNote, PedalState, midi_to_freq

# Relative amplitudes for piano-like partial series (fundamental + harmonics).
_HARMONIC_WEIGHTS = (1.0, 0.50, 0.26, 0.14, 0.07, 0.03)


def synthesize_chord_pcm(
    notes: list[ActiveNote],
    duration_sec: float,
    sample_rate: int = 22050,
    soft: bool = False,
) -> bytes:
    """Synthesize 16-bit signed mono PCM audio for a list of active notes."""
    if sample_rate <= 0 or duration_sec <= 0.0:
        return b""

    num_samples = max(1, int(round(duration_sec * sample_rate)))
    if not notes:
        return b"\x00\x00" * num_samples

    nyquist = sample_rate * 0.48
    attack_sec = 0.014 if soft else 0.006
    attack_samples = max(1, int(attack_sec * sample_rate))
    release_samples = max(1, min(num_samples // 4, int(0.03 * sample_rate)))
    soft_scale = 0.60 if soft else 1.0
    poly_norm = 1.0 / (max(1.0, len(notes) ** 0.55) * 1.55)

    # Precompute per-note harmonic oscillators and exponential decay rates.
    mix = [0.0] * num_samples
    for note in notes:
        freq = midi_to_freq(note.midi)
        vel = max(1, min(127, int(note.velocity)))
        vel_gain = ((vel / 127.0) ** 1.35) * soft_scale * poly_norm

        # Higher piano strings decay faster than bass strings; staccato decays faster.
        pitch_factor = max(0.35, min(2.2, (note.midi / 60.0) ** 1.15))
        artic_lower = (note.articulation or "").lower()
        if "stacc" in artic_lower:
            decay_rate = 5.5 * pitch_factor
        elif "tenuto" in artic_lower or "legato" in artic_lower:
            decay_rate = 1.8 * pitch_factor
        else:
            decay_rate = 2.6 * pitch_factor
        decay_step = math.exp(-decay_rate / sample_rate)

        # Build active harmonic oscillators below Nyquist.
        harmonics: list[list[float]] = []
        for h_idx, base_w in enumerate(_HARMONIC_WEIGHTS, start=1):
            h_freq = freq * h_idx
            if h_freq >= nyquist:
                break
            # Soft pedal and higher MIDI notes roll off upper harmonics naturally.
            bright_damp = (0.72 if soft else 0.92) ** (h_idx - 1)
            high_pitch_damp = 1.0 / (1.0 + max(0.0, (note.midi - 72) * 0.04 * (h_idx - 1)))
            amp = base_w * bright_damp * high_pitch_damp
            omega = 2.0 * math.pi * h_freq / sample_rate
            harmonics.append([amp, 2.0 * math.cos(omega), 0.0, math.sin(omega)])

        if not harmonics:
            continue

        env = vel_gain
        for i in range(num_samples):
            val = 0.0
            for osc in harmonics:
                amp, k, y0, y1 = osc
                val += amp * y0
                y2 = k * y1 - y0
                osc[2] = y1
                osc[3] = y2

            # Fast attack ramp, exponential hammer decay, and click-free tail fade.
            att = (i + 1) / attack_samples if i < attack_samples else 1.0
            rel = (
                (num_samples - i) / release_samples
                if i >= num_samples - release_samples
                else 1.0
            )
            mix[i] += val * env * att * rel
            env *= decay_step

    pcm = array("h")
    pcm.extend(
        max(-32767, min(32767, int(round(math.tanh(s) * 32767.0))))
        for s in mix
    )
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


class PianoAudioSynth:
    """Non-blocking background audio synthesizer with safe headless degradation."""

    def __init__(self, enabled: bool = True, sample_rate: int = 22050) -> None:
        self._enabled = bool(enabled)
        self.sample_rate = int(sample_rate)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._play_gen = 0
        self._pending_job: tuple[int, list[ActiveNote], int, PedalState] | None = None
        self._worker: threading.Thread | None = None
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_stream: object | None = None
        self._pa_instance: object | None = None
        self._backend: str | None = None
        self._unavailable_backends: set[str] = set()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        if not enabled:
            self.stop_all()

    def play_notes(self, notes: list[ActiveNote], bpm: int, pedals: PedalState) -> None:
        """Queue non-blocking synthesis & playback of newly struck notes."""
        if not notes:
            return
        with self._lock:
            if not self._enabled:
                return
            self._play_gen += 1
            gen = self._play_gen
            self._pending_job = (
                gen,
                list(notes),
                max(20, int(bpm)),
                PedalState(sustain=bool(pedals.sustain), soft=bool(pedals.soft)),
            )
            self._ensure_worker_locked()
            self._cond.notify_all()

    def stop_all(self) -> None:
        """Immediately halt any active or queued playback."""
        proc: subprocess.Popen[bytes] | None = None
        stream = None
        with self._lock:
            self._play_gen += 1
            self._pending_job = None
            proc = self._active_proc
            self._active_proc = None
            stream = self._active_stream
            self._active_stream = None
            self._cond.notify_all()

        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass

    def close(self) -> None:
        """Stop playback and terminate background audio resources."""
        self.stop_all()
        with self._lock:
            pa = self._pa_instance
            self._pa_instance = None
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="piano-audio-worker",
            daemon=True,
        )
        self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while self._pending_job is None:
                    self._cond.wait(timeout=1.0)
                    if self._pending_job is None:
                        continue
                job = self._pending_job
                self._pending_job = None

            gen, notes, bpm, pedals = job
            if not self.enabled or gen != self._get_gen():
                continue

            max_beats = max((max(0.25, n.duration_beats) for n in notes), default=1.0)
            beat_sec = 60.0 / max(20, bpm)
            duration_sec = max_beats * beat_sec * (1.35 if pedals.sustain else 1.0)
            duration_sec = max(0.15, min(2.5, duration_sec))

            pcm = synthesize_chord_pcm(
                notes,
                duration_sec=duration_sec,
                sample_rate=self.sample_rate,
                soft=pedals.soft,
            )
            if not pcm or gen != self._get_gen():
                continue

            self._output_pcm(pcm, gen)

    def _get_gen(self) -> int:
        with self._lock:
            return self._play_gen

    def _output_pcm(self, pcm: bytes, gen: int) -> None:
        if "pyaudio" not in self._unavailable_backends:
            if self._try_pyaudio(pcm, gen):
                return
            self._unavailable_backends.add("pyaudio")

        for cmd in ("pw-play", "paplay", "aplay"):
            if cmd in self._unavailable_backends:
                continue
            if shutil.which(cmd) is None:
                self._unavailable_backends.add(cmd)
                continue
            if self._try_cli_player(cmd, pcm, gen):
                return
            self._unavailable_backends.add(cmd)

    def _try_pyaudio(self, pcm: bytes, gen: int) -> bool:
        try:
            import pyaudio  # type: ignore[import-not-found]
        except Exception:
            return False

        stream = None
        try:
            with self._lock:
                if self._pa_instance is None:
                    self._pa_instance = pyaudio.PyAudio()
                pa = self._pa_instance
            stream = pa.open(  # type: ignore[attr-defined]
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                output=True,
            )
            with self._lock:
                if gen != self._play_gen or not self._enabled:
                    stream.close()
                    return True
                self._active_stream = stream

            chunk_bytes = 4096
            for offset in range(0, len(pcm), chunk_bytes):
                if gen != self._get_gen() or not self.enabled:
                    break
                stream.write(pcm[offset : offset + chunk_bytes])
            return True
        except Exception:
            return False
        finally:
            with self._lock:
                if self._active_stream is stream:
                    self._active_stream = None
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass

    def _try_cli_player(self, cmd: str, pcm: bytes, gen: int) -> bool:
        tmp_path: str | None = None
        proc: subprocess.Popen[bytes] | None = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="piano_demo_", suffix=".wav")
            os.close(fd)
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(pcm)

            if gen != self._get_gen() or not self.enabled:
                return True

            proc = subprocess.Popen(
                [cmd, tmp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._lock:
                self._active_proc = proc

            while proc.poll() is None:
                if gen != self._get_gen() or not self.enabled:
                    proc.terminate()
                    break
                threading.Event().wait(0.02)

            rc = proc.returncode
            # Non-zero exit when not interrupted indicates unusable audio daemon.
            if gen == self._get_gen() and self.enabled and rc not in (0, None):
                return False
            return True
        except Exception:
            return False
        finally:
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
