"""Pure-Python additive brass PCM synthesis and non-blocking polyphonic audio playback."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave

from piano_demo.models import (
    DEFAULT_INSTRUMENT_ID,
    ActiveNote,
    BrassInstrumentId,
    PedalState,
    midi_to_freq,
    normalize_instrument_id,
)


@dataclass(frozen=True)
class _BrassSynthProfile:
    harmonics: tuple[float, ...]
    attack_sec: float
    soft_attack_sec: float
    decay_base: float
    bright_damp: float
    soft_bright_damp: float


_BRASS_PROFILES: dict[str, _BrassSynthProfile] = {
    BrassInstrumentId.TUBA.value: _BrassSynthProfile(
        harmonics=(1.0, 0.65, 0.40, 0.22, 0.10, 0.04),
        attack_sec=0.032,
        soft_attack_sec=0.045,
        decay_base=0.45,
        bright_damp=0.86,
        soft_bright_damp=0.68,
    ),
    BrassInstrumentId.BARITONE_EUPHONIUM.value: _BrassSynthProfile(
        harmonics=(1.0, 0.72, 0.48, 0.28, 0.14, 0.06),
        attack_sec=0.024,
        soft_attack_sec=0.036,
        decay_base=0.55,
        bright_damp=0.90,
        soft_bright_damp=0.70,
    ),
    BrassInstrumentId.TRUMPET.value: _BrassSynthProfile(
        harmonics=(0.90, 1.0, 0.78, 0.52, 0.32, 0.18, 0.09),
        attack_sec=0.014,
        soft_attack_sec=0.024,
        decay_base=0.65,
        bright_damp=0.95,
        soft_bright_damp=0.74,
    ),
}

_FRAME_SAMPLES = 512
_MAX_VOICES = 48
_MAX_CLI_PROCS = 8
_MAX_NOTE_DURATION_SEC = 3.5


def _build_brass_voice_params(
    note: ActiveNote,
    sample_rate: int,
    soft: bool,
    poly_norm: float,
    instrument: str,
) -> tuple[int, float, float, list[list[float]]]:
    """Compute attack samples, initial envelope, decay step, and harmonic oscillators."""
    profile = _BRASS_PROFILES[normalize_instrument_id(instrument)]
    attack_sec = profile.soft_attack_sec if soft else profile.attack_sec
    attack_samples = max(1, int(attack_sec * sample_rate))

    vel = max(1, min(127, int(note.velocity)))
    soft_scale = 0.60 if soft else 1.0
    env = ((vel / 127.0) ** 1.35) * soft_scale * poly_norm

    # Brass sustains breath with gentle rolloff; staccato decays noticeably faster.
    pitch_factor = max(0.5, min(1.8, (int(note.midi) / 60.0) ** 0.75))
    artic_lower = (note.articulation or "").lower()
    if "stacc" in artic_lower:
        decay_rate = 5.2 * pitch_factor
    elif "tenuto" in artic_lower or "legato" in artic_lower:
        decay_rate = profile.decay_base * 0.75 * pitch_factor
    else:
        decay_rate = profile.decay_base * pitch_factor
    decay_step = math.exp(-decay_rate / sample_rate)

    nyquist = sample_rate * 0.48
    freq = midi_to_freq(int(note.midi))
    bright_base = profile.soft_bright_damp if soft else profile.bright_damp
    harmonics: list[list[float]] = []
    for h_idx, base_w in enumerate(profile.harmonics, start=1):
        h_freq = freq * h_idx
        if h_freq >= nyquist:
            break
        bright_damp = bright_base ** (h_idx - 1)
        high_pitch_damp = 1.0 / (1.0 + max(0.0, (int(note.midi) - 72) * 0.03 * (h_idx - 1)))
        amp = base_w * bright_damp * high_pitch_damp
        omega = 2.0 * math.pi * h_freq / sample_rate
        harmonics.append([amp, 2.0 * math.cos(omega), 0.0, math.sin(omega)])

    return attack_samples, env, decay_step, harmonics


def _float_mix_to_pcm16(mix: list[float]) -> tuple[bytes, int]:
    """Soft-limit float samples via tanh and encode little-endian 16-bit mono PCM."""
    pcm = array("h")
    pcm.extend(
        max(-32767, min(32767, int(round(math.tanh(s) * 32767.0))))
        for s in mix
    )
    last_sample = pcm[-1] if pcm else 0
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes(), last_sample


def _fade_out_pcm16(last_sample: int, fade_samples: int = 64) -> bytes:
    """Build a short click-free ramp from last_sample to zero."""
    pcm = array("h")
    if last_sample != 0:
        for idx in range(fade_samples):
            pcm.append(int(round(last_sample * (fade_samples - 1 - idx) / fade_samples)))
    else:
        pcm.extend(0 for _ in range(fade_samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


class _ActiveVoice:
    """Single ringing piano partial bank rendered incrementally frame-by-frame."""

    __slots__ = (
        "midi",
        "delay_samples",
        "total_samples",
        "sample_idx",
        "attack_samples",
        "release_samples",
        "env",
        "decay_step",
        "harmonics",
        "finished",
    )

    def __init__(
        self,
        note: ActiveNote,
        duration_sec: float,
        sample_rate: int,
        soft: bool,
        poly_norm: float,
        instrument: str = DEFAULT_INSTRUMENT_ID,
    ) -> None:
        self.midi = int(note.midi)
        onset_offset_sec = max(0.0, float(getattr(note, "onset_offset_sec", 0.0)))
        self.delay_samples = int(round(onset_offset_sec * sample_rate))
        self.total_samples = max(1, int(round(duration_sec * sample_rate)))
        self.sample_idx = 0
        self.release_samples = max(1, min(self.total_samples // 4, int(0.03 * sample_rate)))

        self.attack_samples, self.env, self.decay_step, self.harmonics = _build_brass_voice_params(
            note,
            sample_rate=sample_rate,
            soft=soft,
            poly_norm=poly_norm,
            instrument=instrument,
        )
        self.finished = not self.harmonics

    def render_into(self, mix: list[float], num_frames: int) -> bool:
        """Accumulate up to num_frames samples into mix; return True while still active."""
        if self.finished:
            return False
        if self.delay_samples >= num_frames:
            self.delay_samples -= num_frames
            return True

        start_pos = self.delay_samples
        self.delay_samples = 0
        remaining = self.total_samples - self.sample_idx
        frames_to_render = min(num_frames - start_pos, remaining)
        if frames_to_render <= 0:
            self.finished = True
            return False

        harmonics = self.harmonics
        attack_samples = self.attack_samples
        release_samples = self.release_samples
        total_samples = self.total_samples
        decay_step = self.decay_step
        env = self.env
        sample_idx = self.sample_idx

        for offset in range(frames_to_render):
            val = 0.0
            for osc in harmonics:
                amp, k, y0, y1 = osc
                val += amp * y0
                osc[2] = y1
                osc[3] = k * y1 - y0

            att = (sample_idx + 1) / attack_samples if sample_idx < attack_samples else 1.0
            rel_rem = total_samples - sample_idx
            rel = rel_rem / release_samples if rel_rem <= release_samples else 1.0
            mix[start_pos + offset] += val * env * att * rel
            env *= decay_step
            sample_idx += 1

        self.env = env
        self.sample_idx = sample_idx
        if sample_idx >= total_samples or (sample_idx >= attack_samples and env < 1e-6):
            self.finished = True
            return False
        return True


def synthesize_chord_pcm(
    notes: list[ActiveNote],
    duration_sec: float,
    sample_rate: int = 22050,
    soft: bool = False,
    instrument: str = DEFAULT_INSTRUMENT_ID,
) -> bytes:
    """Synthesize 16-bit signed mono PCM audio for a list of active notes."""
    if sample_rate <= 0 or duration_sec <= 0.0:
        return b""

    base_samples = max(1, int(round(duration_sec * sample_rate)))
    if not notes:
        return b"\x00\x00" * base_samples

    start_indices = [
        int(round(max(0.0, float(getattr(note, "onset_offset_sec", 0.0))) * sample_rate))
        for note in notes
    ]
    max_start_idx = max(start_indices, default=0)
    total_samples = base_samples + max_start_idx

    poly_norm = 1.0 / (max(1.0, len(notes) ** 0.55) * 1.55)
    norm_instrument = normalize_instrument_id(instrument)

    # Precompute per-note harmonic oscillators and brass breath envelopes.
    mix = [0.0] * total_samples
    for note, start_idx in zip(notes, start_indices):
        note_samples = total_samples - start_idx
        if note_samples <= 0:
            continue
        release_samples = max(1, min(note_samples // 4, int(0.03 * sample_rate)))
        attack_samples, env, decay_step, harmonics = _build_brass_voice_params(
            note,
            sample_rate=sample_rate,
            soft=soft,
            poly_norm=poly_norm,
            instrument=norm_instrument,
        )
        if not harmonics:
            continue

        for i in range(note_samples):
            val = 0.0
            for osc in harmonics:
                amp, k, y0, y1 = osc
                val += amp * y0
                y2 = k * y1 - y0
                osc[2] = y1
                osc[3] = y2

            att = (i + 1) / attack_samples if i < attack_samples else 1.0
            rel = (
                (note_samples - i) / release_samples
                if i >= note_samples - release_samples
                else 1.0
            )
            mix[start_idx + i] += val * env * att * rel
            env *= decay_step

    pcm_bytes, _ = _float_mix_to_pcm16(mix)
    return pcm_bytes


class PianoAudioSynth:
    """Non-blocking polyphonic background audio mixer with single-thread PortAudio ownership."""

    def __init__(
        self,
        enabled: bool = True,
        sample_rate: int = 22050,
        instrument: str = DEFAULT_INSTRUMENT_ID,
    ) -> None:
        self._enabled = bool(enabled)
        self.sample_rate = int(sample_rate)
        self._instrument = normalize_instrument_id(instrument)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._play_gen = 0
        self._shutdown = False
        self._voices: list[_ActiveVoice] = []
        self._worker: threading.Thread | None = None
        # Each entry: (proc, cmd, tmp_path, gen)
        self._active_procs: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
        # PortAudio instances and streams belong exclusively to piano-audio-worker.
        self._pa_instance: object | None = None
        self._backend: str | None = None
        self._unavailable_backends: set[str] = set()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def instrument(self) -> str:
        with self._lock:
            return self._instrument

    def set_instrument(self, instrument: str) -> None:
        normalized = normalize_instrument_id(instrument)
        with self._lock:
            self._instrument = normalized

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        if not enabled:
            self.stop_all()

    def play_notes(self, notes: list[ActiveNote], bpm: int, pedals: PedalState) -> None:
        """Append newly struck polyphonic voices without cutting off held ringing notes."""
        if not notes:
            return
        safe_bpm = max(20, int(bpm))
        beat_sec = 60.0 / safe_bpm
        sustain = bool(pedals.sustain)
        soft = bool(pedals.soft)
        poly_norm = 1.0 / (max(1.0, len(notes) ** 0.55) * 1.55)

        with self._lock:
            instrument = self._instrument
        new_voices: list[_ActiveVoice] = []
        for note in notes:
            note_beats = max(0.0625, float(note.duration_beats))
            duration_sec = note_beats * beat_sec * (1.35 if sustain else 1.0)
            duration_sec = max(0.06, min(_MAX_NOTE_DURATION_SEC, duration_sec))
            voice = _ActiveVoice(
                note,
                duration_sec=duration_sec,
                sample_rate=self.sample_rate,
                soft=soft,
                poly_norm=poly_norm,
                instrument=instrument,
            )
            if not voice.finished:
                new_voices.append(voice)

        if not new_voices:
            return

        with self._lock:
            if self._shutdown or not self._enabled:
                return
            self._voices.extend(new_voices)
            while len(self._voices) > _MAX_VOICES:
                # Drop the quietest voice so newly struck or loud held notes keep ringing.
                drop_idx = min(
                    range(len(self._voices)),
                    key=lambda idx: self._voices[idx].env,
                )
                self._voices.pop(drop_idx)
            self._ensure_worker_locked()
            self._cond.notify_all()

    def stop_all(self) -> None:
        """Immediately halt all active voices and CLI players without touching PortAudio."""
        procs: list[tuple[subprocess.Popen[bytes], str, str, int]]
        with self._lock:
            self._play_gen += 1
            self._voices.clear()
            procs = list(self._active_procs)
            self._active_procs.clear()
            self._cond.notify_all()

        self._terminate_cli_procs(procs)

    def close(self) -> None:
        """Stop playback and cleanly shut down the background audio worker."""
        procs: list[tuple[subprocess.Popen[bytes], str, str, int]]
        worker: threading.Thread | None = None
        with self._lock:
            self._shutdown = True
            self._play_gen += 1
            self._voices.clear()
            procs = list(self._active_procs)
            self._active_procs.clear()
            worker = self._worker
            self._cond.notify_all()

        self._terminate_cli_procs(procs)

        if (
            worker is not None
            and worker.is_alive()
            and worker is not threading.current_thread()
        ):
            worker.join(timeout=2.0)

        with self._lock:
            if self._worker is worker and (worker is None or not worker.is_alive()):
                self._worker = None

    def _ensure_worker_locked(self) -> None:
        if self._shutdown:
            return
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="piano-audio-worker",
            daemon=True,
        )
        self._worker.start()

    def _is_cancelled(self, gen: int) -> bool:
        with self._lock:
            return self._shutdown or not self._enabled or gen != self._play_gen

    def _terminate_pyaudio(self) -> None:
        """Terminate PortAudio exclusively on piano-audio-worker."""
        pa = self._pa_instance
        self._pa_instance = None
        if pa is not None:
            try:
                pa.terminate()  # type: ignore[attr-defined]
            except Exception:
                pass

    @staticmethod
    def _terminate_cli_procs(
        procs: list[tuple[subprocess.Popen[bytes], str, str, int]],
    ) -> None:
        for proc, _cmd, tmp_path, _gen in procs:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.1)
            except Exception:
                pass
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _reap_cli_procs(self) -> None:
        finished: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
        with self._lock:
            still_running: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
            for entry in self._active_procs:
                if entry[0].poll() is None:
                    still_running.append(entry)
                else:
                    finished.append(entry)
            self._active_procs = still_running

        for proc, cmd, tmp_path, gen in finished:
            rc = proc.returncode
            if not self._is_cancelled(gen) and rc not in (0, None):
                with self._lock:
                    self._unavailable_backends.add(cmd)
                    if self._backend == cmd:
                        self._backend = None
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _worker_loop(self) -> None:
        try:
            while True:
                self._reap_cli_procs()
                with self._lock:
                    while (not self._voices or not self._enabled) and not self._shutdown:
                        wait_timeout = 0.1 if self._active_procs else 0.5
                        self._cond.wait(timeout=wait_timeout)
                        if self._active_procs:
                            break
                    if self._shutdown:
                        break
                    if not self._voices or not self._enabled:
                        continue
                    gen = self._play_gen

                if "pyaudio" not in self._unavailable_backends:
                    if self._run_pyaudio_mixer(gen):
                        continue
                    with self._lock:
                        self._unavailable_backends.add("pyaudio")

                self._run_cli_fallback(gen)
        finally:
            self._terminate_pyaudio()
            self._reap_cli_procs()

    def _run_pyaudio_mixer(self, start_gen: int) -> bool:
        """Keep one PortAudio output stream open while active voices remain."""
        try:
            import pyaudio  # type: ignore[import-not-found]
        except Exception:
            return False

        if self._is_cancelled(start_gen):
            return True

        stream = None
        failed = False
        wrote_any_frame = False
        last_sample = 0
        try:
            if self._pa_instance is None:
                self._pa_instance = pyaudio.PyAudio()
            pa = self._pa_instance
            stream = pa.open(  # type: ignore[attr-defined]
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                output=True,
                frames_per_buffer=_FRAME_SAMPLES,
            )

            while True:
                with self._lock:
                    if (
                        self._shutdown
                        or not self._enabled
                        or self._play_gen != start_gen
                        or not self._voices
                    ):
                        break
                    active_voices = list(self._voices)

                mix = [0.0] * _FRAME_SAMPLES
                for voice in active_voices:
                    voice.render_into(mix, _FRAME_SAMPLES)

                frame_bytes, last_sample = _float_mix_to_pcm16(mix)
                stream.write(frame_bytes)
                wrote_any_frame = True

                with self._lock:
                    # Prune only finished voices; newly struck voices stay queued for next frame.
                    if self._voices:
                        self._voices = [v for v in self._voices if not v.finished]
                    if (
                        self._shutdown
                        or not self._enabled
                        or self._play_gen != start_gen
                        or not self._voices
                    ):
                        break

            return True
        except Exception:
            failed = True
            return False
        finally:
            if stream is not None:
                if not failed and wrote_any_frame:
                    try:
                        stream.write(_fade_out_pcm16(last_sample))
                    except Exception:
                        pass
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
            if failed:
                self._terminate_pyaudio()

    def _run_cli_fallback(self, gen: int) -> None:
        """Render pending voices once and launch a non-blocking overlapping CLI player."""
        with self._lock:
            if self._shutdown or not self._enabled or self._play_gen != gen or not self._voices:
                return
            voices = list(self._voices)
            self._voices.clear()

        total_samples = max((v.delay_samples + v.total_samples for v in voices), default=0)
        total_samples = min(total_samples, int(_MAX_NOTE_DURATION_SEC * self.sample_rate))
        if total_samples <= 0:
            return

        mix = [0.0] * total_samples
        for voice in voices:
            voice.render_into(mix, total_samples)
        pcm, _ = _float_mix_to_pcm16(mix)

        for cmd in ("pw-play", "paplay", "aplay"):
            if self._is_cancelled(gen):
                return
            with self._lock:
                if cmd in self._unavailable_backends:
                    continue
            if shutil.which(cmd) is None:
                with self._lock:
                    self._unavailable_backends.add(cmd)
                continue
            if self._try_cli_player(cmd, pcm, gen):
                return
            with self._lock:
                self._unavailable_backends.add(cmd)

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

            if self._is_cancelled(gen):
                os.unlink(tmp_path)
                return True

            proc = subprocess.Popen(
                [cmd, tmp_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # On first use of a CLI player, probe briefly so dead headless daemons fail fast.
            if self._backend != cmd:
                try:
                    rc = proc.wait(timeout=0.04)
                except subprocess.TimeoutExpired:
                    rc = None
                if rc is not None and rc != 0 and not self._is_cancelled(gen):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    return False

            evicted: list[tuple[subprocess.Popen[bytes], str, str, int]] = []
            with self._lock:
                if self._is_cancelled(gen):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                    return True
                self._backend = cmd
                self._active_procs.append((proc, cmd, tmp_path, gen))
                while len(self._active_procs) > _MAX_CLI_PROCS:
                    evicted.append(self._active_procs.pop(0))

            if evicted:
                self._terminate_cli_procs(evicted)
            return True
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False
