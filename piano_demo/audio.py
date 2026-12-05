"""Pure-Python brass PCM synthesis and non-blocking monophonic audio playback."""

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
    midi_to_freq,
    normalize_instrument_id,
)


@dataclass(frozen=True)
class _BrassSynthProfile:
    harmonics: tuple[float, ...]
    attack_sec: float
    settle_sec: float
    settle_level: float
    bright_min: float
    bright_max: float
    vibrato_hz: float
    vibrato_depth: float
    vibrato_delay_sec: float
    breath_attack_level: float
    breath_sustain_level: float
    breath_lp_alpha: float


_BRASS_PROFILES: dict[str, _BrassSynthProfile] = {
    "tuba": _BrassSynthProfile(
        harmonics=(1.0, 0.58, 0.34, 0.18, 0.09, 0.04, 0.015),
        attack_sec=0.042,
        settle_sec=0.055,
        settle_level=0.92,
        bright_min=0.30,
        bright_max=0.68,
        vibrato_hz=4.2,
        vibrato_depth=0.0018,
        vibrato_delay_sec=0.15,
        breath_attack_level=0.022,
        breath_sustain_level=0.005,
        breath_lp_alpha=0.08,
    ),
    "euphonium": _BrassSynthProfile(
        # Smooth, warm, mellow conical-bore richness of a euphonium.
        harmonics=(1.0, 0.72, 0.45, 0.24, 0.11, 0.045, 0.018),
        attack_sec=0.030,
        settle_sec=0.050,
        settle_level=0.93,
        bright_min=0.34,
        bright_max=0.76,
        vibrato_hz=5.0,
        vibrato_depth=0.0032,
        vibrato_delay_sec=0.11,
        breath_attack_level=0.020,
        breath_sustain_level=0.005,
        breath_lp_alpha=0.11,
    ),
    "trumpet": _BrassSynthProfile(
        # Bright, focused cylindrical-bore lead brass with strong upper harmonics.
        harmonics=(0.82, 1.0, 0.84, 0.62, 0.42, 0.26, 0.15, 0.08, 0.04),
        attack_sec=0.016,
        settle_sec=0.040,
        settle_level=0.90,
        bright_min=0.42,
        bright_max=0.90,
        vibrato_hz=5.5,
        vibrato_depth=0.0035,
        vibrato_delay_sec=0.10,
        breath_attack_level=0.030,
        breath_sustain_level=0.006,
        breath_lp_alpha=0.18,
    ),
}

_FRAME_SAMPLES = 512
_MAX_CLI_PROCS = 1
_MAX_NOTE_DURATION_SEC = 10.0
_TRANSITION_FADE_SEC = 0.004


def _parse_articulation(articulation: str) -> str:
    """Normalize brass articulation string, checking non_legato before legato."""
    artic_lower = (articulation or "").strip().lower()
    if "non_legato" in artic_lower or "non-legato" in artic_lower or "nonlegato" in artic_lower:
        return "non_legato"
    if "stacc" in artic_lower:
        return "staccato"
    if "marc" in artic_lower:
        return "marcato"
    if "accent" in artic_lower:
        return "accent"
    if "tenuto" in artic_lower:
        return "tenuto"
    if "legato" in artic_lower or "slur" in artic_lower:
        return "legato"
    return "legato"


def _resolve_brass_profile(instrument: str) -> _BrassSynthProfile:
    key = (instrument or "").strip().lower()
    if key in _BRASS_PROFILES:
        return _BRASS_PROFILES[key]
    norm = normalize_instrument_id(instrument)
    return _BRASS_PROFILES.get(norm, _BRASS_PROFILES["tuba"])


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


class _BrassVoice:
    """Single monophonic brass voice with dynamic brightness, breath envelope, and vibrato."""

    __slots__ = (
        "midi",
        "sample_rate",
        "artic_kind",
        "total_samples",
        "sample_idx",
        "attack_samples",
        "settle_samples",
        "release_samples",
        "base_amp",
        "settle_level",
        "base_omega",
        "glide_start_omega",
        "glide_target_omega",
        "glide_start_amp",
        "glide_target_amp",
        "glide_samples",
        "glide_remaining",
        "bright_min",
        "bright_max",
        "vibrato_omega",
        "vibrato_depth",
        "vibrato_delay_samples",
        "vibrato_ramp_samples",
        "breath_attack_level",
        "breath_sustain_level",
        "breath_lp_alpha",
        "harmonics",
        "c1",
        "s1",
        "vib_c",
        "vib_s",
        "vib_dc",
        "vib_ds",
        "noise_state",
        "noise_lp",
        "accent_boost",
        "fading_out",
        "fade_remaining",
        "fade_total",
        "finished",
    )

    def __init__(
        self,
        note: ActiveNote,
        duration_sec: float,
        sample_rate: int,
        instrument: str = DEFAULT_INSTRUMENT_ID,
    ) -> None:
        self.midi = int(note.midi)
        self.sample_rate = max(1, int(sample_rate))
        self.artic_kind = _parse_articulation(note.articulation)
        profile = _resolve_brass_profile(instrument)

        raw_samples = max(1, int(round(duration_sec * self.sample_rate)))
        self.total_samples = self._compute_gate_samples(raw_samples, self.artic_kind)
        self.sample_idx = 0

        self._configure_note_params(note, profile, raw_samples, is_slur=False)

        # Fundamental unit phasor (cos, sin) and vibrato LFO phasor.
        self.c1 = 1.0
        self.s1 = 0.0
        self.vib_c = 1.0
        self.vib_s = 0.0
        self.vib_dc = math.cos(self.vibrato_omega)
        self.vib_ds = math.sin(self.vibrato_omega)

        self.glide_start_omega = self.base_omega
        self.glide_target_omega = self.base_omega
        self.glide_start_amp = self.base_amp
        self.glide_target_amp = self.base_amp
        self.glide_samples = 1
        self.glide_remaining = 0

        self.noise_state = (self.midi * 747796405 + 2891336453) & 0xFFFFFFFF
        self.noise_lp = 0.0

        self.fading_out = False
        self.fade_remaining = 0
        self.fade_total = 1
        self.finished = not self.harmonics

    def _compute_gate_samples(self, raw_samples: int, artic_kind: str) -> int:
        if artic_kind == "staccato":
            return max(
                int(0.04 * self.sample_rate),
                min(raw_samples, int(round(min(raw_samples * 0.50, 0.20 * self.sample_rate)))),
            )
        if artic_kind == "non_legato":
            return max(int(0.04 * self.sample_rate), int(round(raw_samples * 0.80)))
        if artic_kind == "marcato":
            return max(int(0.05 * self.sample_rate), int(round(raw_samples * 0.90)))
        return raw_samples

    def _configure_note_params(
        self,
        note: ActiveNote,
        profile: _BrassSynthProfile,
        raw_samples: int,
        *,
        is_slur: bool,
    ) -> None:
        artic_kind = _parse_articulation(note.articulation)
        self.artic_kind = artic_kind

        vel = max(1, min(127, int(note.velocity)))
        vel_norm = vel / 127.0

        if artic_kind == "marcato":
            attack_scale = 0.62
            rel_sec = 0.028
            self.settle_level = 0.90
            self.accent_boost = 1.24
            artic_bright = 1.12
            breath_scale = 1.45
        elif artic_kind == "accent":
            attack_scale = 0.75
            rel_sec = 0.036
            self.settle_level = profile.settle_level
            self.accent_boost = 1.14
            artic_bright = 1.06
            breath_scale = 1.25
        elif artic_kind == "staccato":
            attack_scale = 0.72
            rel_sec = 0.018
            self.settle_level = profile.settle_level
            self.accent_boost = 1.0
            artic_bright = 1.0
            breath_scale = 1.0
        elif artic_kind == "tenuto":
            attack_scale = 1.0
            rel_sec = 0.040
            self.settle_level = 0.98
            self.accent_boost = 1.0
            artic_bright = 1.0
            breath_scale = 1.0
        elif artic_kind == "non_legato":
            attack_scale = 1.0
            rel_sec = 0.032
            self.settle_level = profile.settle_level
            self.accent_boost = 1.0
            artic_bright = 1.0
            breath_scale = 1.0
        else:  # legato / slur
            attack_scale = 1.08
            rel_sec = 0.038
            self.settle_level = 0.96
            self.accent_boost = 1.0
            artic_bright = 1.0
            breath_scale = 1.0

        gate_samples = self._compute_gate_samples(raw_samples, artic_kind)
        if not is_slur:
            raw_attack = max(1, int(round(profile.attack_sec * attack_scale * self.sample_rate)))
            raw_settle = max(1, int(round(profile.settle_sec * self.sample_rate)))
            # Cap attack/settle on short notes so they still reach full sustain before release.
            self.attack_samples = min(raw_attack, max(1, gate_samples // 3))
            self.settle_samples = min(raw_settle, max(1, gate_samples // 3))
        self.release_samples = max(1, min(gate_samples // 3, int(round(rel_sec * self.sample_rate))))

        self.base_amp = (vel_norm ** 1.15) * 0.62

        freq = midi_to_freq(self.midi)
        self.base_omega = 2.0 * math.pi * freq / self.sample_rate

        # Low-register psychoacoustic compensation (e.g. tuba E1-Bb1, 41-58 Hz):
        # boost 2nd-5th+ harmonics and brightness so sub-bass notes speak clearly on real speakers.
        low_factor = max(0.0, min(1.0, (48 - self.midi) / 20.0))

        # Non-linear brass brightness: louder velocity opens upper harmonics more.
        vel_bright = 0.62 + 0.38 * (vel_norm ** 0.85)
        self.bright_min = min(0.95, profile.bright_min * vel_bright + 0.16 * low_factor)
        self.bright_max = min(0.98, profile.bright_max * vel_bright * artic_bright + 0.20 * low_factor)

        self.vibrato_omega = 2.0 * math.pi * profile.vibrato_hz / self.sample_rate
        self.vibrato_depth = 0.0 if artic_kind == "staccato" else profile.vibrato_depth
        self.vibrato_delay_samples = int(round(profile.vibrato_delay_sec * self.sample_rate))
        self.vibrato_ramp_samples = max(1, int(round(0.12 * self.sample_rate)))

        self.breath_attack_level = profile.breath_attack_level * breath_scale
        self.breath_sustain_level = profile.breath_sustain_level
        self.breath_lp_alpha = profile.breath_lp_alpha

        nyquist = self.sample_rate * 0.48
        harmonics: list[float] = []
        low_harmonic_boosts = (1.0, 0.95, 1.65, 2.20, 2.00)
        for h_idx, base_w in enumerate(profile.harmonics, start=1):
            if freq * h_idx >= nyquist:
                break
            high_pitch_damp = 1.0 / (1.0 + max(0.0, (self.midi - 72) * 0.025 * max(0, h_idx - 2)))
            low_boost_scale = low_harmonic_boosts[h_idx - 1] if h_idx <= len(low_harmonic_boosts) else 1.40
            low_pitch_boost = 1.0 + low_boost_scale * low_factor if h_idx >= 2 else 1.0
            harmonics.append(base_w * high_pitch_damp * low_pitch_boost)
        # Normalize harmonic sum roughly so perceived loudness stays balanced across instruments.
        h_norm = max(1.0, sum(harmonics) * 0.52)
        self.harmonics = tuple(w / h_norm for w in harmonics)

    def slur_to(
        self,
        note: ActiveNote,
        duration_sec: float,
        instrument: str = DEFAULT_INSTRUMENT_ID,
    ) -> None:
        """Continuous-air legato/slur pitch transition without re-attacking or clicking."""
        old_omega = self.base_omega
        old_amp = self.base_amp
        self.midi = int(note.midi)
        profile = _resolve_brass_profile(instrument)
        raw_samples = max(1, int(round(duration_sec * self.sample_rate)))
        self._configure_note_params(note, profile, raw_samples, is_slur=True)
        if not self.harmonics:
            self.finished = True
            return

        # Keep air column in steady sustain (no attack dip or breath-attack burst).
        self.sample_idx = self.attack_samples + self.settle_samples
        self.total_samples = self.sample_idx + self._compute_gate_samples(raw_samples, self.artic_kind)
        self.fading_out = False
        self.finished = False

        # Smooth ~8ms pitch and amplitude glide across the slur transition.
        self.glide_start_omega = old_omega
        self.glide_target_omega = self.base_omega
        self.glide_start_amp = old_amp
        self.glide_target_amp = self.base_amp
        self.glide_samples = max(1, int(round(0.008 * self.sample_rate)))
        self.glide_remaining = self.glide_samples

    def begin_fade_out(self, fade_samples: int) -> None:
        """Initiate a short click-free fade-out when another monophonic note takes over."""
        if self.finished or self.fading_out:
            return
        self.fading_out = True
        self.fade_total = max(1, min(fade_samples, max(1, self.total_samples - self.sample_idx)))
        self.fade_remaining = self.fade_total

    def render_into(self, mix: list[float], num_frames: int) -> bool:
        """Accumulate up to num_frames samples into mix; return True while still active."""
        if self.finished:
            return False

        remaining = self.total_samples - self.sample_idx
        if self.fading_out:
            remaining = min(remaining, self.fade_remaining)
        frames_to_render = min(num_frames, remaining)
        if frames_to_render <= 0:
            self.finished = True
            return False

        harmonics = self.harmonics
        num_harmonics = len(harmonics)
        attack_samples = self.attack_samples
        settle_samples = self.settle_samples
        release_samples = self.release_samples
        total_samples = self.total_samples
        base_amp = self.base_amp
        settle_level = self.settle_level
        accent_boost = self.accent_boost
        bright_min = self.bright_min
        bright_max = self.bright_max
        bright_span = bright_max - bright_min

        base_omega = self.base_omega
        glide_start_omega = self.glide_start_omega
        glide_target_omega = self.glide_target_omega
        glide_start_amp = self.glide_start_amp
        glide_target_amp = self.glide_target_amp
        glide_samples = self.glide_samples
        glide_remaining = self.glide_remaining
        vib_depth = self.vibrato_depth
        vib_delay = self.vibrato_delay_samples
        vib_ramp = self.vibrato_ramp_samples
        vib_dc = self.vib_dc
        vib_ds = self.vib_ds
        vib_c = self.vib_c
        vib_s = self.vib_s
        c1 = self.c1
        s1 = self.s1

        breath_att = self.breath_attack_level
        breath_sus = self.breath_sustain_level
        breath_alpha = self.breath_lp_alpha
        noise_state = self.noise_state
        noise_lp = self.noise_lp

        fading_out = self.fading_out
        fade_remaining = self.fade_remaining
        fade_total = self.fade_total
        sample_idx = self.sample_idx

        dc = math.cos(base_omega)
        ds = math.sin(base_omega)

        for offset in range(frames_to_render):
            cur_amp = base_amp
            if glide_remaining > 0:
                t_glide = 1.0 - (glide_remaining - 1) / glide_samples
                cur_omega = glide_start_omega + (glide_target_omega - glide_start_omega) * t_glide
                cur_amp = glide_start_amp + (glide_target_amp - glide_start_amp) * t_glide
                dc = math.cos(cur_omega)
                ds = math.sin(cur_omega)
                glide_remaining -= 1
            elif (sample_idx & 15) == 0:
                # Update vibrato LFO and fundamental step at control rate (every 16 samples).
                if vib_depth > 0.0 and sample_idx > vib_delay:
                    ramp = min(1.0, (sample_idx - vib_delay) / vib_ramp)
                    omega = base_omega * (1.0 + vib_depth * ramp * vib_s)
                    dc = math.cos(omega)
                    ds = math.sin(omega)
                # Keep phasors on unit circle.
                r1 = 0.5 * (3.0 - (c1 * c1 + s1 * s1))
                c1 *= r1
                s1 *= r1
                rv = 0.5 * (3.0 - (vib_c * vib_c + vib_s * vib_s))
                vib_c *= rv
                vib_s *= rv

            # Advance vibrato phasor.
            vc_next = vib_c * vib_dc - vib_s * vib_ds
            vs_next = vib_c * vib_ds + vib_s * vib_dc
            vib_c = vc_next
            vib_s = vs_next

            # Advance fundamental phasor.
            c1_next = c1 * dc - s1 * ds
            s1_next = c1 * ds + s1 * dc
            c1 = c1_next
            s1 = s1_next

            # Attack, settle, steady wind-supported sustain, and release breath envelope.
            if sample_idx < attack_samples:
                # Smooth raised-cosine attack for lip-buzz onset without click.
                t_att = (sample_idx + 1) / attack_samples
                att_env = 0.5 * (1.0 - math.cos(math.pi * t_att)) * accent_boost
                brightness = bright_min + bright_span * (t_att ** 1.35)
                breath_lvl = breath_att * math.sin(math.pi * t_att) + breath_sus * t_att
            elif sample_idx < attack_samples + settle_samples:
                t_set = (sample_idx - attack_samples) / settle_samples
                att_env = accent_boost + (settle_level - accent_boost) * t_set
                brightness = bright_max - 0.06 * bright_span * t_set
                breath_lvl = breath_sus
            else:
                att_env = settle_level
                brightness = bright_max - 0.06 * bright_span
                breath_lvl = breath_sus

            rel_rem = total_samples - sample_idx
            rel_env = rel_rem / release_samples if rel_rem < release_samples else 1.0

            fade_env = 1.0
            if fading_out:
                fade_env = fade_remaining / fade_total
                fade_remaining -= 1

            # Synthesize harmonics using angle-addition from fundamental phasor (c1, s1).
            val = harmonics[0] * s1
            if num_harmonics > 1:
                ch = c1
                sh = s1
                # h = 2
                ch_n = ch * c1 - sh * s1
                sh_n = ch * s1 + sh * c1
                ch, sh = ch_n, sh_n
                val += harmonics[1] * sh * (0.72 + 0.28 * brightness)
                b_pow = brightness
                for h_i in range(2, num_harmonics):
                    ch_n = ch * c1 - sh * s1
                    sh_n = ch * s1 + sh * c1
                    ch, sh = ch_n, sh_n
                    val += harmonics[h_i] * sh * b_pow
                    b_pow *= brightness

            # Subtle low-passed breath/lip-buzz noise.
            noise_state = (noise_state * 1664525 + 1013904223) & 0xFFFFFFFF
            white = (noise_state / 2147483648.0) - 1.0
            noise_lp += breath_alpha * (white - noise_lp)

            total_env = cur_amp * att_env * rel_env * fade_env
            mix[offset] += (val + noise_lp * breath_lvl) * total_env
            sample_idx += 1

        self.c1 = c1
        self.s1 = s1
        self.vib_c = vib_c
        self.vib_s = vib_s
        self.glide_remaining = glide_remaining
        self.noise_state = noise_state
        self.noise_lp = noise_lp
        self.fade_remaining = fade_remaining
        self.sample_idx = sample_idx

        if sample_idx >= total_samples or (fading_out and fade_remaining <= 0):
            self.finished = True
            return False
        return True


def synthesize_brass_pcm(
    notes: list[ActiveNote],
    duration_sec: float,
    sample_rate: int = 22050,
    instrument: str = DEFAULT_INSTRUMENT_ID,
) -> bytes:
    """Synthesize 16-bit signed mono PCM audio for a single monophonic brass note."""
    if sample_rate <= 0 or duration_sec <= 0.0:
        return b""

    base_samples = max(1, int(round(duration_sec * sample_rate)))
    if not notes:
        return b"\x00\x00" * base_samples

    # Strict monophony: render only the primary note.
    voice = _BrassVoice(
        notes[0],
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        instrument=instrument,
    )
    mix = [0.0] * base_samples
    voice.render_into(mix, base_samples)
    pcm_bytes, _ = _float_mix_to_pcm16(mix)
    return pcm_bytes


def synthesize_chord_pcm(
    notes: list[ActiveNote],
    duration_sec: float,
    sample_rate: int = 22050,
    instrument: str = DEFAULT_INSTRUMENT_ID,
) -> bytes:
    """Backward-compatible alias for monophonic brass PCM synthesis."""
    return synthesize_brass_pcm(
        notes,
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        instrument=instrument,
    )


class PianoAudioSynth:
    """Non-blocking monophonic brass audio synthesizer with single-thread PortAudio ownership."""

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
        self._active_voice: _BrassVoice | None = None
        self._fading_voices: list[_BrassVoice] = []
        self._pending_slur: tuple[ActiveNote, float, str] | None = None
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
        key = (instrument or "").strip().lower()
        normalized = key if key in _BRASS_PROFILES else normalize_instrument_id(instrument)
        with self._lock:
            self._instrument = normalized

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
        if not enabled:
            self.stop_all()

    def play_notes(self, notes: list[ActiveNote], bpm: int) -> None:
        """Play a single monophonic brass note, slurring on legato or crossfading cleanly."""
        if not notes:
            self.stop_all()
            return
        safe_bpm = max(20, int(bpm))
        beat_sec = 60.0 / safe_bpm
        note = notes[0]
        note_beats = max(0.0625, float(note.duration_beats))
        duration_sec = max(0.06, min(_MAX_NOTE_DURATION_SEC, note_beats * beat_sec))

        with self._lock:
            if self._shutdown or not self._enabled:
                return
            instrument = self._instrument
            if (
                self._active_voice is not None
                and not self._active_voice.finished
                and not self._active_voice.fading_out
                and _parse_articulation(note.articulation) == "legato"
            ):
                self._pending_slur = (note, duration_sec, instrument)
                self._ensure_worker_locked()
                self._cond.notify_all()
                return

            self._pending_slur = None
            new_voice = _BrassVoice(
                note,
                duration_sec=duration_sec,
                sample_rate=self.sample_rate,
                instrument=instrument,
            )
            if new_voice.finished:
                return
            if self._active_voice is not None and not self._active_voice.finished:
                fade_samples = max(1, int(round(_TRANSITION_FADE_SEC * self.sample_rate)))
                self._active_voice.begin_fade_out(fade_samples)
                self._fading_voices.append(self._active_voice)
                if len(self._fading_voices) > 8:
                    self._fading_voices = self._fading_voices[-8:]
            self._active_voice = new_voice
            self._ensure_worker_locked()
            self._cond.notify_all()

    def stop_all(self) -> None:
        """Immediately halt all active voices and CLI players without touching PortAudio."""
        procs: list[tuple[subprocess.Popen[bytes], str, str, int]]
        with self._lock:
            self._play_gen += 1
            self._active_voice = None
            self._fading_voices.clear()
            self._pending_slur = None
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
            self._active_voice = None
            self._fading_voices.clear()
            self._pending_slur = None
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

    def _has_voices_locked(self) -> bool:
        return (
            (self._active_voice is not None and not self._active_voice.finished)
            or any(not v.finished for v in self._fading_voices)
            or self._pending_slur is not None
        )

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
                    while (not self._has_voices_locked() or not self._enabled) and not self._shutdown:
                        wait_timeout = 0.1 if self._active_procs else 0.5
                        self._cond.wait(timeout=wait_timeout)
                        if self._active_procs:
                            break
                    if self._shutdown:
                        break
                    if not self._has_voices_locked() or not self._enabled:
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
                    if self._pending_slur is not None:
                        slur_note, slur_dur, slur_inst = self._pending_slur
                        self._pending_slur = None
                        if self._active_voice is not None and not self._active_voice.finished:
                            self._active_voice.slur_to(
                                slur_note,
                                duration_sec=slur_dur,
                                instrument=slur_inst,
                            )
                        else:
                            self._active_voice = _BrassVoice(
                                slur_note,
                                duration_sec=slur_dur,
                                sample_rate=self.sample_rate,
                                instrument=slur_inst,
                            )
                    if (
                        self._shutdown
                        or not self._enabled
                        or self._play_gen != start_gen
                        or not self._has_voices_locked()
                    ):
                        break
                    fading_list = [v for v in self._fading_voices if not v.finished]
                    active = self._active_voice

                mix = [0.0] * _FRAME_SAMPLES
                for fading in fading_list:
                    fading.render_into(mix, _FRAME_SAMPLES)
                if active is not None and not active.finished:
                    active.render_into(mix, _FRAME_SAMPLES)

                frame_bytes, last_sample = _float_mix_to_pcm16(mix)
                stream.write(frame_bytes)
                wrote_any_frame = True

                with self._lock:
                    if self._fading_voices:
                        self._fading_voices = [v for v in self._fading_voices if not v.finished]
                    if self._active_voice is not None and self._active_voice.finished:
                        self._active_voice = None
                    if (
                        self._shutdown
                        or not self._enabled
                        or self._play_gen != start_gen
                        or not self._has_voices_locked()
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
        """Render the current monophonic voice and launch a non-blocking CLI player."""
        prior_procs: list[tuple[subprocess.Popen[bytes], str, str, int]]
        with self._lock:
            if self._shutdown or not self._enabled or self._play_gen != gen:
                return
            voice = self._active_voice
            pending_slur = self._pending_slur
            self._active_voice = None
            self._fading_voices.clear()
            self._pending_slur = None
            prior_procs = list(self._active_procs)
            self._active_procs.clear()
            if pending_slur is not None:
                voice = _BrassVoice(
                    pending_slur[0],
                    duration_sec=pending_slur[1],
                    sample_rate=self.sample_rate,
                    instrument=pending_slur[2],
                )
            if voice is None or voice.finished:
                if prior_procs:
                    self._terminate_cli_procs(prior_procs)
                return

        if prior_procs:
            self._terminate_cli_procs(prior_procs)

        total_samples = min(voice.total_samples, int(_MAX_NOTE_DURATION_SEC * self.sample_rate))
        if total_samples <= 0:
            return

        mix = [0.0] * total_samples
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
