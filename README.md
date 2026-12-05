# Real-Time Brass Composition Studio

A real-time monophonic solo streaming brass composition studio for **Tuba** (default), **Euphonium**, and **Trumpet**, powered by OpenCode System One decision trees, Standard ABC 2.1 notation, GTK4 + Cairo visualization, and brass audio synthesis.

## Overview

The studio composes music purely in the **musical domain**—generating strictly monophonic solo brass scores (`V:1`, at most 1 note sounding at a time) measure by measure on a **16th-note resolution grid (`1, e, &, a`)** (`0.25` beats per tick) without physical finger or hand-span simulation.

### Solo Brass Composition Pipeline

After a 4-layer setup phase (`key_signature` → `musical_style` → `[time_signature, tempo_bpm]` → `[v1_clef, pickup_measure, opening_dynamic]`), each measure is composed sequentially:

1. **Rhythm (Two-Stage Coherent Bar Rhythm)** — Stage 1A asks `v1_has_onsets` (`noul`) plus an active Bar Beat Skeleton (`v1_beat_skeleton`, selecting which beat(s) carry onsets). When active, Stage 1B chooses `v1_b{b}_mask` for those active beats from the **15 active 16th-note patterns** (never `"...."`). Runs in 0 ms when satisfied from the speculative Measure `M+1` prefetch.
2. **Melodic Notes** — Plans all active solo onsets via a sequential pitch walk across the instrument's range, plus durations, brass articulation (`legato`, `staccato`, `tenuto`, `accent`), and dynamics (`pp`–`ff`). Renders the completed bar into single-voice ABC (`[V:1]`).
3. **Measure Super-Positioning + Speculative `M+1` Prefetch** — Simulates `1..K` candidate measure continuations into ABC 2.1 snippets (`V:1`) while carrying `composition_principles`, the pinned `opening_motif_abc`, and 4-bar `measure_in_phrase` tracking in `state`, and evaluates `sound_good` (`Yes` / `Yes, with resolution` / `No`), `makes_sense`, `too_repetitive`, and `is_song_done` in parallel with speculatively prefetching Measure `M+1` Rhythm Stage 1A. Rejected measures discard cleanly and retry (up to `superposition_max_retries`), enforcing `max_tension_beats` before requiring resolution.

### Musical Capabilities

- **Strict Monophony (`MAX_NOTES_PER_VOICE = 1`)**: At most **1 active note at a time**, matching real-world solo brass performance, with smooth cross-barline note holds.
- **Instrument-Tailored Ranges**: Pitch selection is constrained to the selected brass instrument's playable range and clef, mirrored in the Live Brass Scroll.
- **Complete Rhythmic Duration Set (down to 32nd Notes & Triplets)**: Supports `thirty_second` (`0.125`), `sixteenth` (`0.25`), `eighth` (`0.5`), `dotted_eighth` (`0.75`), `quarter` (`1.0`), `dotted_quarter` (`1.5`), `half` (`2.0`), `dotted_half` (`3.0`), `whole` (`4.0`), and triplet subdivisions.
- **Phrase & Motif Continuity**: Pins `opening_motif_abc` across the score and tracks `measure_in_phrase` (`1..4`) alongside `composition_principles` for cohesive phrase arcs and motivic development.
- **Standard ABC 2.1**: Emits single-voice **ABC 2.1** notation (`L:1/16`, `V:1`) via `brass_demo/abc_notation.py`, exportable with `--export-abc`.

### Selectable Brass Instruments

- **Tuba** (`tuba`, default): `E1..C4` (MIDI `28..60`, Bass clef)
- **Euphonium** (`euphonium`): `E2..Bb4` (MIDI `40..70`, Bass or Tenor clef)
- **Trumpet** (`trumpet`): `E3..C6` concert / `F#3..D6` written in Bb (MIDI `52..84`, Treble clef)

### GTK4 Studio UI & Audio

- **Instrument & Style Selectors**: Header dropdowns to choose between **Tuba** (default), **Euphonium**, and **Trumpet** (updating the active pitch range, default clef, prompt guidance, and brass synthesis timbre), and musical **Style** (`Random` default, `Big band`, `Brass fanfare`, `Classical lyrical`, `Romantic expressive`, `Jazz solo`, or `Minimalist pulse`).
- **Brass Composition Scroll**: Single-lane (`SOLO`) scrolling timeline tailored to the selected brass instrument's range, showing played history, a glowing cyan playhead, upcoming pre-buffered measures, `16TH [1][e][&][a]` subdivision pips, a solo status pill (`SOLO · <note/style>`), and a live ABC strip.
- **Brass Instrument Graphic, Valve Fingering & Register Display**: Renders an adaptive vector illustration for **Tuba** (upright wide bell, coiled tubing, 4 valves), **Euphonium** (compact upright bell, compensating loop, 4 valves), or **Trumpet** (horizontal leadpipe, 3 piston valves, flared bell) with live valve animations, active solo note & fingering readout, and a brass register span bar.
- **Decision Trace & Brass Audio**: Live System One decision trace panel, Super-Positioning telemetry (`Fit`, `Tension`, `Retries`, queue depth), threaded producer-consumer playback queue backed by a concurrent HTTP/TLS keep-alive pool, and single-threaded continuous monophonic brass PortAudio synthesis (`brass_demo/audio.py`).

## Running the App & CLI

### Graphical Studio (GTK4)

```bash
python3 main.py --instrument tuba --style random
# or directly via the system Python shebang:
./main.py
```

### Headless Mode, ABC Export, & Preview Rendering

Run a synchronous headless composition loop (`N` 16th-note ticks), optionally export the resulting ABC 2.1 score, or render a combined Composition Scroll + Brass Instrument preview PNG without opening a GTK window:

```bash
python3 main.py --headless-steps 16 --instrument tuba --style big_band
python3 main.py --headless-steps 32 --instrument trumpet --export-abc /tmp/composition.abc
python3 main.py --render-preview /tmp/brass_preview.png --instrument euphonium
```

Pass `--config <path>` to use an alternate JSON config file.

## Configuration

Runtime settings live in `.config` (gitignored, `0600` permissions; see [`.config.example`](./.config.example) for the schema). If bootstrapped from `~/.local/share/opencode/auth.json` (`bootstrap_config_from_opencode()`), `.config` targets `opencode/jev-1.13-free` via OpenCode System One. Tempo and when a composition ends are decided exclusively by the model. Legacy unknown keys in existing `.config` files are ignored cleanly by `load_config()`.

Supported fields in `.config`:

- `provider` (default `"opencode"`): Inference provider identifier (e.g., `"opencode"` or `"openrouter"`).
- `model` (default `"opencode/jev-1.13-free"`): Model identifier (or vendor-prefixed ID such as `"typesafe/jev-1.14"`).
- `api_base_url` (default `"https://opencode.ai/inference/systemone/v1"`): Decision API base URL or endpoint.
- `api_key` / `fallback_api_key`: Primary and optional fallback (HTTP 429) API keys.
- `timeout_seconds` (default `30.0`): Per-request HTTP timeout in seconds.
- `instrument` (default `"tuba"`): Selected solo brass instrument (`"tuba"`, `"euphonium"`, or `"trumpet"`).
- `style` (default `"random"`): Selected musical style (`"random"`, `"big_band"`, `"brass_fanfare"`, `"classical_lyrical"`, `"romantic_expressive"`, `"jazz_solo"`, or `"minimalist_pulse"`).
- `audio_enabled` (default `true`): Enables live monophonic brass PortAudio synthesis.
- `prebuffer_events` (default `8`, min `1`): 16th-note ticks pre-buffered before playback begins.
- `queue_maxsize` (default `32`, min `prebuffer_events`): Maximum lookahead event queue depth.
- `composition_context_max_beats` (default `64`, min `4`) & `composition_context_max_chars` (default `12000`, min `512`): Caps on the rolling ABC 2.1 score context sent in `state` (retaining the opening thematic motif anchor plus the most recent measures).
- `superposition_candidates` (default `3`, clamped `1..5`): Number of candidate measure continuations evaluated per Super-Positioning step.
- `superposition_max_retries` (default `2`, clamped `0..5`): Maximum measure regeneration retries when all candidates fail Super-Positioning gates.
- `max_tension_beats` (default `2`, clamped `1..8`): Maximum consecutive unresolved tensions (`sound_good="yes_with_resolution"`) before a resolving measure is required.
- `sampling_temperature` (default `0.0`, clamped `0.0..2.0`) & `sampling_top_p` (default `0.92`, clamped `0.1..1.0`): Optional weighted sampling controls for creative decision steps while keeping Super-Positioning acceptance gates deterministic.
- `speculative_prefetch` (default `true`): Speculatively prefetches Measure `M+1` Rhythm Stage 1A during Measure `M` Super-Positioning (kept when Candidate 1 wins and cancelled on retry, non-Candidate-1 win, ending, or stop).
- `composition_principles` (default `DEFAULT_COMPOSITION_PRINCIPLES`): Core solo brass musical-craft principles (form & phrase arc, motif development, solo monophonic line, rhythmic & breathing balance, expression & register) included in decision `state` context; customizable via `.config` (blank/whitespace falls back to default).

## Running Tests

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```
