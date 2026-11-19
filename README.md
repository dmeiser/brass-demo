# Piano Song Decision Flowcharts (Human Performer Model)

A complete decision-path model of playing a song on a piano, grown from a core seed sequence and scoped to a **single standard human performer**.

## Seed Questions
Every flowchart in this repository preserves and expands this core backbone:
1. *"What note or notes do I start with?"*
2. *"Should I play one note, two notes, three notes, etc.?"*
3. If more than one note: *"Which note is note 1?"*, *"Which note is note 2?"*, etc.
4. *"Should note 1 be a sixteenth, eighth, etc.?"* (and likewise for each additional note)
5. *"What note or notes should I play next?"*
6. *"Is this song done?"*

## Model Scope: Standard Human Performer
To keep the model practical and intuitive, we bake in the physical realities of **one human pianist**:
- **2 hands × 5 fingers** (max **10 simultaneous finger-struck notes**, further constrained to `5 minus currently held fingers` per hand)
- **~1-octave hand span** per hand (wider chords trigger hand-sharing, rolling/arpeggiation, pedal-catching, or re-voicing)
- **2 feet** (Right foot on sustain/damper pedal; left foot on soft/una corda or sostenuto)
- **Human feedback loop** (listening for mistakes and branching on *performing* vs. *practicing*)

## Files in This Directory

| File | Description |
| --- | --- |
| [`human-pianist-flowchart.md`](./human-pianist-flowchart.md) | **Start here.** Single unified end-to-end flowchart for a human pianist. |
| [`detailed-subflows.md`](./detailed-subflows.md) | Full modular breakdown expanding every branch across Master + Sub-Flows A–E + Hand-Span Adaptation. |
| [`diagrams/human-pianist.mmd`](./diagrams/human-pianist.mmd) | Raw Mermaid source for the unified Human Pianist Flowchart. |
| [`diagrams/master.mmd`](./diagrams/master.mmd) | Raw Mermaid source for the modular Master Flowchart. |
| [`diagrams/subflow-a-setup.mmd`](./diagrams/subflow-a-setup.mmd) | Sub-Flow A: Pre-song setup (source, key, meter, tempo, pickup, hand/foot placement). |
| [`diagrams/subflow-b-event-count.mmd`](./diagrams/subflow-b-event-count.mmd) | Sub-Flow B: Event type & note count (0 rest, 1–10 notes split across LH/RH, onset style). |
| [`diagrams/subflow-c-per-note.mmd`](./diagrams/subflow-c-per-note.mmd) | Sub-Flow C: Per-note loop (pitch, octave, accidental, duration, ornaments, finger, articulation, dynamics). |
| [`diagrams/hand-span-adaptation.mmd`](./diagrams/hand-span-adaptation.mmd) | Human Hand-Span Adaptation Gate (hand-sharing, rolling, pedal-catch & jump, re-voicing). |
| [`diagrams/subflow-d-pedals-polyphony.mmd`](./diagrams/subflow-d-pedals-polyphony.mmd) | Sub-Flow D: Pedaling, key strike, ear/mistake check, and polyphonic finger hold/release loop. |
| [`diagrams/subflow-e-navigation-ending.mmd`](./diagrams/subflow-e-navigation-ending.mmd) | Sub-Flow E: Form navigation (repeats, endings, D.C./D.S./Coda), mid-song changes, and ending sequence. |

## Running the App & Tests

### Graphical Piano UI (GTK4)
Launch the interactive 88-key piano desktop application with Start/Stop controls, a live **16th-note resolution grid (`1, e, &, a`)** (`0.25` beats per tick), a **Measure-at-a-Time 16-Mask decision pipeline** (~5–6 RTTs per 16-tick 4/4 measure) with the **complete 8-duration set** (`sixteenth`, `eighth`, `dotted_eighth`, `quarter`, `dotted_quarter`, `half`, `dotted_half`, `whole`) where parent answers propagate to children across:
- **4-layer Setup** (`state["setup_decisions_so_far"]`): `key_signature` → `musical_style` → `[time_signature, tempo_bpm]` → `[rh_clef, lh_clef, pickup_measure, opening_dynamic]`,
- **Per-Measure Pipeline (`state["current_measure_decisions"]`)**:
  1. **Call 1 — Measure Rhythm Grid & Pedals** (`lh_b{b}_mask`, `rh_b{b}_mask` over all 16 complete 16th-note beat masks `"....".. "xxxx"`, plus `sustain_pedal` and `soft_pedal`; 0 ms when satisfied from `_spec_measure_future` prefetched during Measure `M-1`, with a Measure-1 First-Sound Guard and a silent/held fast path skipping Step 2 & Super-Positioning when all masks are `"...."`),
  2. **Step 2 — Concurrent LH & RH Measure Note Planning** (parallelized via `ThreadPoolExecutor` when `parallel_hands=true`): **Hand Call A** (1 batched `{hand}_t{t}_mode` across all `x` onsets), **Hand Call B** (sequential pitch/root walk across onsets: `{hand}_t{t}_chord_root`, direct `{hand}_t{t}_pitch` with ergonomic finger assignment, or `{hand}_t{t}_f{f}_play` + `{hand}_t{t}_f{f}_pitch`), and **Hand Call C** (1 batched call for all remaining chord qualities/inversions/styles, all 8 durations, `{hand}_articulation`, and `{hand}_dynamic`),
  3. **Step 3 — Measure-Level Super-Positioning + `is_song_done` + Speculative Measure `M+1` Prefetch**: simulates Candidates `1..K` into standard ABC 2.1 measure snippets (`sound_good` [`Yes` / `Yes, with resolution` / `No`], `makes_sense`, `too_repetitive`, `is_song_done`) concurrently with speculative Measure `M+1` Call 1 prefetch (`speculative_prefetch=true`, kept when Candidate 1 wins and cancelled/retried on Candidate 2/3 or rejection).

Includes **standard ABC 2.1 notation (`L:1/16`, `V:1` RH & `V:2` LH)** via `piano_demo/abc_notation.py` (`composition_played_so_far` and `engine.get_abc_score()`), **strictly basic, non-directive decision questions**, tension/resolution tracking, live **10-finger (`LH 5–1`, `RH 1–5`) and per-hand technique indicators** (`Block Chord`, `Roll`, `Melody`, `Hold`/`Rest`), clef, pedal, Super-Positioning coherence (`Fit: <score>%`, `Tension: <n>b`, `Retries: <r>`), and queue-depth telemetry, a **continuous polyphonic audio voice mixer** with single-threaded PortAudio synthesis and staggered rolled-chord audio, a threaded producer-consumer playback queue (backed by a concurrent HTTP/TLS keep-alive pool), and the live `opencode/jev-1.13-free` / `typesafe/jev-1.14` decision trace:

```bash
python3 main.py
# or directly via the system Python shebang:
./main.py
```

### Headless Verification & Preview Rendering
Run a quick terminal-only decision loop (e.g. 8 sixteenth-note ticks = 2 full beats) or render a sample 88-key keyboard state to PNG without opening a GTK window:

```bash
python3 main.py --headless-steps 8
python3 main.py --render-preview /tmp/piano_preview.png
```

### Configuration
Runtime settings live in `.config` (gitignored, `0600` permissions; see [`.config.example`](./.config.example) for the schema). By default, `.config` is bootstrapped from `~/.local/share/opencode/auth.json` (`bootstrap_config_from_opencode()`) targeting `opencode/jev-1.13-free` via OpenCode System One (`https://opencode.ai/inference/systemone/v1`). Tempo and when the composition finishes are decided solely by the model rather than static config limits.

Key configurable fields in `.config`:
- `prebuffer_events` (default `8` ticks / 2 beats, min `1`) and `queue_maxsize` (default `32` ticks / 8 beats, min `prebuffer_events`): control how many 16th-note events the decision producer pre-buffers before playback begins and the maximum lookahead queue depth.
- `superposition_candidates` (default `3`, clamped `1..5`): number of candidate measure continuations evaluated in a **Super-Positioning** call (`"would this sound good?"` [`Yes` / `Yes, with resolution` / `No`], `"does this make sense for this composition?"` [`Yes` / `No`], `"is this too repetitive?"` [`Yes` / `No`]) against `composition_played_so_far` / `composition_so_far` and `current_measure_decisions`.
- `superposition_max_retries` (default `2`, clamped `0..5`): how many times a measure continuation that fails any Super-Positioning gate (`sound_good == "no"`, `makes_sense < 0.5`, `too_repetitive >= 0.5`, or `sound_good == "yes_with_resolution"` when the tension cap is reached) is discarded and sent back through the measure pipeline to re-decide before falling back to the best candidate seen.
- `max_tension_beats` (default `2`, clamped `1..8`): maximum consecutive tensions allowed with `sound_good="yes_with_resolution"` (dissonance/suspension/passing tension) before a resolving measure (`sound_good="yes"`) is required.
- `sampling_temperature` (default `0.0` for deterministic argmax decisions, clamped `0.0..2.0`) and `sampling_top_p` (default `0.92`, clamped `0.1..1.0`): optional weighted probability sampling controls for sequential decision distributions while keeping Super-Positioning acceptance gates strictly deterministic.
- `parallel_hands` (default `true`): runs Left Hand and Right Hand measure planning concurrently via `ThreadPoolExecutor` when both hands have onsets in a measure.
- `speculative_prefetch` (default `true`): speculatively prefetches Measure `M+1` Call 1 (rhythm masks & pedals) during Measure `M` Super-Positioning, keeping the result when Candidate 1 wins and discarding it on Candidate 2/3 or retry.
- `composition_context_max_beats` (default `64` beats = 16 full 4/4 measures, min `4`) and `composition_context_max_chars` (default `12000` characters, ~3,000 tokens within `opencode/jev-1.13-free`'s 64,000-token context window, min `512`): cap the rolling ABC 2.1 `composition_so_far` score sent in `state` on every decision call, retaining the opening 4-beat (16-tick) thematic motif anchor plus the most recent ticks whenever truncated.

Pass `--config <path>` to `main.py` to use an alternate config file.

### Running Tests
```bash
python3 -m unittest discover -s tests -v
```

