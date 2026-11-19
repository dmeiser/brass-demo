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
Launch the interactive 88-key piano desktop application with Start/Stop controls, a live **16th-note resolution grid (`1, e, &, a`)** (`0.25` beats per tick), **strictly basic, non-directive decision questions** using human finger names (`"What key should this musical composition use?"`, `"What rhythm pattern should the left hand play on this beat?"`, `"Which free left-hand fingers should play?"`, `"What note should the left index finger play?"`, `"What duration should the left index finger hold?"`, `"Is this musical composition done?"`), **beat-batched rhythm patterns** (`quarter_on_1`, `two_eighths`, `dotted_eighth_sixteenth`, `eighth_two_sixteenths`, `two_sixteenths_eighth`, `four_sixteenths`, `syncopated_offbeat`), a **Super-Positioning composition evaluator** with split basic questions (`"Candidate {i}: Would this sound good?"` → `Yes` / `Yes, with resolution` / `No`, plus `"Candidate {i}: Does this make sense for this composition?"` → `Yes` / `No`) and a **discard-and-retry loop** with tension/resolution tracking, live **10-finger (`LH 5–1`, `RH 1–5`) and per-hand technique indicators** (`Block Chord`, `Roll`, `Indep. Fingers`, `Melody`, `Hold`/`Rest`), clef, pedal, Super-Positioning coherence (`Fit: <score>%`, `Tension: <n>b`, `Retries: <r>`), and queue-depth telemetry, a **continuous polyphonic audio voice mixer** with single-threaded PortAudio synthesis and staggered rolled-chord audio, a threaded producer-consumer playback queue (driven by a persistent keep-alive HTTP/TLS client), and the live `opencode/jev-1.13-free` decision trace:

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
- `superposition_candidates` (default `3`, clamped `1..5`): number of candidate beat continuations generated in superposition from Call 1 & Call 2 probability distributions and evaluated in a single batched **Super-Positioning** call (`"Candidate {i}: Would this sound good?"` [`Yes` / `Yes, with resolution` / `No`], `"Candidate {i}: Does this make sense for this composition?"` [`Yes` / `No`], and `"Which candidate continuation should play next?"`) against `composition_so_far`.
- `superposition_max_retries` (default `2`, clamped `0..5`): how many times a beat continuation that fails either Super-Positioning gate (`sound_good == "no"`, `makes_sense < 0.5`, or `sound_good == "yes_with_resolution"` when the tension cap is reached) is discarded and sent back through Call 1 & Call 2 to re-decide before falling back to the best candidate seen.
- `max_tension_beats` (default `2`, clamped `1..8`): maximum consecutive beats allowed with `sound_good="yes_with_resolution"` (dissonance/suspension/passing tension) before a resolving beat (`sound_good="yes"`) is required.
- `composition_context_max_beats` (default `64` beats = 16 full 4/4 measures, min `4`) and `composition_context_max_chars` (default `12000` characters, ~3,000 tokens within `opencode/jev-1.13-free`'s 64,000-token context window, min `512`): cap the rolling `composition_so_far` history sent in `state` on every decision call, retaining the opening 4-beat thematic motif anchor plus the most recent beats whenever truncated.

Pass `--config <path>` to `main.py` to use an alternate config file.

### Running Tests
```bash
python3 -m unittest discover -s tests -v
```

