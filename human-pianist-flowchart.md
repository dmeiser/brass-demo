# Unified Human Pianist Flowchart

This is the single-view end-to-end decision flowchart for **one standard human pianist** (2 hands × 5 fingers, ~1-octave hand span, 2 feet, 2 ears). Your original seed questions are labeled `SEED:`.

> Standalone Mermaid source: [`diagrams/human-pianist.mmd`](./diagrams/human-pianist.mmd)

## Key Human-Performer Simplifications & Paths
- **0–10 Note Cap Split by Hand:** Every musical event splits into **0 notes (rest)** or **1–10 notes** distributed across **Left Hand (0–5 free fingers)** and **Right Hand (0–5 free fingers)**.
- **Free-Finger Budget:** While a finger holds a longer note (polyphony), that hand has fewer free fingers (`5 - held`) until the finger lifts.
- **Hand-Span Check:** If 2–5 notes in one hand exceed your physical reach, you branch to **roll/arpeggiate** or **borrow a finger** from the other hand.
- **Ear / Mistake Loop:** After striking keys, a human listens—branching on **performing** (stay in tempo, keep going) vs. **practicing** (stop, reset, retry).

## Flowchart

```mermaid
flowchart TD
    Start(["Start: Sit at Piano"]) --> Prep["Prepare: Pick Song, Key, Meter, Tempo (Count In), Place LH/RH & Right Foot"]
    Prep --> QStart["SEED: What note or notes do I start with?"]

    QStart --> QCount{"SEED: Play 0, 1, 2... up to 10 notes?"}
    QCount -->|"0 notes (Rest)"| Rest["Choose Rest Duration (Whole..32nd, Dotted, Fermata) & Hold vs. Damp"]
    Rest --> Advance

    QCount -->|"1 to 10 notes"| SplitHands["Split Across 2 Hands: Left Hand (0-5 free fingers) & Right Hand (0-5 free fingers)"]
    SplitHands --> NotePitch["SEED: For Note 1, Note 2... (max 5/hand): Which pitch & octave? (A-G, accidental, tie/retake)"]
    NotePitch --> NoteDur["SEED: Should this note be a 16th, 8th, quarter, half, whole, etc.? (+ dotted/triplet/tied)"]
    NoteDur --> NoteFeel["Choose Finger (1-5, looking ahead), Articulation (Legato/Staccato/Accent) & Dynamics (p-f)"]
    NoteFeel --> MoreNotes{"More notes left to assign in this event?"}
    MoreNotes -->|"Yes: Next note"| NotePitch

    MoreNotes -->|"No"| SpanCheck{"If 2-5 notes in one hand: Does it fit my hand span?"}
    SpanCheck -->|"Yes (or 1 note)"| Pedal
    SpanCheck -->|"No (Too wide)"| Adapt["Roll / Arpeggiate Chord OR Borrow a Finger from Other Hand"] --> Pedal

    Pedal["Feet: Right Foot Sustain (Up / Down / Re-pedal) & Left Foot Soft (Up / Down)"] --> Strike["Press Key(s) with Chosen Fingers"]

    Strike --> EarCheck{"Human Ear Check: Right notes & timing?"}
    EarCheck -->|"Yes"| Advance
    EarCheck -->|"No (Mistake!)"| Mode{"Performing or Practicing?"}
    Mode -->|"Performing"| IgnoreErr["Keep tempo, ignore mistake, move on"] --> Advance
    Mode -->|"Practicing"| Retry["Stop, reset hand position, retry phrase"] --> SplitHands

    Advance["Advance Time to Earliest Note Release or Next Beat (Apply Rubato / Rit. / Accel.)"] --> Release{"Did any held finger finish its duration?"}
    Release -->|"Yes (untied)"| Lift["Lift Finished Finger(s) (Now Free)"] --> NewEvent
    Release -->|"No or Tied"| KeepHold["Keep Finger(s) Down (Polyphony)"] --> NewEvent

    NewEvent{"Does a new note, chord, or rest start right now?"}
    NewEvent -->|"No (still holding/resting)"| Advance
    NewEvent -->|"Yes"| Done{"SEED: Is this song done?"}

    Done -->|"No"| Nav["Follow Form: Next Beat, Repeat, 1st/2nd Ending, D.C./D.S./Coda + Any Key/Tempo Change"]
    Nav --> QNext["SEED: What note or notes should I play next?"]
    QNext --> QCount

    Done -->|"Yes"| FinalEnd["Hold Final Note(s) / Fermata, Release Remaining Fingers & Lift Pedals"]
    FinalEnd --> Complete(["Song Complete"])
```

For the fully expanded breakdown of every decision cluster, see [`detailed-subflows.md`](./detailed-subflows.md).
