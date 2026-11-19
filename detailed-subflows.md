# Detailed Piano Decision Paths (Modular Sub-Flows)

This document expands every cluster of the **Human Pianist Flowchart** into explicit, concrete decision paths so no branch is hidden behind `"etc."`.

---

## Master Flowchart

> Source: [`diagrams/master.mmd`](./diagrams/master.mmd)

```mermaid
flowchart TD
    Start(["Start: Sit at Piano"]) --> Setup["Sub-Flow A: Song Setup (Source, Key, Meter, Tempo, Hand & Foot Positions)"]
    Setup --> QStart["SEED: What note or notes do I start with?"]

    QStart --> QCount{"SEED: Play 0, 1, 2... up to 10 notes?"}
    QCount -->|"0 notes (Rest)"| RestPath["Sub-Flow B: Rest Duration & Hold/Damp Check"]
    QCount -->|"1 to 10 notes"| SplitPath["Sub-Flow B: Split Across LH (0-5) & RH (0-5) + Onset Style"]
    SplitPath --> NoteLoop["Sub-Flow C: Per-Note Decisions (Pitch, Duration, Ornaments, Finger, Touch, Dynamics)"]

    NoteLoop --> MoreNotes{"More notes in this event (Note 2..Note N)?"}
    MoreNotes -->|"Yes: Next note"| NoteLoop
    MoreNotes -->|"No: All notes defined"| SpanGate["Hand-Span Adaptation Gate: Fits Within Reach?"]

    SpanGate --> Pedal["Sub-Flow D1: Feet & Pedal Decisions (Sustain, Sostenuto, Soft)"]
    Pedal --> Strike["Execute: Press Key(s) & Add to Active Held Fingers"]
    Strike --> Ear["Sub-Flow D2: Human Ear Check (Right Notes & Timing? Mistake Recovery)"]

    RestPath --> Advance
    Ear --> Advance["Sub-Flow D3: Advance Time & Polyphonic Finger Release Loop"]

    Advance --> NewEvent{"Does a new musical event start now?"}
    NewEvent -->|"No (still holding or resting)"| Advance
    NewEvent -->|"Yes"| Done{"SEED: Is this song done?"}

    Done -->|"No"| Nav["Sub-Flow E: Form & Navigation (Sequential, Repeat, Volta, D.C./D.S./Coda)"]
    Nav --> GlobalCheck{"New Measure or Global Change (Key, Meter, Tempo, Clef)?"}
    GlobalCheck -->|"Yes"| UpdateState["Reset Measure Accidentals / Update Global State"]
    GlobalCheck -->|"No"| QNext
    UpdateState --> QNext["SEED: What note or notes should I play next?"]
    QNext --> QCount

    Done -->|"Yes"| EndSeq["Sub-Flow E: Final Hold / Fermata, Lift Remaining Fingers & Pedals"]
    EndSeq --> Finish(["Song Complete"])
```

---

## Sub-Flow A: Pre-Song Setup (Before Beat 1)

> Source: [`diagrams/subflow-a-setup.mmd`](./diagrams/subflow-a-setup.mmd)

```mermaid
flowchart TD
    S0(["Before Beat 1: Sit at Piano"]) --> Source{"What is the musical source?"}
    Source -->|"Written Score"| ReadScore["Follow exact notation"]
    Source -->|"Lead Sheet / Chords"| VoicingMode["Choose chord voicings & accompaniment pattern"]
    Source -->|"By Ear / Memory / Improv"| ImprovMode["Choose tonal center & harmonic plan"]

    ReadScore --> KeySig
    VoicingMode --> KeySig
    ImprovMode --> KeySig

    KeySig{"Key Signature?"} -->|"0-7 Sharps / 0-7 Flats / Atonal"| SetKey["Set default pitch alterations"]
    SetKey --> Meter{"Time Signature / Meter?"}
    Meter -->|"Simple: 2/4, 3/4, 4/4, 2/2"| SetBeat["Set beat unit & bar length"]
    Meter -->|"Compound: 6/8, 9/8, 12/8"| SetBeat
    Meter -->|"Asymmetric: 5/4, 7/8 or Free"| SetBeat

    SetBeat --> Tempo{"Initial Tempo?"}
    Tempo -->|"Largo to Presto / Exact BPM"| SetClock["Count yourself in & set internal pulse"]
    SetClock --> Pickup{"Start on Beat 1 or Pickup (Anacrusis)?"}
    Pickup -->|"Beat 1"| HandPos
    Pickup -->|"Pickup Measure"| SetOffset["Start on partial measure beat"] --> HandPos

    HandPos["Place Left Hand & Right Hand on Starting Positions, Rest Right Foot on Sustain Pedal"] --> ToSeed(["Proceed to Starting Note(s)"])
```

---

## Sub-Flow B: Event Type & Note Count (0 to 10 Notes)

> Source: [`diagrams/subflow-b-event-count.mmd`](./diagrams/subflow-b-event-count.mmd)

```mermaid
flowchart TD
    B0(["Musical Event Starts"]) --> Count{"SEED: How many notes start now? (0 to 10 max)"}

    Count -->|"0 notes (Both Hands Rest)"| RVal{"Rest Value?"}
    RVal -->|"Whole, Half, Quarter, 8th, 16th, 32nd, 64th, Multi-bar"| RMod{"Dotted, Tuplet, or Fermata?"}
    RMod --> RSound{"Held fingers or sustain pedal still ringing?"}
    RSound -->|"Yes: Polyphony/Pedal"| KeepRing["Allow ringing notes to continue"]
    RSound -->|"No: Full Silence"| DampAll["Ensure keys & sustain pedal are up"]
    KeepRing --> ToTime(["Proceed to Advance Time"])
    DampAll --> ToTime

    Count -->|"1 note (Single / Monophonic)"| AssignHand1{"Left Hand or Right Hand?"}
    AssignHand1 -->|"LH (1) / RH (0)"| InitSingle["Set N = 1, i = 1"]
    AssignHand1 -->|"LH (0) / RH (1)"| InitSingle

    Count -->|"2 to 10 notes (Chord / Multi-Voice)"| Split{"Split across 2 Hands (respecting free fingers)"}
    Split -->|"LH: 0-5 free fingers, RH: 0-5 free fingers"| Multi{"How do the N notes enter?"}
    Multi -->|"Simultaneous (Block Chord)"| InitBlock["Set N = note count, i = 1 (Onset = simultaneous)"]
    Multi -->|"Arpeggiated / Rolled (Up or Down)"| InitRoll["Set N = note count, i = 1 (Onset = staggered roll)"]
    Multi -->|"Split / Expressive Async (e.g. Bass then Melody)"| InitSplit["Set N = note count, i = 1 (Onset = custom offset)"]

    InitSingle --> ToLoop(["Enter Per-Note Loop for Note 1"])
    InitBlock --> ToLoop
    InitRoll --> ToLoop
    InitSplit --> ToLoop
```

---

## Sub-Flow C: The Per-Note Loop (`Note 1`, `Note 2`, ... `Note N`)

> Source: [`diagrams/subflow-c-per-note.mmd`](./diagrams/subflow-c-per-note.mmd)

```mermaid
flowchart TD
    C0(["Configure Note i (Note 1..Note N, max 5 per hand)"])

    C0 --> PitchLetter{"SEED: Which pitch letter is Note i?"}
    PitchLetter -->|"A, B, C, D, E, F, or G"| Acc{"Accidental?"}
    Acc -->|"Follow Key Sig / Active Measure Accidental"| Oct
    Acc -->|"Override: Natural, Sharp, Flat, Double-Sharp, Double-Flat"| Oct
    Oct{"Which Octave (88-key range)?"} -->|"0 (A0-B0), 1-7 (C1-B7), or 8 (C8)"| Collision{"Is this exact key already held down?"}
    Collision -->|"Yes: Tied Note"| TieKeep["Do not re-strike: extend hold duration"]
    Collision -->|"Yes: Re-articulate"| Retake["Release briefly & re-strike (same or swapped finger)"]
    Collision -->|"No: Free Key"| ReadyStrike["Normal key strike"]

    TieKeep --> DurBase
    Retake --> DurBase
    ReadyStrike --> DurBase

    DurBase{"SEED: Base Duration of Note i?"}
    DurBase -->|"Breve, Whole, Half, Quarter, 8th, 16th, 32nd, or 64th"| DurMod{"Duration Modifiers?"}
    DurMod -->|"Plain (1x), Dotted (1.5x), or Double-Dotted (1.75x)"| RhythmFeel{"Subdivision / Feel?"}
    RhythmFeel -->|"Straight, Swung, or Tuplet (Triplet, Quintuplet, etc.)"| SpecialDur{"Tied to next note or Fermata?"}
    SpecialDur -->|"None / Tied forward / Fermata hold"| Orn

    Orn{"Any Ornament on Note i?"}
    Orn -->|"None"| Hand
    Orn -->|"Grace Note, Trill, Mordent, Turn, Glissando, Tremolo"| PlanOrn["Schedule ornament sub-notes & timing"] --> Hand

    Hand{"Assigned Hand (LH or RH): Crossing Needed?"}
    Hand -->|"No / LH over RH / RH over LH"| Finger{"Which Free Finger (looking ahead to next note)?"}
    Finger -->|"1 (Thumb), 2, 3, 4, or 5 (Pinky) + Thumb-under / Shift"| Artic

    Artic{"Articulation / Release Style?"}
    Artic -->|"Legato / Slurred (connect smoothly)"| Dyn
    Artic -->|"Non-legato / Portato (slight gap)"| Dyn
    Artic -->|"Staccato / Staccatissimo (short release)"| Dyn
    Artic -->|"Tenuto / Accent / Marcato (weight or punch)"| Dyn

    Dyn{"Dynamic Level & Envelope?"}
    Dyn -->|"ppp, pp, p, mp, mf, f, ff, or fff"| DynChange{"Steady, Crescendo, Decrescendo, or Sudden (sfz/fp)?"}
    DynChange --> Voice{"Voicing (if more than 1 note)?"}
    Voice -->|"Melody (louder) / Inner Voice (softer) / Equal"| NextCheck

    NextCheck{"More notes left in this event?"}
    NextCheck -->|"Yes: Move to Note i+1"| C0
    NextCheck -->|"No: All N notes configured"| ToSpan(["Proceed to Hand-Span Check"])
```

---

## Hand-Span Adaptation Gate

> Source: [`diagrams/hand-span-adaptation.mmd`](./diagrams/hand-span-adaptation.mmd)

```mermaid
flowchart TD
    Notes(["Target Notes Assigned to Left Hand & Right Hand"]) --> Fit{"Can each hand reach all its notes within ~1-octave span?"}

    Fit -->|"Yes"| Assign["Proceed with Block Chord Fingerings"]

    Fit -->|"No: Slightly beyond one hand's span"| Share{"Can the other hand steal a note?"}
    Share -->|"Yes (other hand has free finger & reach)"| Rebalance["Redistribute note to other hand"] --> Assign
    Share -->|"No"| Roll["Roll / Arpeggiate the chord quickly"]

    Fit -->|"No: Spread across 3+ distant registers"| PedalCatch{"Can Sustain or Sostenuto Pedal catch the bass before jumping?"}
    PedalCatch -->|"Yes"| SplitJump["Strike bass + catch with pedal, then jump hand to upper notes"]
    PedalCatch -->|"No"| Omit["Re-voice or omit a non-essential note (e.g. doubled octave)"]

    Assign --> Done(["Proceed to Feet & Pedaling"])
    Roll --> Done
    SplitJump --> Done
    Omit --> Done
```

---

## Sub-Flow D: Pedaling, Ear Check & Polyphonic Hold/Release Engine

> Source: [`diagrams/subflow-d-pedals-polyphony.mmd`](./diagrams/subflow-d-pedals-polyphony.mmd)

```mermaid
flowchart TD
    D0(["All Notes Configured & Reachable"]) --> PDamper{"Right Foot: Sustain (Damper) Pedal?"}
    PDamper -->|"Up (Dry) / Down (Full) / Half-Pedal / Syncopated Re-Pedal"| PLeft{"Left Foot: Soft (Una Corda) or Sostenuto Pedal?"}
    PLeft -->|"Up (Normal) / Una Corda (Muted) / Sostenuto (Catch Held Bass)"| Strike["Strike Keys (Applying Onset Timing, Velocity, Fingering & Ornaments)"]

    Strike --> EarCheck{"Human Ear Check: Did I hit the right keys & timing?"}
    EarCheck -->|"Yes"| Register
    EarCheck -->|"No (Mistake!)"| PlayMode{"Performing Live or Practicing?"}
    PlayMode -->|"Performing Live"| KeepTempo["Ignore mistake, stay in tempo, keep moving"] --> Register
    PlayMode -->|"Practicing"| FixSpot["Stop, reset hand position, slow down & retry phrase"] --> RetryOut(["Return to Event Start"])

    Register["Add Struck Notes to Active Held-Fingers List (each with exact duration & release style)"]
    Register --> TempoMod{"Any Active Tempo Expression?"}
    TempoMod -->|"Steady BPM / Accelerando / Ritardando / Rubato / Fermata / Caesura"| StepTime["Advance Time to Next Event or Earliest Finger Release"]

    StepTime --> CheckActive{"Check Every Currently Held Finger: Reached Release Point?"}
    CheckActive -->|"Yes and NOT Tied"| DoRelease["Lift Finger off Key (Finger is now free; pedal may still sustain sound)"]
    CheckActive -->|"Yes and TIED"| HoldTie["Keep Finger Down (Awaiting tied continuation)"]
    CheckActive -->|"No (Longer duration still active)"| KeepHold["Keep Finger Down (Polyphony continues)"]

    DoRelease --> EventNow
    HoldTie --> EventNow
    KeepHold --> EventNow

    EventNow{"Does a New Note, Chord, or Rest Start at This Exact Instant?"}
    EventNow -->|"No (Only a finger release occurred)"| TempoMod
    EventNow -->|"Yes"| ToNav(["Proceed to Completion & Next-Event Navigation"])
```

---

## Sub-Flow E: Navigation, Form & Ending

> Source: [`diagrams/subflow-e-navigation-ending.mmd`](./diagrams/subflow-e-navigation-ending.mmd)

```mermaid
flowchart TD
    E0(["Ready for Next Musical Event"]) --> QDone{"SEED: Is this song done? (At Final Bar or Fine on final pass?)"}

    QDone -->|"No"| Form{"Any Structural Navigation Marker Here?"}
    Form -->|"None (Standard Progression)"| Seq["Move to Next Beat / Next Measure"]
    Form -->|"End Repeat Sign"| RepCheck{"Already taken this repeat?"}
    RepCheck -->|"No"| JumpRep["Jump back to Start Repeat or Beginning"]
    RepCheck -->|"Yes"| Seq
    Form -->|"Volta Bracket (1st, 2nd, nth Ending)"| TakeVolta["Follow bracket matching current pass"]
    Form -->|"D.C. (Da Capo)"| JumpDC["Jump to Measure 1 (mark final pass)"]
    Form -->|"D.S. (Dal Segno)"| JumpDS["Jump to Segno Sign (mark final pass)"]
    Form -->|"To Coda (on final pass)"| JumpCoda["Jump forward to Coda Section"]

    Seq --> Boundary
    JumpRep --> Boundary
    TakeVolta --> Boundary
    JumpDC --> Boundary
    JumpDS --> Boundary
    JumpCoda --> Boundary

    Boundary{"Crossed a Measure Barline?"}
    Boundary -->|"Yes"| ResetAcc["Reset Temporary Measure Accidentals"] --> GlobalChg
    Boundary -->|"No"| GlobalChg

    GlobalChg{"Any Mid-Song Global Change Here?"}
    GlobalChg -->|"None"| QNext
    GlobalChg -->|"Key / Time / Tempo / Clef Change"| ApplyChg["Update Active Key, Meter, BPM, or Clef"] --> QNext

    QNext["SEED: What note or notes should I play next?"] --> BackToB(["Loop Back to Sub-Flow B (Note Count / Rest)"])

    QDone -->|"Yes"| FinalHold{"Final Note(s) Ending Style?"}
    FinalHold -->|"Hold for written value / Fermata / Let ring (Morendo)"| EndKeys["Release All Remaining Fingers"]
    FinalHold -->|"Abrupt Cutoff (Secco)"| EndKeys
    EndKeys --> EndPedal{"Sustain / Sostenuto Pedal Down?"}
    EndPedal -->|"Yes"| LiftPedals["Lift Feet from Pedals (Gradual fade or clean damp)"] --> Finished(["Song Complete"])
    EndPedal -->|"No"| Finished
```
