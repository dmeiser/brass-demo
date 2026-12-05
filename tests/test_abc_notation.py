"""Comprehensive unit tests for standard ABC 2.1 notation encoding."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from piano_demo.abc_notation import (
    duration_beats_to_abc_units,
    format_abc_event,
    format_candidate_abc_snippet,
    key_signature_to_abc,
    note_name_to_abc,
    render_abc_score,
)
from piano_demo.models import MIDI_MAX, MIDI_MIN, midi_to_note_name

_TOKEN_DURATION_RE = re.compile(
    r"^(?:~)?(?:\[(?P<chord>[^\]]+)\](?P<cdur>\d*)|(?:\^{0,2}|_{0,2}|=?)[A-Ga-gz][,']*(?P<ndur>\d*))-?$"
)
_INNER_NOTE_RE = re.compile(r"(?:\^{0,2}|_{0,2}|=?)[A-Ga-g][,']*(\d*)")


def _abc_lane_duration(lane: str) -> int:
    """Compute total L:1/16 duration units of a single ABC voice lane."""
    total = 0
    for token in lane.strip().split():
        match = _TOKEN_DURATION_RE.match(token)
        if not match:
            raise AssertionError(f"Unrecognized ABC token: {token!r} in lane {lane!r}")
        if match.group("chord") is not None:
            cdur = match.group("cdur")
            if cdur:
                total += int(cdur)
            else:
                # Per ABC 2.1, chord without outer suffix takes first note's duration
                inner = _INNER_NOTE_RE.findall(match.group("chord"))
                if not inner:
                    raise AssertionError(f"Empty chord in token: {token!r}")
                total += int(inner[0]) if inner[0] else 1
        else:
            ndur = match.group("ndur")
            total += int(ndur) if ndur else 1
    return total


def _make_tick(
    measure: int,
    tick_in_measure: int,
    lh_notes: list[dict] | None = None,
    rh_notes: list[dict] | None = None,
    lh_held: bool = False,
    rh_held: bool = False,
) -> dict:
    beat = 1.0 + (tick_in_measure // 4) + (tick_in_measure % 4) * 0.25
    return {
        "measure": measure,
        "beat": beat,
        "subdivision_index": tick_in_measure % 4,
        "lh_notes": lh_notes or [],
        "rh_notes": rh_notes or [],
        "lh_held": lh_held,
        "rh_held": rh_held,
    }


class TestAbcNotation(unittest.TestCase):
    def test_key_signature_to_abc_all_24_keys(self) -> None:
        expected = {
            "C major": "C",
            "G major": "G",
            "D major": "D",
            "A major": "A",
            "E major": "E",
            "B major": "B",
            "F# major": "F#",
            "Db major": "Db",
            "Ab major": "Ab",
            "Eb major": "Eb",
            "Bb major": "Bb",
            "F major": "F",
            "A minor": "Am",
            "E minor": "Em",
            "B minor": "Bm",
            "F# minor": "F#m",
            "C# minor": "C#m",
            "G# minor": "G#m",
            "Eb minor": "Ebm",
            "Bb minor": "Bbm",
            "F minor": "Fm",
            "C minor": "Cm",
            "G minor": "Gm",
            "D minor": "Dm",
        }
        self.assertEqual(len(expected), 24)
        for key_name, abc_key in expected.items():
            with self.subTest(key=key_name):
                self.assertEqual(key_signature_to_abc(key_name), abc_key)

        # Enharmonics, Unicode accidentals, and fallback
        self.assertEqual(key_signature_to_abc("Gb major"), "Gb")
        self.assertEqual(key_signature_to_abc("F♯ minor"), "F#m")
        self.assertEqual(key_signature_to_abc("B♭ major"), "Bb")
        self.assertEqual(key_signature_to_abc(""), "C")

    def test_note_name_to_abc_octaves_a0_to_c8(self) -> None:
        self.assertEqual(note_name_to_abc("A0"), "A,,,,")
        self.assertEqual(note_name_to_abc("B0"), "B,,,,")
        self.assertEqual(note_name_to_abc("C1"), "C,,,")
        self.assertEqual(note_name_to_abc("C2"), "C,,")
        self.assertEqual(note_name_to_abc("C3"), "C,")
        self.assertEqual(note_name_to_abc("C4"), "C")
        self.assertEqual(note_name_to_abc("B4"), "B")
        self.assertEqual(note_name_to_abc("C5"), "c")
        self.assertEqual(note_name_to_abc("B5"), "b")
        self.assertEqual(note_name_to_abc("C6"), "c'")
        self.assertEqual(note_name_to_abc("C7"), "c''")
        self.assertEqual(note_name_to_abc("C8"), "c'''")

        # All 88 piano keys produce distinct ABC pitches
        pitches = {note_name_to_abc(midi_to_note_name(m), "C major") for m in range(MIDI_MIN, MIDI_MAX + 1)}
        self.assertEqual(len(pitches), 88)

    def test_note_name_to_abc_key_signature_accidentals(self) -> None:
        # Diatonic matching omits accidental
        self.assertEqual(note_name_to_abc("F#4", "G major"), "F")
        self.assertEqual(note_name_to_abc("Bb3", "F major"), "B,")
        self.assertEqual(note_name_to_abc("E#4", "F# major"), "E")
        self.assertEqual(note_name_to_abc("Cb4", "Eb minor"), "C")
        self.assertEqual(note_name_to_abc("G#5", "A major"), "g")
        self.assertEqual(note_name_to_abc("Db5", "Db major"), "d")

        # Non-diatonic alterations emit explicit ^ / _ / =
        self.assertEqual(note_name_to_abc("F4", "G major"), "=F")
        self.assertEqual(note_name_to_abc("B3", "F major"), "=B,")
        self.assertEqual(note_name_to_abc("F#4", "C major"), "^F")
        self.assertEqual(note_name_to_abc("Bb4", "C major"), "_B")
        self.assertEqual(note_name_to_abc("C5", "A major"), "=c")
        self.assertEqual(note_name_to_abc("E4", "Eb minor"), "=E")
        self.assertEqual(note_name_to_abc("F##4", "C major"), "^^F")
        self.assertEqual(note_name_to_abc("Bbb4", "C major"), "__B")

        # Verify all 24 keys' tonic triads omit accidentals
        tonic_checks = [
            ("G major", ["G4", "B4", "D5"]),
            ("D major", ["D4", "F#4", "A4"]),
            ("A major", ["A4", "C#5", "E5"]),
            ("E major", ["E4", "G#4", "B4"]),
            ("B major", ["B4", "D#5", "F#5"]),
            ("F# major", ["F#4", "A#4", "C#5"]),
            ("Db major", ["Db4", "F4", "Ab4"]),
            ("Ab major", ["Ab4", "C5", "Eb5"]),
            ("Eb major", ["Eb4", "G4", "Bb4"]),
            ("Bb major", ["Bb3", "D4", "F4"]),
            ("F major", ["F4", "A4", "C5"]),
            ("A minor", ["A4", "C5", "E5"]),
            ("E minor", ["E4", "G4", "B4"]),
            ("B minor", ["B4", "D5", "F#5"]),
            ("F# minor", ["F#4", "A4", "C#5"]),
            ("C# minor", ["C#4", "E4", "G#4"]),
            ("G# minor", ["G#4", "B4", "D#5"]),
            ("Eb minor", ["Eb4", "Gb4", "Bb4"]),
            ("Bb minor", ["Bb3", "Db4", "F4"]),
            ("F minor", ["F4", "Ab4", "C5"]),
            ("C minor", ["C4", "Eb4", "G4"]),
            ("G minor", ["G4", "Bb4", "D5"]),
            ("D minor", ["D4", "F4", "A4"]),
        ]
        for key_sig, triad in tonic_checks:
            for pitch in triad:
                abc = note_name_to_abc(pitch, key_sig)
                self.assertFalse(
                    abc.startswith(("^", "_", "=")),
                    f"Expected diatonic {pitch} in {key_sig} to omit accidental, got {abc!r}",
                )

    def test_duration_beats_to_abc_units(self) -> None:
        self.assertEqual(duration_beats_to_abc_units(0.25), 1)
        self.assertEqual(duration_beats_to_abc_units(0.5), 2)
        self.assertEqual(duration_beats_to_abc_units(0.75), 3)
        self.assertEqual(duration_beats_to_abc_units(1.0), 4)
        self.assertEqual(duration_beats_to_abc_units(2.0), 8)
        self.assertEqual(duration_beats_to_abc_units(4.0), 16)
        self.assertEqual(duration_beats_to_abc_units(0.05), 1)
        self.assertEqual(duration_beats_to_abc_units(-1.0), 1)

    def test_format_abc_event_rests_single_chords_and_polyphony(self) -> None:
        # Rests
        self.assertEqual(format_abc_event([]), "z")
        self.assertEqual(format_abc_event([], rest_units=4), "z4")
        self.assertEqual(format_abc_event([], rest_units=0), "z")

        # Single notes
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 0.25}]), "C")
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 0.5}]), "C2")
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 1.0}]), "C4")

        # Unsorted chord notes sorted ascending by pitch
        chord = [
            {"note_name": "G4", "duration_beats": 1.0},
            {"note_name": "C4", "duration_beats": 1.0},
            {"note_name": "E4", "duration_beats": 1.0},
        ]
        self.assertEqual(format_abc_event(chord), "[CEG]4")

        # 16th-note chord omits trailing 1
        chord_16th = [
            {"note_name": "G4", "duration_beats": 0.25},
            {"note_name": "C4", "duration_beats": 0.25},
        ]
        self.assertEqual(format_abc_event(chord_16th), "[CG]")

        # Mixed durations (independent finger polyphony)
        mixed = [
            {"note_name": "G4", "duration_beats": 0.5},
            {"note_name": "C4", "duration_beats": 2.0},
            {"note_name": "E4", "duration_beats": 1.0},
        ]
        self.assertEqual(format_abc_event(mixed), "[C8E4G2]")

        # Rolled chord vs clean chord
        rolled = [
            {"note_name": "C4", "duration_beats": 1.0, "articulation": "legato+rolled"},
            {"note_name": "E4", "duration_beats": 1.0, "articulation": "legato+rolled"},
            {"note_name": "G4", "duration_beats": 1.0, "articulation": "legato+rolled"},
        ]
        self.assertEqual(format_abc_event(rolled), "~[CEG]4")

        # Raw MIDI input spelled according to key signature
        self.assertEqual(
            format_abc_event([{"midi": 70, "duration_beats": 1.0}], key_signature="F major"),
            "B4",
        )
        self.assertEqual(
            format_abc_event([{"midi": 66, "duration_beats": 0.5}], key_signature="G major"),
            "F2",
        )

    def test_format_candidate_abc_snippet(self) -> None:
        snippet = format_candidate_abc_snippet(
            v1_notes=[
                {"note_name": "C4", "duration_beats": 1.0},
                {"note_name": "E4", "duration_beats": 1.0},
                {"note_name": "G4", "duration_beats": 1.0},
            ],
            v2_notes=[
                {"note_name": "C2", "duration_beats": 2.0},
                {"note_name": "G2", "duration_beats": 2.0},
            ],
            key_signature="C major",
            pedals={"sustain": True, "soft": False},
        )
        self.assertEqual(snippet, "V:1: [CEG]4 | V:2: [C,,G,,]8 | Ped.")

        no_ped = format_candidate_abc_snippet(
            v1_notes=[{"note_name": "D4", "duration_beats": 0.5}],
            v2_notes=[],
            pedals={"sustain": False, "soft": False},
        )
        self.assertEqual(no_ped, "V:1: D2 | V:2: z")

        # Optional rh_notes/lh_notes fallback aliases still work
        alias_snippet = format_candidate_abc_snippet(
            lh_notes=[{"note_name": "C3", "duration_beats": 1.0}],
            rh_notes=[{"note_name": "E4", "duration_beats": 1.0}],
            pedals={"sustain": False, "soft": True},
        )
        self.assertEqual(alias_snippet, "V:1: E4 | V:2: C,4 | una corda")

    def test_render_abc_score_empty_and_headers(self) -> None:
        header = {
            "key_signature": "G major",
            "time_signature": "3/4",
            "bpm": 120,
            "v1_clef": "Treble",
            "v2_clef": "Bass",
            "musical_style": "classical_lyrical",
        }
        empty = render_abc_score(header, [])
        self.assertEqual(empty["total_ticks"], 0)
        self.assertEqual(empty["included_ticks"], 0)
        self.assertEqual(empty["total_beats"], 0)
        self.assertFalse(empty["truncated"])
        self.assertIn("X:1", empty["abc"])
        self.assertIn("M:3/4", empty["abc"])
        self.assertIn("L:1/16", empty["abc"])
        self.assertIn("Q:1/4=120", empty["abc"])
        self.assertIn("K:G", empty["abc"])
        self.assertIn('V:1 clef=treble name="V1"', empty["abc"])
        self.assertIn('V:2 clef=bass name="V2"', empty["abc"])

        # Fallback rh_clef / lh_clef in header
        fallback_clef = render_abc_score(
            {"key_signature": "C major", "rh_clef": "Bass", "lh_clef": "Treble"}, []
        )
        self.assertIn('V:1 clef=bass name="V1"', fallback_clef["abc"])
        self.assertIn('V:2 clef=treble name="V2"', fallback_clef["abc"])

        # bpm == 0 omits Q:
        no_bpm = render_abc_score({"key_signature": "C major", "bpm": 0}, [])
        self.assertNotIn("Q:", no_bpm["abc"])

    def test_render_abc_score_barlines_rest_coalescing_and_polyphony(self) -> None:
        # 2 measures of 4/4 (32 ticks)
        ticks: list[dict] = []
        for m in (1, 2):
            for t in range(16):
                lh: list[dict] = []
                rh: list[dict] = []
                if m == 1:
                    # LH holds C2 for entire bar (16 units), while thumb strikes G3 at t=4, A3 at t=8, G3 at t=12!
                    if t == 0:
                        lh = [{"note_name": "C2", "duration_beats": 4.0}]
                    elif t in (4, 12):
                        lh = [{"note_name": "G3", "duration_beats": 1.0}]
                    elif t == 8:
                        lh = [{"note_name": "A3", "duration_beats": 1.0}]

                    # RH plays quarter C4 at t=0, rests t=4..7 (coalesced z4), 8th F#4 at t=8, 8th F4 at t=10, quarter G4 at t=12
                    if t == 0:
                        rh = [{"note_name": "C4", "duration_beats": 1.0}]
                    elif t == 8:
                        rh = [{"note_name": "F#4", "duration_beats": 0.5}]
                    elif t == 10:
                        rh = [{"note_name": "F4", "duration_beats": 0.5}]
                    elif t == 12:
                        rh = [{"note_name": "G4", "duration_beats": 1.0}]
                else:
                    # Measure 2: RH 1-tick rest at t=0, 16th E4 at t=1, 2-tick rest t=2..3, quarter C4 at t=4..7, half rest t=8..15
                    if t == 1:
                        rh = [{"note_name": "E4", "duration_beats": 0.25}]
                    elif t == 4:
                        rh = [{"note_name": "C4", "duration_beats": 1.0}]
                ticks.append(_make_tick(m, t, lh_notes=lh, rh_notes=rh))

        res = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 100},
            ticks,
        )
        self.assertFalse(res["truncated"])
        self.assertEqual(res["total_ticks"], 32)
        self.assertEqual(res["included_ticks"], 32)
        self.assertEqual(res["total_beats"], 8)

        abc = res["abc"]
        # No blank lines inside tune body
        self.assertNotIn("\n\n", abc)

        v1_line = next(line for line in abc.splitlines() if line.startswith("[V:1] "))
        v2_line = next(line for line in abc.splitlines() if line.startswith("[V:2] "))

        # Rest coalescing & bar accidental cancellation (^F2 followed by =F2)
        self.assertIn("C4 z4 ^F2 =F2 G4", v1_line)
        self.assertIn("z E z2 C4 z8", v1_line)

        # Mid-hold independent-finger overlay (&) in LH bar 1, full-bar rest z16 in LH bar 2
        self.assertIn("&", v2_line)
        self.assertIn("z16", v2_line)

        # Every bar and every overlay lane sums to exact 16 sixteenth units
        for voice_line in (v1_line, v2_line):
            bars = [b.strip() for b in voice_line[6:].split("|") if b.strip()]
            self.assertEqual(len(bars), 2)
            for bar in bars:
                for lane in bar.split("&"):
                    self.assertEqual(_abc_lane_duration(lane), 16)

    def test_render_abc_score_cross_barline_tie_and_pickup(self) -> None:
        # Measure 1: 4-tick pickup measure (1 beat) with a half note C4 (8 units -> 4 in pickup + 4 tied into bar 2)
        ticks = [
            _make_tick(1, 0, rh_notes=[{"note_name": "C4", "duration_beats": 2.0}]),
            _make_tick(1, 1, rh_held=True),
            _make_tick(1, 2, rh_held=True),
            _make_tick(1, 3, rh_held=True),
        ]
        # Measure 2: 16 ticks (4/4)
        for t in range(16):
            rh = [{"note_name": "D4", "duration_beats": 3.0}] if t == 4 else []
            ticks.append(_make_tick(2, t, rh_notes=rh, rh_held=(t < 4 or t > 4)))

        res = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 90},
            ticks,
        )
        v1_line = next(line for line in res["abc"].splitlines() if line.startswith("[V:1] "))
        bars = [b.strip() for b in v1_line[6:].split("|") if b.strip()]
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[0], "C4-")
        self.assertEqual(bars[1], "C4 D12")
        self.assertEqual(_abc_lane_duration(bars[0]), 4)
        self.assertEqual(_abc_lane_duration(bars[1]), 16)

    def test_render_abc_score_truncation_max_beats_and_max_chars(self) -> None:
        # 80 beats = 320 ticks (20 measures of 4/4)
        ticks: list[dict] = []
        for m in range(1, 21):
            for t in range(16):
                rh = (
                    [{"note_name": "C5" if m == 1 else "G4", "duration_beats": 1.0}]
                    if t % 4 == 0
                    else []
                )
                lh = (
                    [{"note_name": "C3", "duration_beats": 4.0}]
                    if t == 0
                    else []
                )
                ticks.append(_make_tick(m, t, lh_notes=lh, rh_notes=rh))

        # Test max_beats=64 (256 ticks): preserves opening 16 ticks + % ... + most recent 240 ticks
        res_beats = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 110},
            ticks,
            max_beats=64,
            max_chars=50000,
        )
        self.assertTrue(res_beats["truncated"])
        self.assertEqual(res_beats["total_ticks"], 320)
        self.assertEqual(res_beats["total_beats"], 80)
        self.assertEqual(res_beats["included_ticks"], 256)
        self.assertIn("% ... omitted 64 ticks (16 beats) ...", res_beats["abc"])
        # Opening anchor used C5 ("c4"), whereas tail uses G4 ("G4")
        self.assertIn("c4 c4 c4 c4", res_beats["abc"])

        # Test max_chars enforcement
        res_chars = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 110},
            ticks,
            max_beats=64,
            max_chars=500,
        )
        self.assertTrue(res_chars["truncated"])
        self.assertLessEqual(len(res_chars["abc"]), 500)
        self.assertGreater(res_chars["included_ticks"], 0)
        self.assertIn("% ... omitted", res_chars["abc"])

        # Pathologically small max_chars still never exceeds max_chars
        res_tiny = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 110},
            ticks,
            max_beats=64,
            max_chars=80,
        )
        self.assertTrue(res_tiny["truncated"])
        self.assertLessEqual(len(res_tiny["abc"]), 80)

    def test_render_abc_score_time_signatures_and_mixed_duration_chords(self) -> None:
        # 3/4 (12 ticks/bar) and 6/8 (12 ticks/bar) and 2/4 (8 ticks/bar)
        for ts, expected_len in (("2/4", 8), ("3/4", 12), ("6/8", 12)):
            with self.subTest(time_signature=ts):
                ticks = [_make_tick(1, t) for t in range(expected_len)]
                ticks[0]["rh_notes"] = [
                    {"note_name": "C4", "duration_beats": 1.0},
                    {"note_name": "E4", "duration_beats": 0.5},
                ]
                res = render_abc_score(
                    {"key_signature": "D major", "time_signature": ts, "bpm": 96},
                    ticks,
                )
                v1_line = next(l for l in res["abc"].splitlines() if l.startswith("[V:1] "))
                bar = v1_line[6:].split("|")[0].strip()
                self.assertIn("[=C4E2]", bar)
                self.assertEqual(_abc_lane_duration(bar), expected_len)

        # Mixed-duration chord where lowest note is shorter than upper held note
        ticks_asc = [_make_tick(1, t) for t in range(16)]
        ticks_asc[0]["rh_notes"] = [
            {"note_name": "C4", "duration_beats": 0.5},
            {"note_name": "E4", "duration_beats": 2.0},
        ]
        res_asc = render_abc_score({"key_signature": "C major"}, ticks_asc)
        v1_asc = next(l for l in res_asc["abc"].splitlines() if l.startswith("[V:1] "))
        bar_asc = v1_asc[6:].split("|")[0].strip()
        self.assertIn("&", bar_asc)
        for lane in bar_asc.split("&"):
            self.assertEqual(_abc_lane_duration(lane), 16)

    def test_render_abc_score_v1_v2_notes_and_dotted_durations(self) -> None:
        self.assertEqual(duration_beats_to_abc_units(1.5), 6)   # dotted_quarter
        self.assertEqual(duration_beats_to_abc_units(3.0), 12)  # dotted_half

        ticks = [
            {
                "measure": 1,
                "beat": 1.0 + (t // 4) + (t % 4) * 0.25,
                "subdivision_index": t % 4,
                "v1_notes": (
                    [{"note_name": "E4", "duration_beats": 1.5}]
                    if t == 0
                    else (
                        [{"note_name": "G4", "duration_beats": 2.5}]
                        if t == 6
                        else []
                    )
                ),
                "v2_notes": (
                    [{"note_name": "C3", "duration_beats": 3.0}]
                    if t == 0
                    else []
                ),
            }
            for t in range(16)
        ]
        res = render_abc_score(
            {"key_signature": "C major", "time_signature": "4/4", "bpm": 100, "v1_clef": "Treble", "v2_clef": "Bass"},
            ticks,
        )
        abc = res["abc"]
        self.assertIn('V:1 clef=treble name="V1"', abc)
        self.assertIn('V:2 clef=bass name="V2"', abc)
        v1_line = next(l for l in abc.splitlines() if l.startswith("[V:1] "))
        v2_line = next(l for l in abc.splitlines() if l.startswith("[V:2] "))
        self.assertIn("E6 G10", v1_line)
        self.assertIn("C,12 z4", v2_line)
        self.assertEqual(_abc_lane_duration(v1_line[6:].rstrip(" |")), 16)
        self.assertEqual(_abc_lane_duration(v2_line[6:].rstrip(" |")), 16)

    def test_render_abc_score_includes_brass_instrument_header(self) -> None:
        res = render_abc_score(
            {"instrument": "tuba", "key_signature": "C major", "time_signature": "4/4"},
            [],
        )
        self.assertIn("% Instrument: Tuba (E1-F4)", res["abc"])
        res_tpt = render_abc_score(
            {"instrument": "trumpet", "key_signature": "C major", "time_signature": "4/4"},
            [],
        )
        self.assertIn("% Instrument: Trumpet (E3-C6)", res_tpt["abc"])

        # 32nd-note and triplet ABC formatting
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 0.125}]), "C/2")
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 1.0 / 6.0}]), "C2/3")
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 1.0 / 3.0}]), "C4/3")
        self.assertEqual(format_abc_event([{"note_name": "C4", "duration_beats": 2.0 / 3.0}]), "C8/3")

    def test_main_headless_prints_and_exports_abc_score(self) -> None:
        import main as app_main
        from piano_demo.models import PianoStateSnapshot

        fake_abc = "X:1\nM:4/4\nL:1/16\nK:C\nV:1 clef=treble name=\"V1\"\nV:2 clef=bass name=\"V2\"\n[V:1] C4 |\n[V:2] C,,4 |"

        class _FakeEngine:
            def __init__(self, **kwargs: object) -> None:
                pass

            def run_sync(self, max_steps: int = 8) -> PianoStateSnapshot:
                return PianoStateSnapshot(status="stopped", measure=1)

            def get_abc_score(self) -> str:
                return fake_abc

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nested" / "score.abc"
            args = app_main.parse_args(
                ["--headless-steps", "4", "--export-abc", str(out_path)]
            )
            self.assertEqual(args.headless_steps, 4)
            self.assertEqual(args.export_abc, str(out_path))

            stdout_buf = io.StringIO()
            with (
                patch.object(app_main, "PianoDecisionEngine", _FakeEngine),
                patch.object(app_main, "load_config", return_value=object()),
                patch.object(app_main, "SystemOneDecisionClient", return_value=object()),
                patch.object(app_main, "PianoAudioSynth", return_value=object()),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = app_main.run_headless(
                    None, args.headless_steps, export_abc_path=args.export_abc
                )

            self.assertEqual(rc, 0)
            self.assertIn(f"--- ABC Score ---\n{fake_abc}", stdout_buf.getvalue())
            self.assertTrue(out_path.exists())
            self.assertEqual(out_path.read_text(encoding="utf-8").strip(), fake_abc)


if __name__ == "__main__":
    unittest.main()
