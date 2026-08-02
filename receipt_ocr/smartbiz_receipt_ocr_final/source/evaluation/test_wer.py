"""
test_wer.py — verify the WER/CER implementation against hand-computed cases.

The metric is only comparable to published figures if it uses the same
convention, so each case below states its expected S/D/I decomposition
explicitly rather than just asserting a number.

If `jiwer` happens to be installed, every case is additionally cross-checked
against it. It is not a dependency.

Run: python tests/test_wer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.ocr_error_rate import (  # noqa: E402
    char_error_rate,
    levenshtein_counts,
    word_error_rate,
)


def test_identical_is_zero():
    assert word_error_rate("hello world", "hello world") == 0.0
    assert char_error_rate("hello", "hello") == 0.0


def test_single_substitution():
    # ref 3 words, 1 substitution -> 1/3
    assert abs(word_error_rate("a b c", "a x c") - 1 / 3) < 1e-9
    assert levenshtein_counts("a b c".split(), "a x c".split()) == (1, 0, 0)


def test_single_deletion():
    # ref 3 words, hyp dropped one -> 1/3
    assert abs(word_error_rate("a b c", "a c") - 1 / 3) < 1e-9
    assert levenshtein_counts("a b c".split(), "a c".split()) == (0, 1, 0)


def test_single_insertion():
    # ref 3 words, hyp added one -> 1/3
    assert abs(word_error_rate("a b c", "a b x c") - 1 / 3) < 1e-9
    assert levenshtein_counts("a b c".split(), "a b x c".split()) == (0, 0, 1)


def test_combined_sdi():
    """Total edit count is what WER depends on, not the S/D/I split.

    ref "the quick brown fox" -> hyp "the quikc fox jumps" has TWO equally
    optimal alignments at distance 3: three substitutions, or
    substitution + deletion + insertion. Both give WER = 3/4. Asserting one
    particular decomposition would be asserting a tie-break, not a property,
    so this checks the invariant that actually matters.
    """
    ref = "the quick brown fox"
    hyp = "the quikc fox jumps"
    s, d, i = levenshtein_counts(ref.split(), hyp.split())
    assert s + d + i == 3, (s, d, i)
    assert abs(word_error_rate(ref, hyp) - 3 / 4) < 1e-9


def test_wer_can_exceed_one():
    """Insertions are unbounded, so WER > 1 is correct, not a bug."""
    assert word_error_rate("a", "a b c d e") == 4.0


def test_empty_reference():
    # No reference tokens: any hypothesis is pure insertion -> inf by convention
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "a b") == float("inf")


def test_empty_hypothesis_is_total_loss():
    assert word_error_rate("a b c", "") == 1.0


def test_cer_counts_characters_not_words():
    # "cat" -> "car": one character substitution over 3 chars
    assert abs(char_error_rate("cat", "car") - 1 / 3) < 1e-9
    # same pair as words: one whole-word substitution over 1 word
    assert word_error_rate("cat", "car") == 1.0


def test_cer_collapses_whitespace():
    assert char_error_rate("a  b", "a b") == 0.0


def test_receipt_like_case():
    """Realistic OCR noise: separator misread and a dropped token."""
    # ref is 6 words; hyp misreads the separator in "50.000" (S) and drops the
    # trailing "CHANGE 50.000" (2xD) -> 3 edits over 6 reference words.
    ref = "TOTAL 50.000 CASH 100.000 CHANGE 50.000"
    hyp = "TOTAL 50,000 CASH 100.000"
    assert len(ref.split()) == 6
    s, d, i = levenshtein_counts(ref.split(), hyp.split())
    assert (s, d, i) == (1, 2, 0), (s, d, i)
    assert abs(word_error_rate(ref, hyp) - 3 / 6) < 1e-9


def test_cross_check_against_jiwer_if_available():
    """Cross-validate the convention against the reference implementation."""
    try:
        import jiwer  # type: ignore[reportMissingImports]  # optional cross-check dep, guarded below
    except ImportError:
        print("       (jiwer not installed - cross-check skipped)")
        return
    cases = [
        ("the quick brown fox", "the quikc fox jumps"),
        ("a b c", "a x c"),
        ("TOTAL 50.000 CASH", "TOTAL 50,000"),
        ("hello world", "hello world"),
    ]
    for ref, hyp in cases:
        assert abs(word_error_rate(ref, hyp) - jiwer.wer(ref, hyp)) < 1e-9, (ref, hyp)
        assert abs(char_error_rate(ref, hyp) - jiwer.cer(ref, hyp)) < 1e-9, (ref, hyp)
    print("       (cross-checked against jiwer on 4 cases)")


def _main() -> int:
    tests = [(n, o) for n, o in sorted(globals().items())
             if n.startswith("test_") and callable(o)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
