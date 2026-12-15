"""Tests for BIO/BIOES sequence validation, character-span validation, and imbalance detection."""

from __future__ import annotations

from bio_tag_validator.parsers import parse_conll, parse_span_jsonl
from bio_tag_validator.validator import validate_conll, validate_spans


def test_validate_conll_bio_clean_corpus() -> None:
    text = (
        "Jane B-PER\nDoe I-PER\nworks O\nat O\nAcme B-ORG\nLabs I-ORG\nin O\nBerlin B-LOC\n.\n"
    ).replace(".\n", ". O\n")
    sents, diags = parse_conll(text)
    report = validate_conll(sents, scheme="bio", parse_diagnostics=diags, min_label_count=1)
    assert report.valid is True
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.stats.entity_counts == {"LOC": 1, "ORG": 1, "PER": 1}


def test_validate_conll_catches_illegal_bio_transitions() -> None:
    text = (
        "Smith I-PER\n"  # START_WITH_I
        "visited O\n"
        "London I-LOC\n"  # ILLEGAL_O_TO_I
        "for O\n"
        "Acme B-ORG\n"
        "Berlin I-LOC\n"  # TYPE_MISMATCH_I
    )
    sents, diags = parse_conll(text)
    report = validate_conll(sents, scheme="bio", parse_diagnostics=diags, min_label_count=1)
    codes = [d.code for d in report.diagnostics if d.severity == "error"]
    assert report.valid is False
    assert "START_WITH_I" in codes
    assert "ILLEGAL_O_TO_I" in codes
    assert "TYPE_MISMATCH_I" in codes


def test_validate_conll_catches_malformed_bioes_sequences() -> None:
    text = (
        "Alice B-PER\n"  # unclosed before O
        "works O\n"
        "London E-LOC\n"  # ILLEGAL_O_TO_E
        "Google S-ORG\n"
        "Cloud I-ORG\n"  # ILLEGAL_AFTER_CLOSED_ENTITY (and unclosed before B-ORG)
        "Open B-ORG\n"
        "Paris E-LOC\n"  # TYPE_MISMATCH_E
        "New B-LOC\n"  # unclosed at end of sentence
    )
    sents, diags = parse_conll(text)
    report = validate_conll(sents, scheme="bioes", parse_diagnostics=diags, min_label_count=1)
    codes = [d.code for d in report.diagnostics if d.severity == "error"]
    assert report.valid is False
    assert "UNCLOSED_BIOES_ENTITY" in codes
    assert "ILLEGAL_O_TO_E" in codes
    assert "ILLEGAL_AFTER_CLOSED_ENTITY" in codes
    assert "TYPE_MISMATCH_E" in codes


def test_validate_conll_rejects_bioes_tags_under_bio_scheme_and_unknown_labels() -> None:
    text = "Berlin S-LOC\nAcme B-FOO\nBad BADTAG\n"
    sents, _ = parse_conll(text)
    report = validate_conll(
        sents,
        scheme="bio",
        allow_labels=["PER", "ORG", "LOC"],
        min_label_count=1,
    )
    codes = {d.code for d in report.diagnostics if d.severity == "error"}
    assert "UNEXPECTED_BIOES_TAG" in codes
    assert "UNKNOWN_LABEL" in codes
    assert "INVALID_TAG_FORMAT" in codes


def test_validate_conll_detects_label_imbalance_and_rare_labels() -> None:
    lines: list[str] = []
    for i in range(12):
        lines.append(f"Person{i} B-PER\nworks O\n")
    lines.append("RareCorp B-ORG\n")
    sents, _ = parse_conll("\n".join(lines))
    report = validate_conll(sents, scheme="bio", imbalance_threshold=5.0, min_label_count=3)
    assert report.valid is True
    warn_codes = {d.code for d in report.diagnostics if d.severity == "warning"}
    assert "LABEL_IMBALANCE" in warn_codes
    assert "RARE_LABEL" in warn_codes
    assert report.stats.imbalance_ratio == 12.0
    assert report.stats.rare_labels == ["ORG"]


def test_validate_conll_warns_on_zero_entity_corpus() -> None:
    sents, _ = parse_conll("Just O\nplain O\ntext O\n")
    report = validate_conll(sents, scheme="bio")
    assert report.valid is True
    assert any(d.code == "NO_ENTITIES" for d in report.diagnostics)


def test_validate_spans_clean_jsonl() -> None:
    text = (
        '{"text": "Marie Curie worked in Paris.", '
        '"spans": [{"start": 0, "end": 11, "label": "PER"}, '
        '{"start": 22, "end": 27, "label": "LOC"}]}\n'
    )
    docs, diags = parse_span_jsonl(text)
    report = validate_spans(docs, parse_diagnostics=diags, min_label_count=1)
    assert report.valid is True
    assert report.error_count == 0
    assert report.stats.entity_counts == {"LOC": 1, "PER": 1}


def test_validate_spans_catches_geometry_overlap_and_duplicates() -> None:
    text = (
        '{"text": "New York City is huge.", "spans": ['
        '{"start": 0, "end": 8, "label": "LOC"}, '
        '{"start": 0, "end": 8, "label": "LOC"}, '
        '{"start": 4, "end": 13, "label": "LOC"}, '
        '{"start": 14, "end": 14, "label": "MISC"}, '
        '{"start": 10, "end": 5, "label": "ORG"}, '
        '{"start": 0, "end": 99, "label": "PER"}'
        "]}\n"
    )
    docs, diags = parse_span_jsonl(text)
    report = validate_spans(docs, parse_diagnostics=diags, min_label_count=1)
    codes = {d.code for d in report.diagnostics if d.severity == "error"}
    assert report.valid is False
    assert "DUPLICATE_SPAN" in codes
    assert "OVERLAPPING_SPAN" in codes
    assert "ZERO_LENGTH_SPAN" in codes
    assert "NEGATIVE_LENGTH_SPAN" in codes
    assert "OUT_OF_BOUNDS_SPAN" in codes


def test_validate_spans_catches_whitespace_and_mid_word_alignment_drift() -> None:
    text = (
        '{"text": "Alice visited New York yesterday.", "spans": ['
        '{"start": 0, "end": 6, "label": "PER"}, '
        '{"start": 13, "end": 17, "label": "LOC"}, '
        '{"start": 19, "end": 22, "label": "LOC"}, '
        '{"start": 23, "end": 29, "label": "MISC"}'
        "]}\n"
    )
    # (0, 6) = "Alice " -> TRAILING_WHITESPACE_SPAN
    # (13, 17) = " New" -> LEADING_WHITESPACE_SPAN
    # (19, 22) = "ork" inside "York" -> MID_WORD_BOUNDARY_START
    # (23, 29) = "yester" inside "yesterday" -> MID_WORD_BOUNDARY_END
    docs, _ = parse_span_jsonl(text)
    report = validate_spans(docs, min_label_count=1)
    codes = {d.code for d in report.diagnostics if d.severity == "error"}
    assert "TRAILING_WHITESPACE_SPAN" in codes
    assert "LEADING_WHITESPACE_SPAN" in codes
    assert "MID_WORD_BOUNDARY_START" in codes
    assert "MID_WORD_BOUNDARY_END" in codes


def test_validate_spans_catches_whitespace_only_and_token_drift() -> None:
    text = (
        '{"text": "U.S.   policy", "spans": ['
        '{"start": 4, "end": 7, "label": "MISC"}, '
        '{"start": 0, "end": 3, "label": "LOC"}'
        "]}\n"
    )
    docs, _ = parse_span_jsonl(text)
    # Under whitespace tokenizer, "U.S." is one token (0, 4), so (0, 3) ("U.S") drifts.
    report = validate_spans(docs, tokenizer="whitespace", min_label_count=1)
    codes = {d.code for d in report.diagnostics if d.severity == "error"}
    assert "WHITESPACE_ONLY_SPAN" in codes
    assert "TOKEN_ALIGNMENT_DRIFT" in codes
