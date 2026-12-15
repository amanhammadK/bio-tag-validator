"""Tests for CoNLL and character-offset span JSONL parsers."""

from __future__ import annotations

from bio_tag_validator.parsers import (
    detect_format,
    detect_scheme,
    format_conll,
    format_span_jsonl,
    parse_conll,
    parse_span_jsonl,
    split_tag,
)


def test_split_tag_handles_valid_and_compound_labels() -> None:
    assert split_tag("O") == ("O", None)
    assert split_tag("B-PER") == ("B", "PER")
    assert split_tag("I-ORG-GOV") == ("I", "ORG-GOV")
    assert split_tag("S-LOC") == ("S", "LOC")
    assert split_tag("E-MISC") == ("E", "MISC")
    assert split_tag("BADTAG") == ("BADTAG", None)


def test_parse_conll_preserves_literal_hash_token_and_skips_comments() -> None:
    content = (
        "-DOCSTART- -X- -X- O\n\n"
        "# sent_id = 1\n"
        "# doc_id = wire-42\n"
        "Issue O\n"
        "# O\n"
        "42 B-MISC\n\n"
        "Alice B-PER\n"
        "Smith I-PER\n"
    )
    sentences, diags = parse_conll(content)
    assert diags == []
    assert len(sentences) == 2
    assert sentences[0].doc_id == "wire-42"
    assert sentences[0].texts == ["Issue", "#", "42"]
    assert sentences[0].tags == ["O", "O", "B-MISC"]
    assert sentences[1].texts == ["Alice", "Smith"]
    assert sentences[1].tags == ["B-PER", "I-PER"]


def test_parse_conll_multi_column_and_malformed_lines() -> None:
    content = "London\tNNP\tB-NP\tB-LOC\nbroken_single_column\nBridge\tNNP\tI-NP\tI-LOC\n"
    sentences, diags = parse_conll(content, token_col=0, tag_col=-1, delimiter="\t")
    assert len(sentences) == 1
    assert sentences[0].texts == ["London", "Bridge"]
    assert sentences[0].tags == ["B-LOC", "I-LOC"]
    assert len(diags) == 1
    assert diags[0].code == "MALFORMED_CONLL_LINE"
    assert diags[0].line_number == 2


def test_parse_conll_column_out_of_range() -> None:
    content = "Alice B-PER\n"
    sentences, diags = parse_conll(content, token_col=0, tag_col=5)
    assert sentences == []
    assert len(diags) == 1
    assert diags[0].code == "COLUMN_OUT_OF_RANGE"


def test_parse_span_jsonl_supports_dicts_and_triples() -> None:
    content = (
        '{"id": "d1", "text": "Ada Lovelace lived in London.", '
        '"spans": [{"start": 0, "end": 12, "label": "PER"}, '
        '{"start": 22, "end": 28, "label": "LOC"}]}\n'
        '{"text": "Acme Corp hired Bob.", "entities": [[0, 9, "ORG"], [16, 19, "PER"]]}\n'
    )
    docs, diags = parse_span_jsonl(content)
    assert diags == []
    assert len(docs) == 2
    assert docs[0].doc_id == "d1"
    assert len(docs[0].spans) == 2
    assert docs[0].spans[0].label == "PER"
    assert docs[1].spans[0].start == 0
    assert docs[1].spans[0].end == 9
    assert docs[1].spans[0].label == "ORG"


def test_parse_span_jsonl_reports_malformed_records() -> None:
    content = (
        "not json at all\n"
        "[1, 2, 3]\n"
        '{"spans": []}\n'
        '{"text": "Missing spans key"}\n'
        '{"text": "Bool offset", "spans": [{"start": true, "end": 4, "label": "PER"}]}\n'
        '{"text": "Bad entry", "spans": ["oops"]}\n'
    )
    docs, diags = parse_span_jsonl(content)
    codes = [d.code for d in diags]
    assert "INVALID_JSON" in codes
    assert "INVALID_RECORD_TYPE" in codes
    assert "MISSING_TEXT_FIELD" in codes
    assert "MISSING_SPANS_FIELD" in codes
    assert "INVALID_SPAN_OFFSETS" in codes
    assert "MALFORMED_SPAN_ENTRY" in codes
    assert len(docs) == 2


def test_detect_format_and_scheme_and_format_roundtrip() -> None:
    conll_text = "Paris S-LOC\nis O\nbeautiful O\n"
    jsonl_text = (
        '{"text": "Paris is beautiful", "spans": [{"start": 0, "end": 5, "label": "LOC"}]}\n'
    )

    assert detect_format("sample.jsonl", None) == "jsonl"
    assert detect_format("sample.conll", None) == "conll"
    assert detect_format(None, jsonl_text) == "jsonl"
    assert detect_format(None, conll_text) == "conll"

    sents, _ = parse_conll(conll_text)
    assert detect_scheme(sents) == "bioes"
    assert format_conll(sents) == conll_text

    docs, _ = parse_span_jsonl(jsonl_text)
    assert format_span_jsonl(docs) == jsonl_text
