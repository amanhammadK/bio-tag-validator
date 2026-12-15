"""Tests for BIO/BIOES/JSONL converters and entity extraction."""

from __future__ import annotations

import pytest

from bio_tag_validator.converter import (
    bio_to_bioes,
    bioes_to_bio,
    conll_to_spans,
    convert_conll_scheme,
    extract_entities,
    spans_to_conll,
)
from bio_tag_validator.models import CharSpan, SpanDocument
from bio_tag_validator.parsers import parse_conll


def test_bio_bioes_roundtrip_all_entity_lengths_and_adjacent_same_type() -> None:
    bio = [
        "B-PER",
        "B-PER",
        "O",
        "B-ORG",
        "I-ORG",
        "O",
        "B-LOC",
        "I-LOC",
        "I-LOC",
    ]
    bioes = bio_to_bioes(bio, strict=True)
    assert bioes == [
        "S-PER",
        "S-PER",
        "O",
        "B-ORG",
        "E-ORG",
        "O",
        "B-LOC",
        "I-LOC",
        "E-LOC",
    ]
    assert bioes_to_bio(bioes, strict=True) == bio


def test_bio_to_bioes_strict_raises_on_illegal_transition() -> None:
    with pytest.raises(ValueError, match="Illegal transition"):
        bio_to_bioes(["O", "I-PER"], strict=True)


def test_bioes_to_bio_strict_raises_on_unclosed_entity() -> None:
    with pytest.raises(ValueError, match="Unclosed BIOES entity"):
        bioes_to_bio(["B-ORG", "O"], strict=True)


def test_extract_entities_default_vs_strict_bio_and_bioes() -> None:
    # Orphan I-PER in BIO
    bio_tags = ["O", "I-PER", "I-PER", "O"]
    default_bio = extract_entities(bio_tags, scheme="bio", strict=False)
    strict_bio = extract_entities(bio_tags, scheme="bio", strict=True)
    assert [(e.label, e.start, e.end) for e in default_bio] == [("PER", 1, 3)]
    assert strict_bio == []

    # Unclosed B-ORG and valid S-LOC in BIOES
    bioes_tags = ["B-ORG", "I-ORG", "O", "S-LOC"]
    default_bioes = extract_entities(bioes_tags, scheme="bioes", strict=False)
    strict_bioes = extract_entities(bioes_tags, scheme="bioes", strict=True)
    assert [(e.label, e.start, e.end) for e in default_bioes] == [("ORG", 0, 2), ("LOC", 3, 4)]
    assert [(e.label, e.start, e.end) for e in strict_bioes] == [("LOC", 3, 4)]


def test_conll_to_spans_and_back_roundtrip() -> None:
    conll_text = "Ada B-PER\nLovelace I-PER\nlived O\nin O\nLondon B-LOC\n. O\n"
    sents, _ = parse_conll(conll_text)
    docs = conll_to_spans(sents, scheme="bio")
    assert len(docs) == 1
    assert docs[0].text == "Ada Lovelace lived in London ."
    assert docs[0].spans == [
        CharSpan(start=0, end=12, label="PER"),
        CharSpan(start=22, end=28, label="LOC"),
    ]

    roundtrip_sents, conv_diags = spans_to_conll(docs, target_scheme="bioes", alignment="strict")
    assert conv_diags == []
    assert roundtrip_sents[0].texts == ["Ada", "Lovelace", "lived", "in", "London", "."]
    assert roundtrip_sents[0].tags == ["B-PER", "E-PER", "O", "O", "S-LOC", "O"]


def test_spans_to_conll_strict_vs_expand_alignment_and_overlap() -> None:
    doc = SpanDocument(
        index=0,
        text="Berliners love Berlin.",
        spans=[
            # Misaligned: "Berlin" inside "Berliners"
            CharSpan(start=0, end=6, label="LOC"),
            CharSpan(start=15, end=21, label="LOC"),
            # Overlapping with second span
            CharSpan(start=15, end=22, label="ORG"),
        ],
    )

    strict_sents, strict_diags = spans_to_conll([doc], target_scheme="bio", alignment="strict")
    strict_codes = [d.code for d in strict_diags]
    assert "TOKEN_ALIGNMENT_DRIFT" in strict_codes
    assert "OVERLAPPING_SPAN" in strict_codes
    # Only the cleanly aligned "Berlin" token is tagged
    assert strict_sents[0].tags == ["O", "O", "B-LOC", "O"]

    expand_sents, expand_diags = spans_to_conll([doc], target_scheme="bio", alignment="expand")
    expand_codes = [d.code for d in expand_diags]
    assert "TOKEN_ALIGNMENT_EXPANDED" in expand_codes
    assert "OVERLAPPING_SPAN" in expand_codes
    # "Berliners" was expanded to cover token 0
    assert expand_sents[0].tags == ["B-LOC", "O", "B-LOC", "O"]


def test_convert_conll_scheme_preserves_metadata() -> None:
    sents, _ = parse_conll("# doc_id = docA\nNew B-LOC\nYork I-LOC\n")
    converted = convert_conll_scheme(sents, target_scheme="bioes", source_scheme="bio", strict=True)
    assert converted[0].doc_id == "docA"
    assert converted[0].tags == ["B-LOC", "E-LOC"]
