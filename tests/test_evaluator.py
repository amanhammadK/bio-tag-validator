"""Tests for exact entity-level CoNLL seqeval evaluation."""

from __future__ import annotations

import pytest

from bio_tag_validator.evaluator import evaluate_sequences, evaluate_spans
from bio_tag_validator.models import CharSpan, SpanDocument


def test_evaluate_sequences_perfect_score() -> None:
    gold = [
        ["B-PER", "I-PER", "O", "B-LOC", "O"],
        ["B-ORG", "I-ORG", "O"],
    ]
    report = evaluate_sequences(gold, gold, scheme="bio")
    assert report.micro.tp == 3
    assert report.micro.fp == 0
    assert report.micro.fn == 0
    assert report.micro.precision == pytest.approx(1.0)
    assert report.micro.recall == pytest.approx(1.0)
    assert report.micro.f1 == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(1.0)
    assert report.weighted_f1 == pytest.approx(1.0)


def test_evaluate_sequences_exact_conll_seqeval_semantics() -> None:
    # Sentence 0:
    #   Gold: PER(0,2), LOC(3,5)
    #   Pred: PER(0,2) [TP], LOC(3,4) [partial boundary -> 1 FP + 1 FN]
    # Sentence 1:
    #   Gold: ORG(0,2)
    #   Pred: LOC(0,2) [wrong label -> 1 FP for LOC + 1 FN for ORG]
    gold = [
        ["B-PER", "I-PER", "O", "B-LOC", "I-LOC"],
        ["B-ORG", "I-ORG", "O"],
    ]
    pred = [
        ["B-PER", "I-PER", "O", "B-LOC", "O"],
        ["B-LOC", "I-LOC", "O"],
    ]
    report = evaluate_sequences(gold, pred, scheme="bio")

    assert report.per_label["PER"].tp == 1
    assert report.per_label["PER"].fp == 0
    assert report.per_label["PER"].fn == 0
    assert report.per_label["PER"].f1 == pytest.approx(1.0)

    assert report.per_label["LOC"].tp == 0
    assert report.per_label["LOC"].fp == 2
    assert report.per_label["LOC"].fn == 1
    assert report.per_label["LOC"].f1 == pytest.approx(0.0)

    assert report.per_label["ORG"].tp == 0
    assert report.per_label["ORG"].fp == 0
    assert report.per_label["ORG"].fn == 1
    assert report.per_label["ORG"].f1 == pytest.approx(0.0)

    # Micro: TP=1, FP=2, FN=2 -> P=1/3, R=1/3, F1=1/3
    assert report.micro.precision == pytest.approx(1 / 3)
    assert report.micro.recall == pytest.approx(1 / 3)
    assert report.micro.f1 == pytest.approx(1 / 3)

    # Macro across {LOC, ORG, PER}: (1 + 0 + 0) / 3 = 1/3
    assert report.macro_f1 == pytest.approx(1 / 3)
    # Weighted: each of LOC, ORG, PER has support=1 -> (1*1 + 0*1 + 0*1) / 3 = 1/3
    assert report.weighted_f1 == pytest.approx(1 / 3)


def test_evaluate_sequences_strict_vs_default_on_malformed_bioes() -> None:
    gold = [["B-PER", "E-PER", "O", "S-LOC"]]
    # Prediction has unclosed B-PER I-PER instead of B-PER E-PER
    pred = [["B-PER", "I-PER", "O", "S-LOC"]]

    default_rep = evaluate_sequences(gold, pred, scheme="bioes", strict=False)
    strict_rep = evaluate_sequences(gold, pred, scheme="bioes", strict=True)

    # Default seqeval still flushes unclosed B-PER I-PER -> matches PER(0, 2)
    assert default_rep.micro.tp == 2
    assert default_rep.micro.f1 == pytest.approx(1.0)

    # Strict seqeval rejects unclosed B-PER I-PER -> only S-LOC matches
    assert strict_rep.micro.tp == 1
    assert strict_rep.micro.fn == 1
    assert strict_rep.micro.fp == 0
    assert strict_rep.micro.precision == pytest.approx(1.0)
    assert strict_rep.micro.recall == pytest.approx(0.5)
    assert strict_rep.micro.f1 == pytest.approx(2 / 3)


def test_evaluate_sequences_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError, match="Sentence count mismatch"):
        evaluate_sequences([["O"]], [["O"], ["O"]])

    with pytest.raises(ValueError, match="Token length mismatch"):
        evaluate_sequences([["O", "B-PER"]], [["O"]])


def test_evaluate_spans_exact_matching_and_text_mismatch() -> None:
    gold = [
        SpanDocument(
            index=0,
            text="Ada Lovelace visited London.",
            spans=[CharSpan(0, 12, "PER"), CharSpan(21, 27, "LOC")],
        )
    ]
    pred = [
        SpanDocument(
            index=0,
            text="Ada Lovelace visited London.",
            spans=[CharSpan(0, 12, "PER"), CharSpan(21, 28, "LOC")],
        )
    ]
    report = evaluate_spans(gold, pred)
    assert report.micro.tp == 1
    assert report.micro.fp == 1
    assert report.micro.fn == 1
    assert report.micro.f1 == pytest.approx(0.5)

    bad_pred = [SpanDocument(index=0, text="Different text", spans=[])]
    with pytest.raises(ValueError, match="Text mismatch"):
        evaluate_spans(gold, bad_pred)
