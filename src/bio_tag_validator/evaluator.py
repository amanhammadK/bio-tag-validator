"""Exact entity-level Precision, Recall, and F1 evaluation (CoNLL seqeval semantics)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from bio_tag_validator.converter import extract_entities
from bio_tag_validator.models import EvaluationReport, LabelMetrics, Sentence, SpanDocument
from bio_tag_validator.parsers import split_tag


def _safe_div(num: float, denom: float) -> float:
    return (num / denom) if denom > 0 else 0.0


def _compute_metrics(label: str, tp: int, fp: int, fn: int) -> LabelMetrics:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return LabelMetrics(
        label=label,
        tp=tp,
        fp=fp,
        fn=fn,
        support=tp + fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _aggregate_from_entity_sets(
    gold_set: set[tuple[int, str, int, int]],
    pred_set: set[tuple[int, str, int, int]],
    source_format: str,
    scheme: str,
    strict: bool,
    record_count: int,
) -> EvaluationReport:
    tp_by_label: Counter[str] = Counter()
    fp_by_label: Counter[str] = Counter()
    fn_by_label: Counter[str] = Counter()
    all_labels: set[str] = set()

    for item in gold_set:
        label = item[1]
        all_labels.add(label)
        if item in pred_set:
            tp_by_label[label] += 1
        else:
            fn_by_label[label] += 1

    for item in pred_set:
        label = item[1]
        all_labels.add(label)
        if item not in gold_set:
            fp_by_label[label] += 1

    per_label: dict[str, LabelMetrics] = {}
    for label in sorted(all_labels):
        per_label[label] = _compute_metrics(
            label=label,
            tp=tp_by_label[label],
            fp=fp_by_label[label],
            fn=fn_by_label[label],
        )

    total_tp = sum(tp_by_label.values())
    total_fp = sum(fp_by_label.values())
    total_fn = sum(fn_by_label.values())
    micro = _compute_metrics(label="micro", tp=total_tp, fp=total_fp, fn=total_fn)

    label_count = len(per_label)
    if label_count > 0:
        macro_p = sum(m.precision for m in per_label.values()) / label_count
        macro_r = sum(m.recall for m in per_label.values()) / label_count
        macro_f1 = sum(m.f1 for m in per_label.values()) / label_count
    else:
        macro_p = macro_r = macro_f1 = 0.0

    total_support = sum(m.support for m in per_label.values())
    if total_support > 0:
        weighted_p = sum(m.precision * m.support for m in per_label.values()) / total_support
        weighted_r = sum(m.recall * m.support for m in per_label.values()) / total_support
        weighted_f1 = sum(m.f1 * m.support for m in per_label.values()) / total_support
    else:
        weighted_p = weighted_r = weighted_f1 = 0.0

    return EvaluationReport(
        source_format=source_format,
        scheme=scheme,
        strict=strict,
        record_count=record_count,
        gold_entities=len(gold_set),
        pred_entities=len(pred_set),
        micro=micro,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        weighted_precision=weighted_p,
        weighted_recall=weighted_r,
        weighted_f1=weighted_f1,
        per_label=per_label,
    )


def _extract_tag_sequences(
    sequences: Sequence[Sentence] | Sequence[Sequence[str]],
) -> list[list[str]]:
    result: list[list[str]] = []
    for seq in sequences:
        if isinstance(seq, Sentence):
            result.append(seq.tags)
        else:
            result.append(list(seq))
    return result


def _resolve_scheme_for_pair(
    gold_tags: Sequence[Sequence[str]],
    pred_tags: Sequence[Sequence[str]],
    scheme: str,
) -> str:
    if scheme in {"bio", "bioes"}:
        return scheme
    if scheme != "auto":
        raise ValueError(f"Unsupported scheme {scheme!r}; expected 'auto', 'bio', or 'bioes'")
    for seq in (*gold_tags, *pred_tags):
        for tag in seq:
            prefix, _ = split_tag(tag)
            if prefix in {"E", "S"}:
                return "bioes"
    return "bio"


def evaluate_sequences(
    gold: Sequence[Sentence] | Sequence[Sequence[str]],
    pred: Sequence[Sentence] | Sequence[Sequence[str]],
    scheme: str = "auto",
    strict: bool = False,
) -> EvaluationReport:
    """Compute exact entity-level Precision/Recall/F1 on BIO/BIOES tag sequences.

    Follows CoNLL seqeval exact chunk matching semantics: an entity prediction is
    a true positive if and only if sentence index, entity label, start token index,
    and end token index all match a gold entity exactly.
    """
    gold_tags = _extract_tag_sequences(gold)
    pred_tags = _extract_tag_sequences(pred)

    if len(gold_tags) != len(pred_tags):
        raise ValueError(
            f"Sentence count mismatch: gold has {len(gold_tags)} sentences, "
            f"pred has {len(pred_tags)} sentences"
        )

    resolved_scheme = _resolve_scheme_for_pair(gold_tags, pred_tags, scheme)
    gold_entities: set[tuple[int, str, int, int]] = set()
    pred_entities: set[tuple[int, str, int, int]] = set()

    for sent_idx, (g_seq, p_seq) in enumerate(zip(gold_tags, pred_tags, strict=True)):
        if len(g_seq) != len(p_seq):
            raise ValueError(
                f"Token length mismatch in sentence {sent_idx}: "
                f"gold has {len(g_seq)} tokens, pred has {len(p_seq)} tokens"
            )
        for ent in extract_entities(g_seq, scheme=resolved_scheme, strict=strict):
            gold_entities.add((sent_idx, ent.label, ent.start, ent.end))
        for ent in extract_entities(p_seq, scheme=resolved_scheme, strict=strict):
            pred_entities.add((sent_idx, ent.label, ent.start, ent.end))

    return _aggregate_from_entity_sets(
        gold_set=gold_entities,
        pred_set=pred_entities,
        source_format="conll",
        scheme=resolved_scheme,
        strict=strict,
        record_count=len(gold_tags),
    )


def evaluate_spans(
    gold_docs: Sequence[SpanDocument],
    pred_docs: Sequence[SpanDocument],
) -> EvaluationReport:
    """Compute exact entity-level Precision/Recall/F1 on character-offset SpanDocuments."""
    if len(gold_docs) != len(pred_docs):
        raise ValueError(
            f"Document count mismatch: gold has {len(gold_docs)} documents, "
            f"pred has {len(pred_docs)} documents"
        )

    gold_entities: set[tuple[int, str, int, int]] = set()
    pred_entities: set[tuple[int, str, int, int]] = set()

    for doc_idx, (g_doc, p_doc) in enumerate(zip(gold_docs, pred_docs, strict=True)):
        if g_doc.text != p_doc.text:
            raise ValueError(
                f"Text mismatch in document {doc_idx}: gold and pred texts do not match"
            )
        for span in g_doc.spans:
            if span.end > span.start and span.label.strip():
                gold_entities.add((doc_idx, span.label, span.start, span.end))
        for span in p_doc.spans:
            if span.end > span.start and span.label.strip():
                pred_entities.add((doc_idx, span.label, span.start, span.end))

    return _aggregate_from_entity_sets(
        gold_set=gold_entities,
        pred_set=pred_entities,
        source_format="jsonl",
        scheme="char-spans",
        strict=True,
        record_count=len(gold_docs),
    )
