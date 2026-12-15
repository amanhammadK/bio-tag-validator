"""Validators for CoNLL BIO/BIOES sequences and character-offset span JSONL."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from bio_tag_validator.converter import extract_entities, tokenize_with_offsets
from bio_tag_validator.models import (
    CharSpan,
    Diagnostic,
    DistributionStats,
    Sentence,
    SpanDocument,
    ValidationReport,
)
from bio_tag_validator.parsers import VALID_BIOES_PREFIXES, detect_scheme, split_tag


def _build_distribution_diagnostics(
    stats: DistributionStats,
    imbalance_threshold: float,
    min_label_count: int,
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    if stats.record_count > 0 and stats.entity_count == 0:
        diagnostics.append(
            Diagnostic(
                code="NO_ENTITIES",
                severity="warning",
                message="Corpus contains no entities (all tokens are outside/unlabeled)",
                details={"record_count": stats.record_count, "token_count": stats.token_count},
            )
        )
        return diagnostics

    if (
        stats.imbalance_ratio is not None
        and len(stats.entity_counts) >= 2
        and stats.imbalance_ratio > imbalance_threshold
    ):
        diagnostics.append(
            Diagnostic(
                code="LABEL_IMBALANCE",
                severity="warning",
                message=(
                    f"Label distribution imbalance ratio {stats.imbalance_ratio:.2f}x exceeds "
                    f"threshold {imbalance_threshold:.2f}x "
                    f"(most frequent: {stats.most_frequent_label}="
                    f"{stats.entity_counts[stats.most_frequent_label or '']}, "
                    f"least frequent: {stats.least_frequent_label}="
                    f"{stats.entity_counts[stats.least_frequent_label or '']})"
                ),
                details={
                    "imbalance_ratio": round(stats.imbalance_ratio, 4),
                    "threshold": imbalance_threshold,
                    "most_frequent_label": stats.most_frequent_label,
                    "least_frequent_label": stats.least_frequent_label,
                },
            )
        )

    for label in stats.rare_labels:
        count = stats.entity_counts[label]
        diagnostics.append(
            Diagnostic(
                code="RARE_LABEL",
                severity="warning",
                message=(
                    f"Entity label {label!r} appears only {count} time(s), "
                    f"below minimum threshold {min_label_count}"
                ),
                details={"label": label, "count": count, "min_label_count": min_label_count},
            )
        )

    return diagnostics


def compute_conll_stats(
    sentences: Sequence[Sentence],
    scheme: str = "auto",
    min_label_count: int = 5,
) -> DistributionStats:
    """Compute corpus-level entity and tag distribution statistics for CoNLL data."""
    resolved = detect_scheme(sentences) if scheme == "auto" else scheme
    entity_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    total_tokens = 0
    o_tokens = 0
    total_entity_tokens = 0

    for sentence in sentences:
        total_tokens += len(sentence.tokens)
        for token in sentence.tokens:
            tag_counts[token.tag] += 1
            if token.tag == "O":
                o_tokens += 1
        entities = extract_entities(sentence.tags, scheme=resolved, strict=False)
        for entity in entities:
            entity_counts[entity.label] += 1
            total_entity_tokens += entity.length

    entity_total = sum(entity_counts.values())
    o_ratio = (o_tokens / total_tokens) if total_tokens > 0 else 0.0
    mean_len = (total_entity_tokens / entity_total) if entity_total > 0 else 0.0

    sorted_labels = sorted(entity_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(sorted_labels) >= 2:
        most_label, max_count = sorted_labels[0]
        least_label, min_count = sorted_labels[-1]
        imbalance_ratio: float | None = max_count / min_count
    elif len(sorted_labels) == 1:
        most_label = least_label = sorted_labels[0][0]
        imbalance_ratio = 1.0
    else:
        most_label = least_label = None
        imbalance_ratio = None

    rare_labels = sorted(label for label, count in entity_counts.items() if count < min_label_count)

    return DistributionStats(
        record_count=len(sentences),
        token_count=total_tokens,
        entity_count=entity_total,
        o_token_count=o_tokens,
        o_ratio=o_ratio,
        entity_counts=dict(sorted_labels),
        tag_counts=dict(sorted(tag_counts.items())),
        mean_entity_length=mean_len,
        length_unit="tokens",
        imbalance_ratio=imbalance_ratio,
        most_frequent_label=most_label,
        least_frequent_label=least_label,
        rare_labels=rare_labels,
    )


def validate_conll(
    sentences: Sequence[Sentence],
    scheme: str = "auto",
    parse_diagnostics: Sequence[Diagnostic] | None = None,
    imbalance_threshold: float = 10.0,
    min_label_count: int = 5,
    allow_labels: Iterable[str] | None = None,
) -> ValidationReport:
    """Validate BIO or BIOES tag sequences for structural and transition errors."""
    if scheme not in {"auto", "bio", "bioes"}:
        raise ValueError(f"Unsupported scheme {scheme!r}; expected 'auto', 'bio', or 'bioes'")
    resolved_scheme = detect_scheme(sentences) if scheme == "auto" else scheme
    allowed_set = set(allow_labels) if allow_labels is not None else None

    diagnostics: list[Diagnostic] = list(parse_diagnostics or [])

    for sentence in sentences:
        prev_prefix: str | None = None
        prev_label: str | None = None
        prev_tok_idx: int | None = None
        prev_line: int | None = None

        for tok_idx, token in enumerate(sentence.tokens):
            if token.text == "":
                diagnostics.append(
                    Diagnostic(
                        code="EMPTY_TOKEN",
                        severity="error",
                        message=(
                            f"Sentence {sentence.index} token {tok_idx} (line {token.line_number}) "
                            f"is empty"
                        ),
                        sentence_index=sentence.index,
                        token_index=tok_idx,
                        line_number=token.line_number,
                    )
                )
            elif token.text != token.text.strip():
                diagnostics.append(
                    Diagnostic(
                        code="WHITESPACE_TOKEN",
                        severity="warning",
                        message=(
                            f"Sentence {sentence.index} token {tok_idx} (line {token.line_number}) "
                            f"contains leading/trailing whitespace: {token.text!r}"
                        ),
                        sentence_index=sentence.index,
                        token_index=tok_idx,
                        line_number=token.line_number,
                    )
                )

            tag = token.tag
            if tag == "O":
                if resolved_scheme == "bioes" and prev_prefix in {"B", "I"}:
                    diagnostics.append(
                        Diagnostic(
                            code="UNCLOSED_BIOES_ENTITY",
                            severity="error",
                            message=(
                                f"Sentence {sentence.index} token {tok_idx} "
                                f"(line {token.line_number}): unclosed BIOES entity "
                                f"{prev_prefix}-{prev_label} followed by 'O' "
                                f"(expected I-{prev_label} or E-{prev_label})"
                            ),
                            sentence_index=sentence.index,
                            token_index=prev_tok_idx,
                            line_number=prev_line,
                            details={
                                "previous_tag": f"{prev_prefix}-{prev_label}",
                                "current_tag": tag,
                            },
                        )
                    )
                prev_prefix = "O"
                prev_label = None
                prev_tok_idx = tok_idx
                prev_line = token.line_number
                continue

            prefix, label = split_tag(tag)
            if (
                prefix == "O"
                or prefix not in VALID_BIOES_PREFIXES
                or not label
                or any(ch.isspace() for ch in label)
            ):
                if resolved_scheme == "bioes" and prev_prefix in {"B", "I"}:
                    diagnostics.append(
                        Diagnostic(
                            code="UNCLOSED_BIOES_ENTITY",
                            severity="error",
                            message=(
                                f"Sentence {sentence.index} token {prev_tok_idx} "
                                f"(line {prev_line}): unclosed BIOES entity "
                                f"{prev_prefix}-{prev_label} before invalid tag {tag!r}"
                            ),
                            sentence_index=sentence.index,
                            token_index=prev_tok_idx,
                            line_number=prev_line,
                        )
                    )
                diagnostics.append(
                    Diagnostic(
                        code="INVALID_TAG_FORMAT",
                        severity="error",
                        message=(
                            f"Sentence {sentence.index} token {tok_idx} "
                            f"(line {token.line_number}): "
                            f"malformed tag {tag!r} for token {token.text!r}"
                        ),
                        sentence_index=sentence.index,
                        token_index=tok_idx,
                        line_number=token.line_number,
                        details={"tag": tag, "token": token.text},
                    )
                )
                prev_prefix = None
                prev_label = None
                prev_tok_idx = tok_idx
                prev_line = token.line_number
                continue

            if resolved_scheme == "bio" and prefix in {"E", "S"}:
                diagnostics.append(
                    Diagnostic(
                        code="UNEXPECTED_BIOES_TAG",
                        severity="error",
                        message=(
                            f"Sentence {sentence.index} token {tok_idx} "
                            f"(line {token.line_number}): "
                            f"BIOES tag {tag!r} found while validating BIO scheme"
                        ),
                        sentence_index=sentence.index,
                        token_index=tok_idx,
                        line_number=token.line_number,
                        details={"tag": tag},
                    )
                )
                prev_prefix = prefix
                prev_label = label
                prev_tok_idx = tok_idx
                prev_line = token.line_number
                continue

            if allowed_set is not None and label not in allowed_set:
                diagnostics.append(
                    Diagnostic(
                        code="UNKNOWN_LABEL",
                        severity="error",
                        message=(
                            f"Sentence {sentence.index} token {tok_idx} "
                            f"(line {token.line_number}): "
                            f"label {label!r} is not in allowed label set"
                        ),
                        sentence_index=sentence.index,
                        token_index=tok_idx,
                        line_number=token.line_number,
                        details={"label": label, "tag": tag},
                    )
                )

            if resolved_scheme == "bio":
                if prefix == "I":
                    if prev_prefix is None:
                        diagnostics.append(
                            Diagnostic(
                                code="START_WITH_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): sentence starts with {tag!r} "
                                    f"(expected B-{label})"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"current_tag": tag},
                            )
                        )
                    elif prev_prefix == "O":
                        diagnostics.append(
                            Diagnostic(
                                code="ILLEGAL_O_TO_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal transition O -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"previous_tag": "O", "current_tag": tag},
                            )
                        )
                    elif prev_label != label:
                        diagnostics.append(
                            Diagnostic(
                                code="TYPE_MISMATCH_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal type change "
                                    f"{prev_prefix}-{prev_label} -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )
            else:
                # BIOES transition rules
                if prefix in {"B", "S"}:
                    if prev_prefix in {"B", "I"}:
                        diagnostics.append(
                            Diagnostic(
                                code="UNCLOSED_BIOES_ENTITY",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {prev_tok_idx} "
                                    f"(line {prev_line}): unclosed BIOES entity "
                                    f"{prev_prefix}-{prev_label} followed by {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=prev_tok_idx,
                                line_number=prev_line,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )
                elif prefix == "I":
                    if prev_prefix is None:
                        diagnostics.append(
                            Diagnostic(
                                code="START_WITH_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): sentence starts with {tag!r} "
                                    f"in BIOES scheme"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"current_tag": tag},
                            )
                        )
                    elif prev_prefix == "O":
                        diagnostics.append(
                            Diagnostic(
                                code="ILLEGAL_O_TO_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal transition O -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"previous_tag": "O", "current_tag": tag},
                            )
                        )
                    elif prev_prefix in {"E", "S"}:
                        diagnostics.append(
                            Diagnostic(
                                code="ILLEGAL_AFTER_CLOSED_ENTITY",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal transition "
                                    f"{prev_prefix}-{prev_label} -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )
                    elif prev_label != label:
                        diagnostics.append(
                            Diagnostic(
                                code="TYPE_MISMATCH_I",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal type change "
                                    f"{prev_prefix}-{prev_label} -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )
                elif prefix == "E":
                    if prev_prefix is None:
                        diagnostics.append(
                            Diagnostic(
                                code="START_WITH_E",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): sentence starts with {tag!r} "
                                    f"in BIOES scheme"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"current_tag": tag},
                            )
                        )
                    elif prev_prefix == "O":
                        diagnostics.append(
                            Diagnostic(
                                code="ILLEGAL_O_TO_E",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal transition O -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={"previous_tag": "O", "current_tag": tag},
                            )
                        )
                    elif prev_prefix in {"E", "S"}:
                        diagnostics.append(
                            Diagnostic(
                                code="ILLEGAL_AFTER_CLOSED_ENTITY",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal transition "
                                    f"{prev_prefix}-{prev_label} -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )
                    elif prev_label != label:
                        diagnostics.append(
                            Diagnostic(
                                code="TYPE_MISMATCH_E",
                                severity="error",
                                message=(
                                    f"Sentence {sentence.index} token {tok_idx} "
                                    f"(line {token.line_number}): illegal type change "
                                    f"{prev_prefix}-{prev_label} -> {tag}"
                                ),
                                sentence_index=sentence.index,
                                token_index=tok_idx,
                                line_number=token.line_number,
                                details={
                                    "previous_tag": f"{prev_prefix}-{prev_label}",
                                    "current_tag": tag,
                                },
                            )
                        )

            prev_prefix = prefix
            prev_label = label
            prev_tok_idx = tok_idx
            prev_line = token.line_number

        if resolved_scheme == "bioes" and prev_prefix in {"B", "I"}:
            diagnostics.append(
                Diagnostic(
                    code="UNCLOSED_BIOES_ENTITY",
                    severity="error",
                    message=(
                        f"Sentence {sentence.index} token {prev_tok_idx} (line {prev_line}): "
                        f"sentence ends with unclosed BIOES entity {prev_prefix}-{prev_label}"
                    ),
                    sentence_index=sentence.index,
                    token_index=prev_tok_idx,
                    line_number=prev_line,
                    details={"previous_tag": f"{prev_prefix}-{prev_label}"},
                )
            )

    stats = compute_conll_stats(
        sentences,
        scheme=resolved_scheme,
        min_label_count=min_label_count,
    )
    diagnostics.extend(
        _build_distribution_diagnostics(
            stats,
            imbalance_threshold=imbalance_threshold,
            min_label_count=min_label_count,
        )
    )

    error_count = sum(1 for d in diagnostics if d.severity == "error")
    warning_count = sum(1 for d in diagnostics if d.severity == "warning")
    return ValidationReport(
        source_format="conll",
        scheme=resolved_scheme,
        valid=error_count == 0,
        error_count=error_count,
        warning_count=warning_count,
        diagnostics=diagnostics,
        stats=stats,
    )


def compute_span_stats(
    documents: Sequence[SpanDocument],
    tokenizer: str = "wordpunct",
    min_label_count: int = 5,
) -> DistributionStats:
    """Compute corpus-level entity distribution statistics for character-span JSONL."""
    entity_counts: Counter[str] = Counter()
    total_tokens = 0
    entity_tokens = 0
    total_entity_chars = 0

    for doc in documents:
        tok_offsets = tokenize_with_offsets(doc.text, mode=tokenizer)
        total_tokens += len(tok_offsets)
        covered_tokens: set[int] = set()

        for span in doc.spans:
            if span.start < 0 or span.end > len(doc.text) or span.end <= span.start:
                continue
            if not span.label.strip():
                continue
            entity_counts[span.label] += 1
            total_entity_chars += span.length
            for idx, (_, ts, te) in enumerate(tok_offsets):
                if ts < span.end and te > span.start:
                    covered_tokens.add(idx)

        entity_tokens += len(covered_tokens)

    o_tokens = max(0, total_tokens - entity_tokens)
    o_ratio = (o_tokens / total_tokens) if total_tokens > 0 else 0.0
    entity_total = sum(entity_counts.values())
    mean_len = (total_entity_chars / entity_total) if entity_total > 0 else 0.0

    sorted_labels = sorted(entity_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(sorted_labels) >= 2:
        most_label, max_count = sorted_labels[0]
        least_label, min_count = sorted_labels[-1]
        imbalance_ratio: float | None = max_count / min_count
    elif len(sorted_labels) == 1:
        most_label = least_label = sorted_labels[0][0]
        imbalance_ratio = 1.0
    else:
        most_label = least_label = None
        imbalance_ratio = None

    rare_labels = sorted(label for label, count in entity_counts.items() if count < min_label_count)

    return DistributionStats(
        record_count=len(documents),
        token_count=total_tokens,
        entity_count=entity_total,
        o_token_count=o_tokens,
        o_ratio=o_ratio,
        entity_counts=dict(sorted_labels),
        tag_counts=dict(sorted_labels),
        mean_entity_length=mean_len,
        length_unit="chars",
        imbalance_ratio=imbalance_ratio,
        most_frequent_label=most_label,
        least_frequent_label=least_label,
        rare_labels=rare_labels,
    )


def validate_spans(
    documents: Sequence[SpanDocument],
    parse_diagnostics: Sequence[Diagnostic] | None = None,
    imbalance_threshold: float = 10.0,
    min_label_count: int = 5,
    allow_labels: Iterable[str] | None = None,
    tokenizer: str = "wordpunct",
    check_token_alignment: bool = True,
) -> ValidationReport:
    """Validate character-offset span JSONL documents for geometry and alignment errors."""
    allowed_set = set(allow_labels) if allow_labels is not None else None
    diagnostics: list[Diagnostic] = list(parse_diagnostics or [])

    for doc in documents:
        text = doc.text
        text_len = len(text)
        tok_offsets = tokenize_with_offsets(text, mode=tokenizer) if check_token_alignment else []
        tok_starts = {start for _, start, _ in tok_offsets}
        tok_ends = {end for _, _, end in tok_offsets}

        valid_geometry: list[tuple[int, CharSpan]] = []

        for span_idx, span in enumerate(doc.spans):
            if not span.label.strip():
                diagnostics.append(
                    Diagnostic(
                        code="EMPTY_LABEL",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] "
                            f"({span.start}, {span.end}) has an empty label"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
            elif allowed_set is not None and span.label not in allowed_set:
                diagnostics.append(
                    Diagnostic(
                        code="UNKNOWN_LABEL",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] label {span.label!r} "
                            f"is not in allowed label set"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"label": span.label},
                    )
                )

            geometry_bad = False
            if span.end < span.start:
                diagnostics.append(
                    Diagnostic(
                        code="NEGATIVE_LENGTH_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] has end < start "
                            f"({span.start}, {span.end}, {span.label!r})"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"start": span.start, "end": span.end, "label": span.label},
                    )
                )
                geometry_bad = True
            elif span.start == span.end:
                diagnostics.append(
                    Diagnostic(
                        code="ZERO_LENGTH_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] has zero length "
                            f"({span.start}, {span.end}, {span.label!r})"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"start": span.start, "end": span.end, "label": span.label},
                    )
                )
                geometry_bad = True

            if span.start < 0 or span.end > text_len:
                diagnostics.append(
                    Diagnostic(
                        code="OUT_OF_BOUNDS_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] ({span.start}, {span.end}) "
                            f"exceeds text bounds [0, {text_len}]"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"start": span.start, "end": span.end, "text_length": text_len},
                    )
                )
                geometry_bad = True

            if geometry_bad:
                continue

            valid_geometry.append((span_idx, span))
            substr = text[span.start : span.end]
            boundary_flagged = False

            if substr.strip() == "":
                diagnostics.append(
                    Diagnostic(
                        code="WHITESPACE_ONLY_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] ({span.start}, {span.end}) "
                            f"contains only whitespace: {substr!r}"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
                boundary_flagged = True
            else:
                if substr[0].isspace():
                    diagnostics.append(
                        Diagnostic(
                            code="LEADING_WHITESPACE_SPAN",
                            severity="error",
                            message=(
                                f"Line {doc.line_number} span[{span_idx}] "
                                f"({span.start}, {span.end}) starts with whitespace: {substr!r}"
                            ),
                            sentence_index=doc.index,
                            span_index=span_idx,
                            line_number=doc.line_number,
                            details={"text": substr},
                        )
                    )
                    boundary_flagged = True

                if substr[-1].isspace():
                    diagnostics.append(
                        Diagnostic(
                            code="TRAILING_WHITESPACE_SPAN",
                            severity="error",
                            message=(
                                f"Line {doc.line_number} span[{span_idx}] "
                                f"({span.start}, {span.end}) ends with whitespace: {substr!r}"
                            ),
                            sentence_index=doc.index,
                            span_index=span_idx,
                            line_number=doc.line_number,
                            details={"text": substr},
                        )
                    )
                    boundary_flagged = True

                if span.start > 0 and text[span.start - 1].isalnum() and text[span.start].isalnum():
                    diagnostics.append(
                        Diagnostic(
                            code="MID_WORD_BOUNDARY_START",
                            severity="error",
                            message=(
                                f"Line {doc.line_number} span[{span_idx}] "
                                f"({span.start}, {span.end}) starts mid-word: {substr!r}"
                            ),
                            sentence_index=doc.index,
                            span_index=span_idx,
                            line_number=doc.line_number,
                            details={"text": substr, "start": span.start},
                        )
                    )
                    boundary_flagged = True

                if (
                    span.end < text_len
                    and text[span.end - 1].isalnum()
                    and text[span.end].isalnum()
                ):
                    diagnostics.append(
                        Diagnostic(
                            code="MID_WORD_BOUNDARY_END",
                            severity="error",
                            message=(
                                f"Line {doc.line_number} span[{span_idx}] "
                                f"({span.start}, {span.end}) ends mid-word: {substr!r}"
                            ),
                            sentence_index=doc.index,
                            span_index=span_idx,
                            line_number=doc.line_number,
                            details={"text": substr, "end": span.end},
                        )
                    )
                    boundary_flagged = True

            if (
                check_token_alignment
                and not boundary_flagged
                and (span.start not in tok_starts or span.end not in tok_ends)
            ):
                diagnostics.append(
                    Diagnostic(
                        code="TOKEN_ALIGNMENT_DRIFT",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] ({span.start}, {span.end}, "
                            f"{substr!r}) does not align with {tokenizer!r} token boundaries"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"text": substr, "tokenizer": tokenizer},
                    )
                )

        # Sweep-line duplicate and overlap detection
        ordered = sorted(valid_geometry, key=lambda item: (item[1].start, item[1].end, item[0]))
        seen_exact: set[tuple[int, int, str]] = set()
        active_end = -1
        active_span: tuple[int, CharSpan] | None = None

        for span_idx, span in ordered:
            exact_key = (span.start, span.end, span.label)
            if exact_key in seen_exact:
                diagnostics.append(
                    Diagnostic(
                        code="DUPLICATE_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] "
                            f"({span.start}, {span.end}, {span.label!r}) is a duplicate span"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={"start": span.start, "end": span.end, "label": span.label},
                    )
                )
                continue
            seen_exact.add(exact_key)

            if active_span is not None and span.start < active_end:
                prev_idx, prev_span = active_span
                diagnostics.append(
                    Diagnostic(
                        code="OVERLAPPING_SPAN",
                        severity="error",
                        message=(
                            f"Line {doc.line_number} span[{span_idx}] "
                            f"({span.start}, {span.end}, {span.label!r}) overlaps with "
                            f"span[{prev_idx}] ({prev_span.start}, {prev_span.end}, "
                            f"{prev_span.label!r})"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                        details={
                            "span": span.to_dict(),
                            "overlaps_with": prev_span.to_dict(),
                        },
                    )
                )

            if span.end > active_end:
                active_end = span.end
                active_span = (span_idx, span)

    stats = compute_span_stats(
        documents,
        tokenizer=tokenizer,
        min_label_count=min_label_count,
    )
    diagnostics.extend(
        _build_distribution_diagnostics(
            stats,
            imbalance_threshold=imbalance_threshold,
            min_label_count=min_label_count,
        )
    )

    error_count = sum(1 for d in diagnostics if d.severity == "error")
    warning_count = sum(1 for d in diagnostics if d.severity == "warning")
    return ValidationReport(
        source_format="jsonl",
        scheme="char-spans",
        valid=error_count == 0,
        error_count=error_count,
        warning_count=warning_count,
        diagnostics=diagnostics,
        stats=stats,
    )
