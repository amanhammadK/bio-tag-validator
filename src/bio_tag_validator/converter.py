"""Converters between CoNLL BIO, CoNLL BIOES, and character-offset span JSONL."""

from __future__ import annotations

import re
from collections.abc import Sequence

from bio_tag_validator.models import (
    CharSpan,
    Diagnostic,
    Sentence,
    SpanDocument,
    Token,
    TokenEntity,
)
from bio_tag_validator.parsers import detect_scheme, split_tag

_WORDPUNCT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\S+")


def tokenize_with_offsets(text: str, mode: str = "wordpunct") -> list[tuple[str, int, int]]:
    """Tokenize text deterministically, returning (token_text, char_start, char_end)."""
    if mode == "wordpunct":
        pattern = _WORDPUNCT_RE
    elif mode == "whitespace":
        pattern = _WHITESPACE_RE
    else:
        raise ValueError(
            f"Unsupported tokenizer mode {mode!r}; expected 'wordpunct' or 'whitespace'"
        )
    return [(match.group(0), match.start(), match.end()) for match in pattern.finditer(text)]


def _infer_tag_scheme(tags: Sequence[str], scheme: str) -> str:
    if scheme in {"bio", "bioes"}:
        return scheme
    if scheme != "auto":
        raise ValueError(f"Unsupported scheme {scheme!r}; expected 'auto', 'bio', or 'bioes'")
    for tag in tags:
        prefix, _ = split_tag(tag)
        if prefix in {"E", "S"}:
            return "bioes"
    return "bio"


def extract_entities(
    tags: Sequence[str],
    scheme: str = "auto",
    strict: bool = False,
    tokens: Sequence[str] | None = None,
) -> list[TokenEntity]:
    """Extract token-level entities following CoNLL seqeval semantics.

    When strict=False (default CoNLL seqeval / conlleval behavior):
      - Orphan I-X or E-X starts/closes a chunk rather than being dropped.
      - Type changes inside a chunk close the previous entity and open a new one.
      - Unclosed B-X/I-X chunks in BIOES are still flushed at boundaries.

    When strict=True (seqeval strict mode):
      - BIO requires every entity to begin with B-X followed by zero or more I-X.
      - BIOES requires S-X for single tokens and B-X (I-X)* E-X for multi-token spans.
    """
    resolved = _infer_tag_scheme(tags, scheme)
    entities: list[TokenEntity] = []

    def make_entity(label: str, start: int, end: int) -> TokenEntity:
        tok_slice = tuple(tokens[start:end]) if tokens is not None else ()
        return TokenEntity(label=label, start=start, end=end, tokens=tok_slice)

    open_label: str | None = None
    open_start: int = -1

    for idx, tag in enumerate(tags):
        prefix, label = split_tag(tag)

        if prefix == "O" or not label:
            if open_label is not None and (resolved == "bio" or not strict):
                entities.append(make_entity(open_label, open_start, idx))
            open_label = None
            open_start = -1
            continue

        if resolved == "bio":
            if prefix == "B":
                if open_label is not None:
                    entities.append(make_entity(open_label, open_start, idx))
                open_label = label
                open_start = idx
            elif prefix == "I":
                if open_label == label:
                    continue
                if open_label is not None:
                    entities.append(make_entity(open_label, open_start, idx))
                if strict:
                    open_label = None
                    open_start = -1
                else:
                    open_label = label
                    open_start = idx
            else:
                if open_label is not None:
                    entities.append(make_entity(open_label, open_start, idx))
                open_label = None
                open_start = -1
        else:
            # BIOES decoding
            if prefix == "S":
                if open_label is not None and not strict:
                    entities.append(make_entity(open_label, open_start, idx))
                open_label = None
                open_start = -1
                entities.append(make_entity(label, idx, idx + 1))
            elif prefix == "B":
                if open_label is not None and not strict:
                    entities.append(make_entity(open_label, open_start, idx))
                open_label = label
                open_start = idx
            elif prefix == "I":
                if open_label == label:
                    continue
                if open_label is not None and not strict:
                    entities.append(make_entity(open_label, open_start, idx))
                if strict:
                    open_label = None
                    open_start = -1
                else:
                    open_label = label
                    open_start = idx
            elif prefix == "E":
                if open_label == label:
                    entities.append(make_entity(label, open_start, idx + 1))
                    open_label = None
                    open_start = -1
                else:
                    if open_label is not None and not strict:
                        entities.append(make_entity(open_label, open_start, idx))
                    open_label = None
                    open_start = -1
                    if not strict:
                        entities.append(make_entity(label, idx, idx + 1))
            else:
                if open_label is not None and not strict:
                    entities.append(make_entity(open_label, open_start, idx))
                open_label = None
                open_start = -1

    if open_label is not None and (resolved == "bio" or not strict):
        entities.append(make_entity(open_label, open_start, len(tags)))

    return entities


def encode_entities(
    num_tokens: int,
    entities: Sequence[TokenEntity],
    scheme: str = "bio",
) -> list[str]:
    """Encode non-overlapping TokenEntity objects into BIO or BIOES tags."""
    if scheme not in {"bio", "bioes"}:
        raise ValueError(f"Unsupported target scheme {scheme!r}; expected 'bio' or 'bioes'")
    tags = ["O"] * num_tokens
    for ent in entities:
        if ent.start < 0 or ent.end > num_tokens or ent.start >= ent.end:
            continue
        length = ent.end - ent.start
        if scheme == "bio":
            tags[ent.start] = f"B-{ent.label}"
            for pos in range(ent.start + 1, ent.end):
                tags[pos] = f"I-{ent.label}"
        else:
            if length == 1:
                tags[ent.start] = f"S-{ent.label}"
            else:
                tags[ent.start] = f"B-{ent.label}"
                for pos in range(ent.start + 1, ent.end - 1):
                    tags[pos] = f"I-{ent.label}"
                tags[ent.end - 1] = f"E-{ent.label}"
    return tags


def bio_to_bioes(tags: Sequence[str], strict: bool = False) -> list[str]:
    """Convert a BIO tag sequence to BIOES."""
    if strict:
        _assert_valid_sequence(tags, scheme="bio")
    entities = extract_entities(tags, scheme="bio", strict=strict)
    return encode_entities(len(tags), entities, scheme="bioes")


def bioes_to_bio(tags: Sequence[str], strict: bool = False) -> list[str]:
    """Convert a BIOES tag sequence to BIO."""
    if strict:
        _assert_valid_sequence(tags, scheme="bioes")
    entities = extract_entities(tags, scheme="bioes", strict=strict)
    return encode_entities(len(tags), entities, scheme="bio")


def _assert_valid_sequence(tags: Sequence[str], scheme: str) -> None:
    """Validate a single tag sequence strictly before conversion."""
    prev_prefix: str | None = None
    prev_label: str | None = None
    for idx, tag in enumerate(tags):
        prefix, label = split_tag(tag)
        if tag == "O":
            if scheme == "bioes" and prev_prefix in {"B", "I"}:
                raise ValueError(f"Unclosed BIOES entity before 'O' at index {idx}")
            prev_prefix, prev_label = "O", None
            continue
        valid_prefixes = {"B", "I"} if scheme == "bio" else {"B", "I", "E", "S"}
        if prefix not in valid_prefixes or not label:
            raise ValueError(f"Invalid {scheme.upper()} tag {tag!r} at index {idx}")
        if prefix in {"I", "E"}:
            if prev_prefix not in {"B", "I"} or prev_label != label:
                raise ValueError(
                    f"Illegal transition to {tag!r} at index {idx} "
                    f"(previous: {prev_prefix}-{prev_label})"
                )
        elif prefix in {"B", "S"} and scheme == "bioes" and prev_prefix in {"B", "I"}:
            raise ValueError(f"Unclosed BIOES entity before {tag!r} at index {idx}")
        prev_prefix, prev_label = prefix, label

    if scheme == "bioes" and prev_prefix in {"B", "I"}:
        raise ValueError(f"Unclosed BIOES entity at end of sequence ({prev_prefix}-{prev_label})")


def convert_conll_scheme(
    sentences: Sequence[Sentence],
    target_scheme: str,
    source_scheme: str = "auto",
    strict: bool = False,
) -> list[Sentence]:
    """Convert all sentences in a CoNLL corpus between BIO and BIOES."""
    if target_scheme not in {"bio", "bioes"}:
        raise ValueError(f"Unsupported target scheme {target_scheme!r}; expected 'bio' or 'bioes'")
    resolved_source = detect_scheme(sentences) if source_scheme == "auto" else source_scheme
    if resolved_source not in {"bio", "bioes"}:
        raise ValueError(f"Unsupported source scheme {source_scheme!r}")

    converted: list[Sentence] = []
    for sentence in sentences:
        tags = sentence.tags
        if resolved_source == target_scheme:
            if strict:
                _assert_valid_sequence(tags, scheme=resolved_source)
            new_tags = list(tags)
        elif target_scheme == "bioes":
            new_tags = bio_to_bioes(tags, strict=strict)
        else:
            new_tags = bioes_to_bio(tags, strict=strict)

        new_tokens = [
            Token(
                text=tok.text,
                tag=new_tag,
                line_number=tok.line_number,
                columns=tok.columns,
            )
            for tok, new_tag in zip(sentence.tokens, new_tags, strict=True)
        ]
        converted.append(
            Sentence(
                index=sentence.index,
                tokens=new_tokens,
                doc_id=sentence.doc_id,
                start_line=sentence.start_line,
            )
        )
    return converted


def conll_to_spans(
    sentences: Sequence[Sentence],
    scheme: str = "auto",
    strict: bool = False,
    joiner: str = " ",
) -> list[SpanDocument]:
    """Convert CoNLL sentences into character-offset SpanDocuments."""
    resolved = detect_scheme(sentences) if scheme == "auto" else scheme
    documents: list[SpanDocument] = []

    for sentence in sentences:
        pieces: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        cursor = 0
        for idx, token in enumerate(sentence.tokens):
            if idx > 0:
                pieces.append(joiner)
                cursor += len(joiner)
            starts.append(cursor)
            pieces.append(token.text)
            cursor += len(token.text)
            ends.append(cursor)

        text = "".join(pieces)
        entities = extract_entities(
            sentence.tags,
            scheme=resolved,
            strict=strict,
            tokens=sentence.texts,
        )
        spans = [
            CharSpan(start=starts[ent.start], end=ends[ent.end - 1], label=ent.label)
            for ent in entities
        ]
        documents.append(
            SpanDocument(
                index=sentence.index,
                text=text,
                spans=spans,
                line_number=sentence.start_line,
                doc_id=sentence.doc_id,
            )
        )

    return documents


def spans_to_conll(
    documents: Sequence[SpanDocument],
    target_scheme: str = "bio",
    tokenizer: str = "wordpunct",
    alignment: str = "strict",
) -> tuple[list[Sentence], list[Diagnostic]]:
    """Convert character-offset SpanDocuments to CoNLL BIO or BIOES sentences.

    alignment:
      - 'strict': spans whose boundaries do not match token boundaries are skipped with error.
      - 'expand': spans are expanded to cover partially overlapping boundary tokens with warning.
    """
    if target_scheme not in {"bio", "bioes"}:
        raise ValueError(f"Unsupported target scheme {target_scheme!r}; expected 'bio' or 'bioes'")
    if alignment not in {"strict", "expand"}:
        raise ValueError(f"Unsupported alignment mode {alignment!r}; expected 'strict' or 'expand'")

    sentences: list[Sentence] = []
    diagnostics: list[Diagnostic] = []

    for doc in documents:
        tok_offsets = tokenize_with_offsets(doc.text, mode=tokenizer)
        occupied: set[int] = set()
        token_entities: list[TokenEntity] = []

        for span_idx, span in enumerate(doc.spans):
            if span.end <= span.start or span.start < 0 or span.end > len(doc.text):
                diagnostics.append(
                    Diagnostic(
                        code="INVALID_SPAN_RANGE",
                        severity="error",
                        message=(
                            f"Document {doc.index} span[{span_idx}] ({span.start}, {span.end}, "
                            f"{span.label!r}) has invalid bounds for text length {len(doc.text)}"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
                continue

            if not span.label.strip():
                diagnostics.append(
                    Diagnostic(
                        code="EMPTY_LABEL",
                        severity="error",
                        message=f"Document {doc.index} span[{span_idx}] has an empty label",
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
                continue

            matched = [
                tok_i
                for tok_i, (_, t_start, t_end) in enumerate(tok_offsets)
                if t_start < span.end and t_end > span.start
            ]
            if not matched:
                diagnostics.append(
                    Diagnostic(
                        code="SPAN_NO_TOKENS",
                        severity="error",
                        message=(
                            f"Document {doc.index} span[{span_idx}] "
                            f"({span.start}, {span.end}) covers no tokens"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
                continue

            first_tok = matched[0]
            last_tok = matched[-1]
            aligned_start = tok_offsets[first_tok][1]
            aligned_end = tok_offsets[last_tok][2]

            if aligned_start != span.start or aligned_end != span.end:
                if alignment == "strict":
                    diagnostics.append(
                        Diagnostic(
                            code="TOKEN_ALIGNMENT_DRIFT",
                            severity="error",
                            message=(
                                f"Document {doc.index} span[{span_idx}] "
                                f"({span.start}, {span.end}, {doc.text[span.start : span.end]!r}) "
                                f"does not align with token boundaries "
                                f"({aligned_start}, {aligned_end})"
                            ),
                            sentence_index=doc.index,
                            span_index=span_idx,
                            line_number=doc.line_number,
                            details={
                                "span_start": span.start,
                                "span_end": span.end,
                                "token_start": aligned_start,
                                "token_end": aligned_end,
                            },
                        )
                    )
                    continue
                diagnostics.append(
                    Diagnostic(
                        code="TOKEN_ALIGNMENT_EXPANDED",
                        severity="warning",
                        message=(
                            f"Document {doc.index} span[{span_idx}] ({span.start}, {span.end}) "
                            f"expanded to token boundaries ({aligned_start}, {aligned_end})"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )

            span_positions = set(range(first_tok, last_tok + 1))
            if occupied & span_positions:
                diagnostics.append(
                    Diagnostic(
                        code="OVERLAPPING_SPAN",
                        severity="error",
                        message=(
                            f"Document {doc.index} span[{span_idx}] ({span.start}, {span.end}, "
                            f"{span.label!r}) overlaps with an earlier span"
                        ),
                        sentence_index=doc.index,
                        span_index=span_idx,
                        line_number=doc.line_number,
                    )
                )
                continue

            occupied.update(span_positions)
            token_entities.append(
                TokenEntity(
                    label=span.label,
                    start=first_tok,
                    end=last_tok + 1,
                    tokens=tuple(tok_offsets[i][0] for i in range(first_tok, last_tok + 1)),
                )
            )

        tags = encode_entities(len(tok_offsets), token_entities, scheme=target_scheme)
        tokens = [
            Token(text=tok_text, tag=tag, line_number=doc.line_number)
            for (tok_text, _, _), tag in zip(tok_offsets, tags, strict=True)
        ]
        sentences.append(
            Sentence(
                index=doc.index,
                tokens=tokens,
                doc_id=doc.doc_id,
                start_line=doc.line_number,
            )
        )

    return sentences, diagnostics
