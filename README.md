# bio-tag-validator

Zero-dependency NER sequence-labeling corpus validator, converter, and evaluator for CoNLL BIO/BIOES files and character-offset span JSONL datasets.

`bio-tag-validator` catches structural annotation defects before training or evaluation: illegal tag transitions (`O -> I-PER`, `B-ORG -> I-LOC`), malformed or unclosed BIOES sequences, overlapping or zero-length character spans, leading/trailing whitespace and mid-word boundary drift, and severe label distribution imbalance. It also converts between CoNLL BIO, CoNLL BIOES, and character-span JSONL, and computes exact entity-level Precision, Recall, and F1 using CoNLL `seqeval` semantics without third-party runtime dependencies.

## Architecture

```
                     +----------------------------+
 CoNLL (BIO / BIOES) |         parsers.py         | Character-Span JSONL
  (columns, comments,|  parse_conll / parse_span  |  (dict spans or
   -DOCSTART-, TSV)  +-------------+--------------+   [start, end, label])
                                   |
           +-----------------------+-----------------------+
           v                       v                       v
+--------------------+  +---------------------+  +--------------------+
|    validator.py    |  |    converter.py     |  |    evaluator.py    |
| - BIO transitions  |  | - BIO <-> BIOES     |  | - Exact chunk match|
| - BIOES closure    |  | - CoNLL <-> JSONL   |  | - Default & strict |
| - Span geometry    |  | - Token offset align|  |   seqeval scoring  |
| - Whitespace/drift |  |   (strict / expand) |  | - Micro/Macro/Wtd  |
| - Label imbalance  |  +----------+----------+  +---------+----------+
+---------+----------+             |                       |
          |                        v                       |
          +------------->+-------------------+             |
                         |    reporter.py    |<------------+
                         | Text tables / JSON|
                         +-------------------+
```

## Installation

Requires Python 3.10 or newer. No external runtime packages are installed.

```bash
pip install git+https://github.com/amanhammadK/bio-tag-validator.git
```

For local development with test and lint tooling:

```bash
git clone https://github.com/amanhammadK/bio-tag-validator.git
cd bio-tag-validator
pip install -e ".[dev]"
```

## CLI Usage

### 1. Validate CoNLL BIO/BIOES corpora

```bash
bio-tag-validator validate train.conll --scheme bio --allow-labels PER,ORG,LOC,MISC
```

Example output on a corpus with transition errors and label imbalance:

```text
Status:   INVALID (2 error(s), 1 warning(s))
Format:   conll (scheme: bio)
Summary:  12 record(s), 148 token(s), 19 entity(ies)

ERROR   ILLEGAL_O_TO_I [L14 sent=1 tok=2]: Sentence 1 token 2 (line 14): illegal transition O -> I-PER
ERROR   TYPE_MISMATCH_I [L29 sent=3 tok=5]: Sentence 3 token 5 (line 29): illegal type change B-ORG -> I-LOC
WARNING RARE_LABEL: Entity label 'MISC' appears only 1 time(s), below minimum threshold 5
```

Pass `--json` for CI pipelines or `--strict-warnings` to fail with exit code `1` on distribution warnings.

### 2. Validate character-offset span JSONL

```bash
bio-tag-validator validate annotations.jsonl --tokenizer wordpunct
```

Example output catching whitespace boundary errors, mid-word offset drift, and overlapping spans:

```text
Status:   INVALID (3 error(s), 0 warning(s))
Format:   jsonl (scheme: char-spans)
Summary:  1 record(s), 6 token(s), 3 entity(ies)

ERROR   TRAILING_WHITESPACE_SPAN [L1 sent=0 span=0]: Line 1 span[0] (0, 6) ends with whitespace: 'Alice '
ERROR   MID_WORD_BOUNDARY_START [L1 sent=0 span=1]: Line 1 span[1] (19, 22) starts mid-word: 'ork'
ERROR   OVERLAPPING_SPAN [L1 sent=0 span=2]: Line 1 span[2] (4, 13, 'LOC') overlaps with span[0] (0, 6, 'PER')
```

### 3. Convert between BIO, BIOES, and span JSONL

```bash
# CoNLL BIO -> CoNLL BIOES (fail on illegal transitions)
bio-tag-validator convert train.conll --to bioes --strict -o train.bioes

# CoNLL BIOES -> character-offset span JSONL
bio-tag-validator convert train.bioes --to jsonl -o train.jsonl

# Character-offset span JSONL -> CoNLL BIO (strict token alignment)
bio-tag-validator convert train.jsonl --to bio --alignment strict --strict -o roundtrip.conll
```

### 4. Evaluate entity-level Precision, Recall, and F1

Computes exact entity-level metrics following CoNLL `seqeval` semantics (default `conlleval` mode or `--strict` mode), supporting both CoNLL files and span JSONL files:

```bash
bio-tag-validator evaluate gold.conll pred.conll --min-f1 0.85
```

Example output:

```text
Format: conll | Scheme: bio | Mode: default (conlleval)
Records: 200 | Gold entities: 412 | Pred entities: 405

              precision     recall   f1-score   support
-------------------------------------------------------
LOC              0.9120     0.8976     0.9048       127
MISC             0.8182     0.7826     0.8000        46
ORG              0.8750     0.8889     0.8819       108
PER              0.9457     0.9313     0.9385       131
-------------------------------------------------------
micro avg        0.9037     0.8883     0.8960       412
macro avg        0.8877     0.8751     0.8813       412
weighted avg     0.9038     0.8883     0.8959       412
```

### 5. Inspect corpus label distribution

```bash
bio-tag-validator stats train.conll --min-label-count 5
```

## Subcommand Reference

| Subcommand | Purpose | Key Flags | Exit Codes |
| :--- | :--- | :--- | :--- |
| `validate <input>` | Check BIO/BIOES transitions, BIOES closure, span bounds/overlaps, alignment drift, and imbalance | `--format {auto,conll,jsonl}`, `--scheme {auto,bio,bioes}`, `--allow-labels`, `--imbalance-threshold`, `--min-label-count`, `--tokenizer`, `--no-token-alignment`, `--strict-warnings`, `--json` | `0` valid, `1` errors (or warnings with `--strict-warnings`), `2` I/O or CLI error |
| `convert <input>` | Convert between CoNLL BIO, CoNLL BIOES, and character-span JSONL | `--from {auto,conll,jsonl}`, `--to {bio,bioes,jsonl}`, `--source-scheme`, `-o/--output`, `--tokenizer {wordpunct,whitespace}`, `--alignment {strict,expand}`, `--strict` | `0` success, `1` strict conversion error, `2` I/O or CLI error |
| `evaluate <gold> <pred>` | Compute exact entity-level P/R/F1 (micro, macro, weighted, per-label) | `--format {auto,conll,jsonl}`, `--scheme {auto,bio,bioes}`, `--strict`, `--min-f1`, `--json` | `0` success, `1` micro F1 below `--min-f1`, `2` mismatch or I/O error |
| `stats <input>` | Summarize record/token/entity counts, O-tag ratio, mean entity length, and imbalance ratio | `--format {auto,conll,jsonl}`, `--scheme`, `--min-label-count`, `--json` | `0` success, `2` I/O or CLI error |

All CoNLL subcommands also accept `--token-col` (default `0`), `--tag-col` (default `-1`), and `--delimiter` (default whitespace; pass `"\t"` for TSV).

## Python API

```python
from bio_tag_validator import (
    bio_to_bioes,
    evaluate_sequences,
    parse_conll,
    validate_conll,
)

sentences, parse_diags = parse_conll("Ada B-PER\nLovelace I-PER\nin O\nLondon B-LOC\n")
report = validate_conll(sentences, scheme="bio", parse_diagnostics=parse_diags)
assert report.valid

bioes_tags = bio_to_bioes(sentences[0].tags, strict=True)
# ['B-PER', 'E-PER', 'O', 'S-LOC']

scores = evaluate_sequences(
    [["B-PER", "I-PER", "O", "B-LOC"]],
    [["B-PER", "I-PER", "O", "B-ORG"]],
)
print(round(scores.micro.f1, 4))  # 0.5
```

## Development and Testing

```bash
ruff format --check src tests
ruff check src tests
pytest -q
python -m bio_tag_validator --help
```

## License

MIT License. See [LICENSE](LICENSE).
