"""End-to-end tests for the bio-tag-validator CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bio_tag_validator.cli import main


def test_cli_validate_conll_pass_and_fail_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    valid_file = tmp_path / "valid.conll"
    valid_file.write_text("Ada B-PER\nLovelace I-PER\nin O\nLondon B-LOC\n", encoding="utf-8")

    code = main(["validate", str(valid_file), "--min-label-count", "1", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["error_count"] == 0
    assert payload["stats"]["entity_counts"] == {"LOC": 1, "PER": 1}

    invalid_file = tmp_path / "invalid.conll"
    invalid_file.write_text("Hello O\nWorld I-LOC\nAcme B-ORG\nBob I-PER\n", encoding="utf-8")

    code = main(["validate", str(invalid_file), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False
    diag_codes = {d["code"] for d in payload["diagnostics"]}
    assert "ILLEGAL_O_TO_I" in diag_codes
    assert "TYPE_MISMATCH_I" in diag_codes


def test_cli_validate_strict_warnings_and_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Valid tags, but rare label warning triggers exit 1 under --strict-warnings
    conll_file = tmp_path / "rare.conll"
    conll_file.write_text("Ada B-PER\nworks O\n", encoding="utf-8")
    assert main(["validate", str(conll_file), "--min-label-count", "5"]) == 0
    capsys.readouterr()
    assert main(["validate", str(conll_file), "--min-label-count", "5", "--strict-warnings"]) == 1
    out = capsys.readouterr().out
    assert "RARE_LABEL" in out

    # Invalid span JSONL
    jsonl_file = tmp_path / "bad.jsonl"
    jsonl_file.write_text(
        '{"text": "New York", "spans": [{"start": 0, "end": 4, "label": "LOC"}, '
        '{"start": 2, "end": 8, "label": "LOC"}]}\n',
        encoding="utf-8",
    )
    assert main(["validate", str(jsonl_file), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    codes = {d["code"] for d in payload["diagnostics"]}
    assert "TRAILING_WHITESPACE_SPAN" in codes
    assert "OVERLAPPING_SPAN" in codes


def test_cli_convert_pipeline_bio_bioes_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_bio = tmp_path / "train.conll"
    src_bio.write_text("Ada B-PER\nLovelace I-PER\nin O\nLondon B-LOC\n", encoding="utf-8")
    out_bioes = tmp_path / "train.bioes"
    out_jsonl = tmp_path / "train.jsonl"
    out_bio = tmp_path / "roundtrip.conll"

    assert main(["convert", str(src_bio), "--to", "bioes", "-o", str(out_bioes), "--strict"]) == 0
    assert out_bioes.read_text(encoding="utf-8") == (
        "Ada B-PER\nLovelace E-PER\nin O\nLondon S-LOC\n"
    )

    assert main(["convert", str(out_bioes), "--to", "jsonl", "-o", str(out_jsonl)]) == 0
    assert main(["convert", str(out_jsonl), "--to", "bio", "-o", str(out_bio), "--strict"]) == 0
    assert out_bio.read_text(encoding="utf-8") == src_bio.read_text(encoding="utf-8")
    capsys.readouterr()


def test_cli_convert_jsonl_strict_fails_on_alignment_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_jsonl = tmp_path / "drift.jsonl"
    bad_jsonl.write_text(
        '{"text": "Berliners", "spans": [{"start": 0, "end": 6, "label": "LOC"}]}\n',
        encoding="utf-8",
    )
    code = main(["convert", str(bad_jsonl), "--to", "bio", "--alignment", "strict", "--strict"])
    assert code == 1
    captured = capsys.readouterr()
    assert "TOKEN_ALIGNMENT_DRIFT" in captured.err


def test_cli_evaluate_and_min_f1_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gold = tmp_path / "gold.conll"
    pred = tmp_path / "pred.conll"
    gold.write_text("Ada B-PER\nLovelace I-PER\nin O\nLondon B-LOC\n", encoding="utf-8")
    pred.write_text("Ada B-PER\nLovelace I-PER\nin O\nLondon B-ORG\n", encoding="utf-8")

    # Micro F1 = 0.50 -> passes min-f1 0.40, fails min-f1 0.80
    assert main(["evaluate", str(gold), str(pred), "--min-f1", "0.4", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["micro"]["f1"] == pytest.approx(0.5)

    assert main(["evaluate", str(gold), str(pred), "--min-f1", "0.8"]) == 1
    captured = capsys.readouterr()
    assert "micro avg" in captured.out
    assert "below required threshold" in captured.err


def test_cli_stats_and_missing_file_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "data.jsonl"
    src.write_text(
        '{"text": "Berlin and Paris", "spans": ['
        '{"start": 0, "end": 6, "label": "LOC"}, '
        '{"start": 11, "end": 16, "label": "LOC"}]}\n',
        encoding="utf-8",
    )
    assert main(["stats", str(src)]) == 0
    out = capsys.readouterr().out
    assert "Entities:           2" in out
    assert "LOC" in out

    missing = tmp_path / "does_not_exist.conll"
    assert main(["validate", str(missing)]) == 2
    assert "Input file not found" in capsys.readouterr().err
