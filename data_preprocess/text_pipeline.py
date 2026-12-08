#!/usr/bin/env python3
"""Reproducible clinical-text preprocessing from supplied ``step1.json`` files.

This module deliberately starts at ``step1.json``.  It does not read treatment
prescription PDFs and makes no claim about how those JSON files were produced
or clinically reviewed.

The retained historical pipeline had three downstream operations:

1. normalize ten Chinese treatment-plan fields with deterministic rules;
2. map the resulting categories to canonical English clinical phrases; and
3. independently encode every phrase with PubMedBERT's last-layer ``[CLS]``
   vector, producing one ``[10, 768]`` tensor per case.

Run ``python data_preprocess/text_pipeline.py --help`` for the two-stage CLI.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


HISTORICAL_CHECKPOINT = (
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
)
EXPECTED_HIDDEN_SIZE = 768
DEFAULT_MAX_LENGTH = 512

# This order is shared by the historical English conversion and PubMedBERT
# scripts and is the row order consumed by DentalDataset.
FIELD_ORDER: tuple[str, ...] = (
    "中线",
    "后牙反牙合或锁牙合",
    "唇倾-上颌",
    "唇倾-下颌",
    "扩弓-上颌",
    "扩弓-下颌",
    "矢状向关系-右",
    "矢状向关系-左",
    "覆牙合",
    "覆盖",
)

# Canonical category-to-English mapping from the historical
# change_to_embedding.py conversion script. Tuple keys avoid
# collisions between fields that share Chinese category names.
CANONICAL_ENGLISH: dict[tuple[str, str], str] = {
    ("中线", "看排齐之后"): "Re-evaluate midline after alignment",
    ("中线", "改善"): "Improve dental midline",
    ("中线", "维持现状"): "Maintain dental midline",
    ("后牙反牙合或锁牙合", "纠正"): "Correct posterior crossbite or scissor bite",
    ("后牙反牙合或锁牙合", "不纠正"): "Do not correct posterior crossbite",
    ("唇倾-上颌", "无"): "Normal upper incisor inclination",
    ("唇倾-上颌", "根据需要"): "Proclinate upper incisors as needed",
    ("唇倾-上颌", "首选"): "Upper incisor proclination preferred",
    ("唇倾-下颌", "根据需要"): "Proclinate lower incisors as needed",
    ("唇倾-下颌", "无"): "Normal lower incisor inclination",
    ("唇倾-下颌", "首选"): "Lower incisor proclination preferred",
    ("扩弓-上颌", "根据需要"): "Maxillary expansion as needed",
    ("扩弓-上颌", "无"): "No maxillary expansion",
    ("扩弓-上颌", "首选"): "Maxillary expansion preferred",
    ("扩弓-下颌", "根据需要"): "Mandibular expansion as needed",
    ("扩弓-下颌", "无"): "No mandibular expansion",
    ("扩弓-下颌", "首选"): "Mandibular expansion preferred",
    ("矢状向关系-右", "维持现状"): "Maintain right molar relationship",
    ("矢状向关系-右", "改善尖牙和磨牙关系"): (
        "Improve right canine and molar relationship"
    ),
    ("矢状向关系-右", "纠正至I类关系"): (
        "Correct right side to Class I relationship"
    ),
    ("矢状向关系-右", "改善尖牙关系"): "Improve right canine relationship",
    ("矢状向关系-左", "维持现状"): "Maintain left molar relationship",
    ("矢状向关系-左", "改善尖牙和磨牙关系"): (
        "Improve left canine and molar relationship"
    ),
    ("矢状向关系-左", "纠正至I类关系"): (
        "Correct left side to Class I relationship"
    ),
    ("矢状向关系-左", "改善尖牙关系"): "Improve left canine relationship",
    ("覆牙合", "看排齐之后"): "Re-evaluate overbite after alignment",
    ("覆牙合", "改善"): "Improve overbite",
    ("覆牙合", "维持现状"): "Maintain overbite",
    ("覆盖", "看排齐之后"): "Re-evaluate overjet after alignment",
    ("覆盖", "改善"): "Improve overjet",
    ("覆盖", "维持现状"): "Maintain overjet",
}

_SAFE_PID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAGITTAL_SIDE = {
    "左": "矢状向关系-左",
    "右": "矢状向关系-右",
}


class TextPipelineError(ValueError):
    """Raised when an input cannot be processed without silent assumptions."""


class PipelineRunError(RuntimeError):
    """Raised after a failure manifest has been written for a batch."""


class _ArtifactTransactionError(RuntimeError):
    """A staged artifact batch failed, after attempting to restore its inputs."""

    def __init__(
        self,
        phase: str,
        cause: Exception,
        rollback_errors: Sequence[str] = (),
    ) -> None:
        self.phase = phase
        self.cause = cause
        self.rollback_errors = tuple(rollback_errors)
        self.rollback_complete = not self.rollback_errors
        detail = f"{phase}: {type(cause).__name__}: {cause}"
        if self.rollback_errors:
            detail += "; rollback errors: " + "; ".join(self.rollback_errors)
        super().__init__(detail)


@dataclass(frozen=True)
class CaseInput:
    """An output case ID and the explicitly selected ``step1.json`` source."""

    pid: str
    step1_json: Path


@dataclass(frozen=True)
class _PendingArtifact:
    """One final path and a callback that serializes it to a staging path."""

    destination: Path
    write_staged: Callable[[Path], None]


def _nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TextPipelineError(f"{field}: expected a non-empty string")
    if value.strip().upper() == "FAIL":
        raise TextPipelineError(f"{field}: explicit FAIL value is not allowed")
    return value.strip()


def classify_sagittal(value: Any, field: str) -> str:
    """Apply the historical sagittal keyword priority to one side."""
    text = _nonempty_text(value, field)
    if "纠正至I类" in text or "I类关系" in text:
        return "纠正至I类关系"
    if any(token in text for token in ("改善尖牙和磨牙", "改善尖牙、磨牙", "改善尖牙 & 磨牙", "改善尖牙&磨牙")):
        return "改善尖牙和磨牙关系"
    if "改善尖牙" in text and "磨牙" not in text:
        return "改善尖牙关系"
    if "维持现状" in text or "维持" in text:
        return "维持现状"
    raise TextPipelineError(f"{field}: unsupported sagittal value {text!r}")


def classify_overbite_midline(value: Any, field: str) -> str:
    """Normalize overjet, overbite, or midline text."""
    text = _nonempty_text(value, field)
    if "看排齐之后" in text or "排齐之后" in text:
        return "看排齐之后"
    if any(token in text for token in ("改善", "矫正", "调整", "纠正", "压低", "伸长")):
        return "改善"
    if "维持现状" in text or "维持" in text:
        return "维持现状"
    raise TextPipelineError(f"{field}: unsupported value {text!r}")


def classify_expansion_labial(value: Any, field: str) -> str:
    """Normalize expansion or incisor-proclination text."""
    text = _nonempty_text(value, field)
    if "首选" in text or "优先" in text:
        return "首选"
    if "根据需要" in text or "按需" in text or "根据" in text:
        return "根据需要"
    if "无" in text or "不" in text:
        return "无"
    raise TextPipelineError(f"{field}: unsupported value {text!r}")


def classify_posterior_crossbite(value: Any) -> str:
    """Normalize posterior crossbite/scissor-bite instructions.

    Negative phrases are checked before ``"纠正"``.  The historical script did
    the reverse, so the literal phrase ``"不纠正"`` was accidentally treated as
    positive because it contains the substring ``"纠正"``.
    """
    field = "后牙反牙合或锁牙合"
    text = _nonempty_text(value, field)
    if "不纠正" in text or "维持" in text or "无" in text:
        return "不纠正"
    if "纠正" in text:
        return "纠正"
    raise TextPipelineError(f"{field}: unsupported value {text!r}")


def parse_crowding_info(value: Any, jaw: str) -> tuple[str, str]:
    """Extract expansion and labial-inclination categories for one jaw.

    The historical rule searched a ten-item window starting at the first list
    element mentioning the jaw.  This implementation retains that window but
    requires both markers and values instead of silently substituting ``"无"``.
    """
    source_field = "间隙和拥挤 - 拥挤"
    if not isinstance(value, list) or not value:
        raise TextPipelineError(f"{source_field}: expected a non-empty list")
    if any(not isinstance(item, str) for item in value):
        raise TextPipelineError(f"{source_field}: every list item must be a string")

    start = next(
        (
            index
            for index, item in enumerate(value)
            if f"解除{jaw}拥挤" in item or jaw in item
        ),
        None,
    )
    if start is None:
        raise TextPipelineError(f"{source_field}: no {jaw} section found")

    expansion: str | None = None
    labial: str | None = None
    window_end = min(start + 10, len(value))
    for index in range(start, window_end):
        item = value[index]
        if "扩弓" in item:
            if index + 1 >= len(value):
                raise TextPipelineError(f"扩弓-{jaw}: marker has no following value")
            expansion = classify_expansion_labial(value[index + 1], f"扩弓-{jaw}")
        if "唇倾" in item:
            if index + 1 >= len(value):
                raise TextPipelineError(f"唇倾-{jaw}: marker has no following value")
            labial = classify_expansion_labial(value[index + 1], f"唇倾-{jaw}")

    if expansion is None:
        raise TextPipelineError(f"扩弓-{jaw}: marker not found in the historical 10-item window")
    if labial is None:
        raise TextPipelineError(f"唇倾-{jaw}: marker not found in the historical 10-item window")
    return expansion, labial


def normalize_step1(step1: Mapping[str, Any]) -> dict[str, str]:
    """Convert one supplied ``step1.json`` object to ten strict categories."""
    if not isinstance(step1, Mapping):
        raise TextPipelineError("step1.json root must be a JSON object")

    sagittal = _nonempty_text(step1.get("矢状向关系"), "矢状向关系")
    sagittal_values: dict[str, str] = {}
    for side, output_field in _SAGITTAL_SIDE.items():
        match = re.search(rf"{side}[:：]\s*([^\n]+)", sagittal)
        if match is None:
            raise TextPipelineError(f"矢状向关系: missing {side} side")
        sagittal_values[output_field] = classify_sagittal(match.group(1), output_field)

    crowding = step1.get("间隙和拥挤 - 拥挤")
    expansion_upper, labial_upper = parse_crowding_info(crowding, "上颌")
    expansion_lower, labial_lower = parse_crowding_info(crowding, "下颌")

    # Construct in exactly the row order used by the embedding tensor.
    return {
        "中线": classify_overbite_midline(step1.get("中线"), "中线"),
        "后牙反牙合或锁牙合": classify_posterior_crossbite(
            step1.get("后牙反牙合或锁牙合")
        ),
        "唇倾-上颌": labial_upper,
        "唇倾-下颌": labial_lower,
        "扩弓-上颌": expansion_upper,
        "扩弓-下颌": expansion_lower,
        "矢状向关系-右": sagittal_values["矢状向关系-右"],
        "矢状向关系-左": sagittal_values["矢状向关系-左"],
        "覆牙合": classify_overbite_midline(step1.get("覆牙合"), "覆牙合"),
        "覆盖": classify_overbite_midline(step1.get("覆盖"), "覆盖"),
    }


def categories_to_english(categories: Mapping[str, Any]) -> dict[str, str]:
    """Map a complete ten-field category record to canonical English phrases."""
    if not isinstance(categories, Mapping):
        raise TextPipelineError("categorical record must be a JSON object")
    if categories.get("_FAIL_ITEMS"):
        raise TextPipelineError("categorical record contains _FAIL_ITEMS")

    english: dict[str, str] = {}
    for field in FIELD_ORDER:
        category = _nonempty_text(categories.get(field), field)
        phrase = CANONICAL_ENGLISH.get((field, category))
        if phrase is None:
            raise TextPipelineError(
                f"{field}: no canonical English mapping for category {category!r}"
            )
        english[field] = phrase
    return english


def validate_english_record(record: Mapping[str, Any]) -> dict[str, str]:
    """Validate and order one already-translated record before encoding."""
    if not isinstance(record, Mapping):
        raise TextPipelineError("English record must be a JSON object")
    allowed_phrases = {
        field: {
            phrase
            for (mapped_field, _), phrase in CANONICAL_ENGLISH.items()
            if mapped_field == field
        }
        for field in FIELD_ORDER
    }
    result: dict[str, str] = {}
    for field in FIELD_ORDER:
        phrase = _nonempty_text(record.get(field), field)
        if phrase not in allowed_phrases[field]:
            raise TextPipelineError(
                f"{field}: phrase is not in the frozen canonical mapping: {phrase!r}"
            )
        result[field] = phrase
    return result


def encode_english_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    model: Any,
    *,
    device: Any,
    max_length: int = DEFAULT_MAX_LENGTH,
    expected_hidden_size: int = EXPECTED_HIDDEN_SIZE,
):
    """Encode ten phrases independently and return a CPU float ``[10, 768]`` tensor."""
    if max_length <= 0:
        raise TextPipelineError("max_length must be positive")
    if expected_hidden_size <= 0:
        raise TextPipelineError("expected_hidden_size must be positive")

    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for the embed stage") from error

    english = validate_english_record(record)
    embeddings = []
    for field in FIELD_ORDER:
        inputs = tokenizer(
            english[field],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        if not isinstance(inputs, Mapping) or not inputs:
            raise TextPipelineError(f"{field}: tokenizer returned no model inputs")
        inputs = {
            name: tensor.to(device) if hasattr(tensor, "to") else tensor
            for name, tensor in inputs.items()
        }
        with torch.no_grad():
            outputs = model(**inputs)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None or hidden.ndim != 3 or hidden.shape[0] != 1:
            raise TextPipelineError(
                f"{field}: model must return last_hidden_state shaped [1, tokens, hidden]"
            )
        cls_embedding = hidden[0, 0, :]
        if tuple(cls_embedding.shape) != (expected_hidden_size,):
            raise TextPipelineError(
                f"{field}: expected [CLS] size {expected_hidden_size}, "
                f"got {tuple(cls_embedding.shape)}"
            )
        embeddings.append(cls_embedding.detach().to(device="cpu", dtype=torch.float32))

    result = torch.stack(embeddings, dim=0)
    expected_shape = (len(FIELD_ORDER), expected_hidden_size)
    if tuple(result.shape) != expected_shape:
        raise TextPipelineError(
            f"expected embedding shape {expected_shape}, got {tuple(result.shape)}"
        )
    return result


def _validate_pid(pid: str) -> str:
    value = pid.strip()
    if not _SAFE_PID.fullmatch(value):
        raise TextPipelineError(
            f"invalid pid {pid!r}; use letters, numbers, '.', '_' or '-' only"
        )
    return value


def discover_case_inputs(step1_root: Path) -> list[CaseInput]:
    """Discover ``<PID>/step1.json`` sources in deterministic PID order."""
    root = step1_root.expanduser().resolve()
    if not root.is_dir():
        raise TextPipelineError(f"step1 root is not a directory: {root}")
    cases = [
        CaseInput(_validate_pid(path.parent.name), path.resolve())
        for path in root.glob("*/step1.json")
        if path.is_file()
    ]
    if not cases:
        raise TextPipelineError(f"no <PID>/step1.json files found under {root}")
    return _unique_sorted_cases(cases)


def load_case_manifest(manifest_path: Path) -> list[CaseInput]:
    """Read explicit ``pid,step1_json`` mappings.

    Relative JSON paths are resolved against the manifest directory.  Mapping
    multiple output PIDs to one JSON is the explicit replacement for the
    historical row-order-based later-stage inheritance.
    """
    path = manifest_path.expanduser().resolve()
    if not path.is_file():
        raise TextPipelineError(f"case manifest does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"pid", "step1_json"}.issubset(reader.fieldnames):
            raise TextPipelineError("case manifest must contain pid,step1_json columns")
        cases = []
        for line_number, row in enumerate(reader, start=2):
            try:
                pid = _validate_pid(row.get("pid") or "")
                source_text = _nonempty_text(row.get("step1_json"), "step1_json")
                source = Path(source_text).expanduser()
                if not source.is_absolute():
                    source = path.parent / source
                cases.append(CaseInput(pid, source.resolve()))
            except TextPipelineError as error:
                raise TextPipelineError(f"{path}:{line_number}: {error}") from error
    if not cases:
        raise TextPipelineError(f"case manifest has no records: {path}")
    return _unique_sorted_cases(cases)


def _unique_sorted_cases(cases: Sequence[CaseInput]) -> list[CaseInput]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for case in cases:
        if case.pid in seen:
            duplicates.add(case.pid)
        seen.add(case.pid)
    if duplicates:
        raise TextPipelineError(f"duplicate pid(s): {', '.join(sorted(duplicates))}")
    return sorted(cases, key=lambda case: case.pid)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _write_bytes(path: Path, content: bytes, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise TextPipelineError(f"output already exists (pass --overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _canonical_path(path: Path) -> Path:
    """Return a non-strict absolute path for destination alias checks."""

    return path.expanduser().resolve(strict=False)


def _validate_distinct_destinations(paths: Sequence[Path]) -> None:
    aliases: dict[Path, list[Path]] = {}
    for path in paths:
        aliases.setdefault(_canonical_path(path), []).append(path)
    duplicates = [values for values in aliases.values() if len(values) > 1]
    if duplicates:
        rendered = "; ".join(
            " = ".join(str(path) for path in values) for values in duplicates
        )
        raise TextPipelineError(f"artifact destinations alias each other: {rendered}")


def _make_sibling_temporary(destination: Path, marker: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.{marker}-",
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(name)


def _remove_created_directories(created: set[Path]) -> None:
    for directory in sorted(created, key=lambda path: len(path.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            pass


def _ensure_parent(destination: Path, created: set[Path]) -> None:
    missing = []
    current = destination.parent
    while not current.exists():
        missing.append(current)
        current = current.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    created.update(missing)


def _publish_artifact_batch(
    artifacts: Sequence[_PendingArtifact],
    *,
    overwrite: bool,
    publish_manifest: Callable[[Mapping[Path, str]], None],
) -> dict[Path, str]:
    """Stage and publish a data batch, rolling it back if any step fails.

    Data artifacts are serialized and hashed before an existing destination is
    touched.  Existing files are then moved to same-directory backups, staged
    files are promoted in order, and ``publish_manifest`` is called last as the
    commit marker.  Any caught staging, backup, promotion, or manifest error
    removes newly promoted files and restores all available backups.

    This is a process-level transaction for ordinary Python/I/O failures.  It
    cannot make a multi-directory update atomic to concurrent readers, nor can
    it recover automatically from process termination or power loss.
    """

    destinations = [artifact.destination for artifact in artifacts]
    _validate_distinct_destinations(destinations)
    for destination in destinations:
        if destination.exists() and not destination.is_file():
            raise TextPipelineError(
                f"artifact destination exists but is not a file: {destination}"
            )
    collisions = [path for path in destinations if path.exists() and not overwrite]
    if collisions:
        raise TextPipelineError(
            "output(s) already exist; pass --overwrite: "
            + ", ".join(str(path) for path in collisions[:5])
        )

    staged: list[tuple[Path, Path]] = []
    backups: dict[Path, Path] = {}
    installed: set[Path] = set()
    created_directories: set[Path] = set()
    hashes: dict[Path, str] = {}
    phase = "staging artifacts"
    try:
        for artifact in artifacts:
            destination = artifact.destination
            _ensure_parent(destination, created_directories)
            temporary = _make_sibling_temporary(destination, "stage")
            staged.append((temporary, destination))
            artifact.write_staged(temporary)
            if not temporary.is_file():
                raise OSError(f"serializer produced no staged file for {destination}")
            hashes[destination] = _sha256(temporary)

        phase = "backing up existing artifacts"
        for _temporary, destination in staged:
            if not destination.exists():
                continue
            backup = _make_sibling_temporary(destination, "backup")
            backup.unlink()
            os.replace(destination, backup)
            backups[destination] = backup

        phase = "promoting staged artifacts"
        for temporary, destination in staged:
            os.replace(temporary, destination)
            installed.add(destination)

        phase = "publishing success manifest"
        publish_manifest(hashes)
    except Exception as error:
        rollback_errors: list[str] = []

        # A restored backup can atomically replace a newly installed file.  New
        # destinations without a backup must instead be removed explicitly.
        for destination in sorted(installed - set(backups), key=str, reverse=True):
            try:
                destination.unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(
                    f"remove new {destination}: {type(rollback_error).__name__}: "
                    f"{rollback_error}"
                )
        for destination, backup in reversed(list(backups.items())):
            if not backup.exists():
                rollback_errors.append(f"backup disappeared before restore: {backup}")
                continue
            try:
                os.replace(backup, destination)
            except OSError as rollback_error:
                rollback_errors.append(
                    f"restore {destination} from {backup}: "
                    f"{type(rollback_error).__name__}: {rollback_error}"
                )

        for temporary, _destination in staged:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(
                    f"remove staged {temporary}: {type(rollback_error).__name__}: "
                    f"{rollback_error}"
                )
        if not rollback_errors:
            for backup in backups.values():
                backup.unlink(missing_ok=True)
        _remove_created_directories(created_directories)
        raise _ArtifactTransactionError(phase, error, rollback_errors) from error

    # Backups are no longer needed after the success manifest is visible.  A
    # cleanup failure may leave a hidden recovery copy, but never a partial data
    # generation, so it must not trigger rollback after the commit marker.
    for backup in backups.values():
        try:
            backup.unlink(missing_ok=True)
        except OSError:
            pass
    return hashes


def _write_transaction_failure_manifest(
    path: Path,
    manifest: dict[str, Any],
    error: _ArtifactTransactionError,
    overwrite: bool,
) -> None:
    manifest["transaction"] = {
        "status": "rolled_back" if error.rollback_complete else "rollback_incomplete",
        "failed_phase": error.phase,
        "error_type": type(error.cause).__name__,
        "error": str(error.cause),
        "rollback_errors": list(error.rollback_errors),
    }
    try:
        # The failure manifest is deliberately outside the data transaction so
        # that it remains writable after data outputs have been restored.
        _write_manifest(path, manifest, overwrite)
    except Exception as manifest_error:
        raise PipelineRunError(
            f"artifact transaction failed and its failure manifest could not be "
            f"written to {path}: {manifest_error}; original failure: {error}"
        ) from error


def _base_manifest(stage: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stage": stage,
        "provenance_boundary": {
            "starts_at": "step1.json",
            "pdf_to_step1_included": False,
            "statement": (
                "step1.json is treated as a supplied input; its PDF extraction, "
                "clinical-item design, and clinical review provenance are not inferred"
            ),
        },
        "field_order": list(FIELD_ORDER),
        "records": [],
    }


def _write_manifest(path: Path, manifest: Mapping[str, Any], overwrite: bool) -> None:
    _write_bytes(path, _json_bytes(manifest), overwrite)


def prepare_cases(
    cases: Sequence[CaseInput],
    *,
    structured_dir: Path,
    english_json: Path,
    manifest_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Normalize and translate cases; write nothing but a manifest on validation failure."""
    if manifest_path.exists() and not overwrite:
        raise TextPipelineError(
            f"manifest already exists (pass --overwrite): {manifest_path}"
        )
    ordered_cases = _unique_sorted_cases(cases)
    manifest = _base_manifest("prepare")
    manifest["parameters"] = {
        "strict_missing_values": True,
        "strict_fail_values": True,
        "case_order": "pid_ascending",
        "later_stage_inheritance": "explicit_only_via_shared_step1_json_path",
    }

    prepared: list[tuple[CaseInput, dict[str, str], dict[str, str], str]] = []
    for case in ordered_cases:
        record: dict[str, Any] = {
            "pid": case.pid,
            "source_step1_json": str(case.step1_json),
        }
        try:
            if not case.step1_json.is_file():
                raise TextPipelineError(f"step1.json does not exist: {case.step1_json}")
            source_hash = _sha256(case.step1_json)
            record["source_sha256"] = source_hash
            with case.step1_json.open("r", encoding="utf-8") as stream:
                source = json.load(stream)
            categories = normalize_step1(source)
            english = categories_to_english(categories)
            record["status"] = "ok"
            prepared.append((case, categories, english, source_hash))
        except (OSError, UnicodeError, json.JSONDecodeError, TextPipelineError) as error:
            record.update(
                {
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        manifest["records"].append(record)

    failure_count = sum(record["status"] == "error" for record in manifest["records"])
    if failure_count:
        for record in manifest["records"]:
            if record["status"] == "ok":
                record["status"] = "validated_not_written"
        manifest["summary"] = {
            "total": len(ordered_cases),
            "succeeded": 0,
            "failed": failure_count,
            "validated_not_written": len(ordered_cases) - failure_count,
        }
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(
            f"prepare rejected {failure_count}/{len(ordered_cases)} cases; "
            f"see {manifest_path}"
        )

    structured_payloads: list[tuple[Path, bytes]] = []
    english_records: list[dict[str, str]] = []
    for case, categories, english, _ in prepared:
        output_path = structured_dir / f"{case.pid}.json"
        content = _json_bytes(categories)
        structured_payloads.append((output_path, content))
        english_records.append({"pid": case.pid, **english})
        manifest_record = next(
            record for record in manifest["records"] if record["pid"] == case.pid
        )
        manifest_record.update(
            {
                "structured_json": str(output_path.resolve()),
                "structured_sha256": hashlib.sha256(content).hexdigest(),
            }
        )

    english_content = _json_bytes(english_records)
    manifest["english_json"] = str(english_json.resolve())
    manifest["english_sha256"] = hashlib.sha256(english_content).hexdigest()

    # Check every destination before writing any data artifact.
    destinations = [path for path, _ in structured_payloads] + [english_json]
    _validate_distinct_destinations([*destinations, manifest_path])
    collisions = [path for path in destinations if path.exists() and not overwrite]
    if collisions:
        for record in manifest["records"]:
            record["status"] = "validated_not_written"
        manifest["summary"] = {
            "total": len(ordered_cases),
            "succeeded": 0,
            "failed": len(ordered_cases),
            "validated_not_written": len(ordered_cases),
            "output_collisions": len(collisions),
        }
        manifest["output_error"] = (
            "output(s) already exist; pass --overwrite: "
            + ", ".join(str(path) for path in collisions[:5])
        )
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(manifest["output_error"])

    artifacts = [
        _PendingArtifact(
            output_path,
            lambda staged, payload=content: staged.write_bytes(payload),
        )
        for output_path, content in structured_payloads
    ]
    artifacts.append(
        _PendingArtifact(
            english_json,
            lambda staged, payload=english_content: staged.write_bytes(payload),
        )
    )

    def publish_success(_hashes: Mapping[Path, str]) -> None:
        manifest["summary"] = {
            "total": len(ordered_cases),
            "succeeded": len(ordered_cases),
            "failed": 0,
        }
        manifest["transaction"] = {"status": "committed"}
        _write_manifest(manifest_path, manifest, overwrite)

    try:
        _publish_artifact_batch(
            artifacts,
            overwrite=overwrite,
            publish_manifest=publish_success,
        )
    except _ArtifactTransactionError as error:
        for record in manifest["records"]:
            record["status"] = "validated_not_written"
        manifest["summary"] = {
            "total": len(ordered_cases),
            "succeeded": 0,
            "failed": len(ordered_cases),
            "validated_not_written": len(ordered_cases),
        }
        _write_transaction_failure_manifest(
            manifest_path, manifest, error, overwrite
        )
        raise PipelineRunError(
            f"prepare artifact transaction failed; see {manifest_path}: {error}"
        ) from error
    return manifest


def _load_english_records(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TextPipelineError(f"cannot read English JSON {path}: {error}") from error
    if not isinstance(raw, list):
        raise TextPipelineError("English JSON root must be a list")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TextPipelineError(f"English JSON record {index} must be an object")
        pid = _validate_pid(str(item.get("pid", "")))
        if pid in seen:
            raise TextPipelineError(f"duplicate pid in English JSON: {pid}")
        seen.add(pid)
        records.append({**item, "pid": pid})
    if not records:
        raise TextPipelineError("English JSON contains no records")
    return sorted(records, key=lambda record: record["pid"])


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _resolved_revision(tokenizer: Any, model: Any) -> str | None:
    candidates = [
        getattr(getattr(model, "config", None), "_commit_hash", None),
        getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        if isinstance(getattr(tokenizer, "init_kwargs", None), dict)
        else None,
    ]
    return next((str(value) for value in candidates if value), None)


def load_pubmedbert(
    checkpoint: str,
    revision: str,
    *,
    device: str,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
):
    """Load an explicitly identified Hugging Face tokenizer/model pair."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "The embed stage requires torch and transformers; install pinned versions"
        ) from error

    if not checkpoint.strip():
        raise TextPipelineError("checkpoint must be explicit and non-empty")
    if not revision.strip():
        raise TextPipelineError("revision must be explicit and non-empty")
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise TextPipelineError(f"CUDA device requested but CUDA is unavailable: {resolved_device}")

    load_options = {
        "revision": revision,
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
    }
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **load_options)
    model = AutoModel.from_pretrained(checkpoint, **load_options)
    model = model.to(torch.device(resolved_device))
    model.eval()
    return tokenizer, model, torch.device(resolved_device)


def embed_cases(
    *,
    english_json: Path,
    output_dir: Path,
    manifest_path: Path,
    checkpoint: str,
    revision: str,
    device: str = "auto",
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = 0,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    overwrite: bool = False,
    tokenizer: Any | None = None,
    model: Any | None = None,
    model_device: Any | None = None,
) -> dict[str, Any]:
    """Validate, encode, and save all cases with a complete run manifest."""
    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("PyTorch is required for the embed stage") from error

    if manifest_path.exists() and not overwrite:
        raise TextPipelineError(
            f"manifest already exists (pass --overwrite): {manifest_path}"
        )
    checkpoint = _nonempty_text(checkpoint, "checkpoint")
    revision = _nonempty_text(revision, "revision")

    manifest = _base_manifest("embed")
    manifest["input_english_json"] = str(english_json.resolve())
    manifest["parameters"] = {
        "checkpoint": checkpoint,
        "requested_revision": revision,
        "device": device,
        "max_length": max_length,
        "pooling": "last_hidden_state[0,0,:]",
        "per_item_encoding": True,
        "expected_shape": [len(FIELD_ORDER), EXPECTED_HIDDEN_SIZE],
        "seed": seed,
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
        "strict_missing_values": True,
        "strict_fail_values": True,
    }
    manifest["software"] = {
        "python": sys.version.split()[0],
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
    }

    try:
        records = _load_english_records(english_json)
        manifest["input_sha256"] = _sha256(english_json)
    except TextPipelineError as error:
        manifest["summary"] = {"total": 0, "succeeded": 0, "failed": 1}
        manifest["input_error"] = str(error)
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(f"embed input validation failed; see {manifest_path}") from error

    validated: list[dict[str, str]] = []
    for record in records:
        manifest_record: dict[str, Any] = {"pid": record["pid"]}
        try:
            english = validate_english_record(record)
            validated.append({"pid": record["pid"], **english})
            manifest_record["status"] = "validated"
        except TextPipelineError as error:
            manifest_record.update(
                {
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        manifest["records"].append(manifest_record)

    failure_count = sum(record["status"] == "error" for record in manifest["records"])
    if failure_count:
        for record in manifest["records"]:
            if record["status"] == "validated":
                record["status"] = "validated_not_encoded"
        manifest["summary"] = {
            "total": len(records),
            "succeeded": 0,
            "failed": failure_count,
            "validated_not_encoded": len(records) - failure_count,
        }
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(
            f"embed rejected {failure_count}/{len(records)} records; see {manifest_path}"
        )

    destinations = [output_dir / f"{record['pid']}.pt" for record in validated]
    _validate_distinct_destinations([*destinations, manifest_path])
    collisions = [path for path in destinations if path.exists() and not overwrite]
    if collisions:
        for record in manifest["records"]:
            record["status"] = "validated_not_encoded"
        manifest["summary"] = {
            "total": len(records),
            "succeeded": 0,
            "failed": len(records),
            "validated_not_encoded": len(records),
            "output_collisions": len(collisions),
        }
        manifest["output_error"] = (
            "output(s) already exist; pass --overwrite: "
            + ", ".join(str(path) for path in collisions[:5])
        )
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(manifest["output_error"])

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        if tokenizer is None or model is None:
            tokenizer, model, model_device = load_pubmedbert(
                checkpoint,
                revision,
                device=device,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
        elif model_device is None:
            model_device = torch.device("cpu")
        if hasattr(model, "eval"):
            model.eval()
        manifest["parameters"]["resolved_revision"] = _resolved_revision(tokenizer, model)

        encoded: list[tuple[str, Any]] = []
        for record in validated:
            tensor = encode_english_record(
                record,
                tokenizer,
                model,
                device=model_device,
                max_length=max_length,
            )
            encoded.append((record["pid"], tensor))
    except Exception as error:
        for record in manifest["records"]:
            record["status"] = "encoding_failed_not_written"
        manifest["summary"] = {
            "total": len(records),
            "succeeded": 0,
            "failed": len(records),
        }
        manifest["encoding_error"] = {
            "error_type": type(error).__name__,
            "error": str(error),
        }
        _write_manifest(manifest_path, manifest, overwrite)
        raise PipelineRunError(f"embedding generation failed; see {manifest_path}") from error

    record_by_pid = {record["pid"]: record for record in manifest["records"]}
    tensors_by_path = {
        output_dir / f"{pid}.pt": (pid, tensor) for pid, tensor in encoded
    }
    artifacts = [
        _PendingArtifact(
            output_path,
            lambda staged, value=tensor: torch.save(value, staged),
        )
        for output_path, (_pid, tensor) in tensors_by_path.items()
    ]

    def publish_success(hashes: Mapping[Path, str]) -> None:
        for output_path, (pid, tensor) in tensors_by_path.items():
            record_by_pid[pid].update(
                {
                    "status": "ok",
                    "output": str(output_path.resolve()),
                    "output_sha256": hashes[output_path],
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
            )
        manifest["summary"] = {
            "total": len(records),
            "succeeded": len(records),
            "failed": 0,
        }
        manifest["transaction"] = {"status": "committed"}
        _write_manifest(manifest_path, manifest, overwrite)

    try:
        _publish_artifact_batch(
            artifacts,
            overwrite=overwrite,
            publish_manifest=publish_success,
        )
    except _ArtifactTransactionError as error:
        for record in manifest["records"]:
            record["status"] = "encoded_not_written"
            record.pop("output", None)
            record.pop("output_sha256", None)
            record.pop("shape", None)
            record.pop("dtype", None)
        manifest["summary"] = {
            "total": len(records),
            "succeeded": 0,
            "failed": len(records),
            "encoded_not_written": len(records),
        }
        _write_transaction_failure_manifest(
            manifest_path, manifest, error, overwrite
        )
        raise PipelineRunError(
            f"embed artifact transaction failed; see {manifest_path}: {error}"
        ) from error
    return manifest


def build_parser() -> argparse.ArgumentParser:
    provenance_note = (
        "Scope boundary: this program starts from supplied step1.json files. "
        "It does not read PDFs, define the clinician item framework, or establish "
        "annotation/review provenance. Later-stage reuse must be explicit in a "
        "pid,step1_json case manifest."
    )
    parser = argparse.ArgumentParser(
        description="Prepare strict ten-item clinical text and PubMedBERT features.",
        epilog=provenance_note,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="normalize supplied step1.json files and emit canonical English phrases",
        description="Normalize supplied step1.json files; PDF extraction is out of scope.",
        epilog=provenance_note,
    )
    sources = prepare.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--step1-root",
        type=Path,
        help="root containing deterministic <PID>/step1.json inputs",
    )
    sources.add_argument(
        "--case-manifest",
        type=Path,
        help=(
            "CSV with pid,step1_json; paths may repeat to explicitly reuse a "
            "first-stage plan for later-stage PIDs"
        ),
    )
    prepare.add_argument("--structured-dir", type=Path, required=True)
    prepare.add_argument("--english-json", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--overwrite", action="store_true")

    embed = subparsers.add_parser(
        "embed",
        help="encode each canonical English phrase independently with PubMedBERT",
        description="Generate one strict [10,768] last-layer [CLS] tensor per case.",
        epilog=(
            "Checkpoint and revision are required because the historical script did "
            "not pin a Hugging Face revision. Prefer an immutable commit hash."
        ),
    )
    embed.add_argument("--english-json", type=Path, required=True)
    embed.add_argument("--output-dir", type=Path, required=True)
    embed.add_argument("--manifest", type=Path, required=True)
    embed.add_argument(
        "--checkpoint",
        required=True,
        help=f"model/tokenizer ID (historical: {HISTORICAL_CHECKPOINT})",
    )
    embed.add_argument(
        "--revision",
        required=True,
        help="explicit Hugging Face revision; prefer an immutable commit hash",
    )
    embed.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    embed.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    embed.add_argument("--seed", type=int, default=0)
    embed.add_argument("--local-files-only", action="store_true")
    embed.add_argument("--trust-remote-code", action="store_true")
    embed.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            cases = (
                discover_case_inputs(args.step1_root)
                if args.step1_root is not None
                else load_case_manifest(args.case_manifest)
            )
            manifest = prepare_cases(
                cases,
                structured_dir=args.structured_dir,
                english_json=args.english_json,
                manifest_path=args.manifest,
                overwrite=args.overwrite,
            )
        else:
            manifest = embed_cases(
                english_json=args.english_json,
                output_dir=args.output_dir,
                manifest_path=args.manifest,
                checkpoint=args.checkpoint,
                revision=args.revision,
                device=args.device,
                max_length=args.max_length,
                seed=args.seed,
                local_files_only=args.local_files_only,
                trust_remote_code=args.trust_remote_code,
                overwrite=args.overwrite,
            )
    except (TextPipelineError, PipelineRunError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(manifest["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
