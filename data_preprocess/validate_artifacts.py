"""Audit whether preprocessed artifacts form complete, non-empty training cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


TOOTH_FILE_PATTERN = re.compile(r"^([A-Za-z0-9-]+)_(\d+)\.(obj|ply)$")
CASE_FILE_PATTERN = re.compile(r"^([A-Za-z0-9-]+)\.(npy|pt)$")
REPORT_FORMAT = "ssmt.artifact-audit.v1"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_tooth_directory(path: Path, suffix: str) -> tuple[dict[str, set[int]], list[str]]:
    if not path.is_dir():
        raise FileNotFoundError(f"artifact directory does not exist: {path}")
    indexed: dict[str, set[int]] = defaultdict(set)
    unexpected = []
    for file_path in sorted(path.iterdir(), key=lambda item: item.name):
        if not file_path.is_file():
            continue
        match = TOOTH_FILE_PATTERN.fullmatch(file_path.name)
        canonical_suffix = suffix.lstrip(".")
        if match is None or match.group(3) != canonical_suffix:
            unexpected.append(file_path.name)
            continue
        case_id, slot_text, _extension = match.groups()
        slot = int(slot_text)
        if not 0 <= slot < 32 or file_path.name != f"{case_id}_{slot}.{canonical_suffix}":
            unexpected.append(file_path.name)
            continue
        indexed[case_id].add(slot)
    return dict(indexed), unexpected


def index_case_directory(path: Path, suffix: str) -> tuple[set[str], list[str]]:
    if not path.is_dir():
        raise FileNotFoundError(f"artifact directory does not exist: {path}")
    cases = set()
    unexpected = []
    for file_path in sorted(path.iterdir(), key=lambda item: item.name):
        if not file_path.is_file():
            continue
        match = CASE_FILE_PATTERN.fullmatch(file_path.name)
        canonical_suffix = suffix.lstrip(".")
        if match is None or match.group(2) != canonical_suffix:
            unexpected.append(file_path.name)
            continue
        case_id = match.group(1)
        if file_path.name != f"{case_id}.{canonical_suffix}":
            unexpected.append(file_path.name)
            continue
        cases.add(case_id)
    return cases, unexpected


def read_split(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"split file does not exist: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    blank_lines = [line_number for line_number, line in enumerate(lines, start=1) if not line.strip()]
    if blank_lines:
        raise ValueError(f"split contains blank PID line(s) ({path}): {blank_lines}")
    case_ids = [line.strip() for line in lines]
    if not case_ids:
        raise ValueError(f"split contains no case IDs: {path}")
    duplicates = [case_id for case_id, count in Counter(case_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"split contains duplicate case IDs ({path}): {duplicates}")
    return case_ids


def read_group_map(
    path: Path,
    pid_column: str = "pid",
    group_column: str = "group_id",
) -> dict[str, str]:
    """Read the patient/group identity used to keep related stages in one split."""
    if not path.is_file():
        raise FileNotFoundError(f"group map does not exist: {path}")
    mapping = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = {pid_column, group_column} - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"group map is missing columns: {sorted(missing_columns)}")
        for line_number, row in enumerate(reader, start=2):
            case_id = (row.get(pid_column) or "").strip()
            group_id = (row.get(group_column) or "").strip()
            if not case_id or not group_id:
                raise ValueError(f"empty case/group value at {path}:{line_number}")
            if case_id in mapping and mapping[case_id] != group_id:
                raise ValueError(f"case maps to multiple groups: {case_id}")
            mapping[case_id] = group_id
    if not mapping:
        raise ValueError(f"group map contains no records: {path}")
    return mapping


def analyze_group_splits(
    split_ids: dict[str, list[str]], group_by_case: dict[str, str]
) -> tuple[dict, set[str], set[str]]:
    """Report group leakage without emitting supplied group strings verbatim.

    Callers remain responsible for supplying already de-identified random group
    IDs; an unsalted hash of a direct patient identifier is not anonymization.
    """
    missing_cases = {
        case_id
        for case_ids in split_ids.values()
        for case_id in case_ids
        if case_id not in group_by_case
    }
    group_cases: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for split_name, case_ids in split_ids.items():
        for case_id in case_ids:
            group_id = group_by_case.get(case_id)
            if group_id is not None:
                group_cases[group_id][split_name].append(case_id)

    leaking_groups = {
        group_id: by_split
        for group_id, by_split in group_cases.items()
        if len(by_split) > 1
    }
    leaking_cases = {
        case_id
        for by_split in leaking_groups.values()
        for case_ids in by_split.values()
        for case_id in case_ids
    }
    split_names = sorted(split_ids)
    pair_counts = {}
    groups_per_split = {
        name: {group_by_case[case_id] for case_id in split_ids[name] if case_id in group_by_case}
        for name in split_names
    }
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            pair_counts[f"{left}__{right}"] = len(
                groups_per_split[left] & groups_per_split[right]
            )

    leakage_records = []
    for group_id, by_split in sorted(leaking_groups.items()):
        leakage_records.append(
            {
                # Never copy a supplied group string verbatim into the report.
                "group_id_sha256": hashlib.sha256(group_id.encode("utf-8")).hexdigest(),
                "splits": {
                    name: sorted(case_ids) for name, case_ids in sorted(by_split.items())
                },
            }
        )
    report = {
        "enabled": True,
        "mapped_case_count": sum(
            case_id in group_by_case
            for case_ids in split_ids.values()
            for case_id in case_ids
        ),
        "missing_group_case_ids": sorted(missing_cases),
        "unique_group_count_by_split": {
            name: len(groups_per_split[name]) for name in split_names
        },
        "cross_split_group_count": len(leaking_groups),
        "cases_in_cross_split_groups": len(leaking_cases),
        "group_pair_intersection_counts": pair_counts,
        "cross_split_groups": leakage_records,
    }
    return report, leaking_cases, missing_cases


def parse_split_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("split must use NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise argparse.ArgumentTypeError(f"invalid split name: {name!r}")
    if not path:
        raise argparse.ArgumentTypeError("split path is empty")
    return name, Path(path)


def audit_case(
    case_id: str,
    before_mesh: dict[str, set[int]],
    after_mesh: dict[str, set[int]],
    remesh: dict[str, set[int]],
    before_points: dict[str, set[int]],
    after_points: dict[str, set[int]],
    rotation_cases: set[str],
    text_cases: set[str] | None,
) -> dict:
    before_slots = before_mesh.get(case_id, set())
    after_slots = after_mesh.get(case_id, set())
    paired_mesh_slots = before_slots & after_slots
    remesh_slots = remesh.get(case_id, set())
    before_point_slots = before_points.get(case_id, set())
    after_point_slots = after_points.get(case_id, set())
    paired_point_slots = before_point_slots & after_point_slots
    training_slots = paired_mesh_slots & remesh_slots & paired_point_slots
    has_rotation = case_id in rotation_cases
    has_text = text_cases is None or case_id in text_cases

    reasons = []
    if not paired_mesh_slots:
        reasons.append("no_paired_single_tooth_mesh")
    if not paired_point_slots:
        reasons.append("no_paired_point_cloud")
    if not training_slots:
        reasons.append("no_usable_training_tooth")
    if not has_rotation:
        reasons.append("missing_rotation_matrix")
    if not has_text:
        reasons.append("missing_text_embedding")

    gap_fields = {
        "paired_mesh_without_remesh": paired_mesh_slots - remesh_slots,
        "paired_mesh_without_point_pair": paired_mesh_slots - paired_point_slots,
        "point_pair_without_paired_mesh": paired_point_slots - paired_mesh_slots,
        "remesh_without_paired_mesh": remesh_slots - paired_mesh_slots,
    }
    warnings = [name for name, slots in gap_fields.items() if slots]
    paired_tooth_warnings = [
        name
        for name in ("paired_mesh_without_remesh", "paired_mesh_without_point_pair")
        if gap_fields[name]
    ]

    return {
        "case_id": case_id,
        "status": "valid" if not reasons else "invalid",
        "reasons": reasons,
        "warnings": warnings,
        "paired_tooth_warnings": paired_tooth_warnings,
        "before_mesh_slots": sorted(before_slots),
        "after_mesh_slots": sorted(after_slots),
        "before_only_mesh_slots": sorted(before_slots - after_slots),
        "after_only_mesh_slots": sorted(after_slots - before_slots),
        "paired_mesh_slots": sorted(paired_mesh_slots),
        "remesh_slots": sorted(remesh_slots),
        "paired_point_slots": sorted(paired_point_slots),
        "training_slots": sorted(training_slots),
        **{name: sorted(slots) for name, slots in gap_fields.items()},
        "has_rotation_matrix": has_rotation,
        "has_text_embedding": has_text,
    }


def validate_rotation(path: Path, active_slots: list[int], tolerance: float = 1.0e-4) -> list[str]:
    errors = []
    try:
        matrices = np.load(path, allow_pickle=False)
    except Exception as exc:
        return [f"cannot_load_rotation: {type(exc).__name__}: {exc}"]
    if matrices.shape != (32, 3, 3):
        return [f"rotation_shape={tuple(matrices.shape)} (expected (32, 3, 3))"]
    if not np.isfinite(matrices).all():
        errors.append("rotation_contains_non_finite_values")
    identity = np.eye(3)
    for slot in active_slots:
        rotation = matrices[slot]
        if not np.allclose(rotation.T @ rotation, identity, atol=tolerance, rtol=0):
            errors.append(f"slot_{slot}_rotation_not_orthonormal")
        determinant = float(np.linalg.det(rotation))
        if not np.isclose(determinant, 1.0, atol=tolerance, rtol=0):
            errors.append(f"slot_{slot}_rotation_determinant={determinant:.8g}")
    return errors


def validate_text(path: Path) -> list[str]:
    try:
        import torch

        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Compatibility with older PyTorch releases without ``weights_only``.
        try:
            import torch

            tensor = torch.load(path, map_location="cpu")
        except Exception as exc:
            return [f"cannot_load_text: {type(exc).__name__}: {exc}"]
    except Exception as exc:
        return [f"cannot_load_text: {type(exc).__name__}: {exc}"]
    if not hasattr(tensor, "shape") or tuple(tensor.shape) != (10, 768):
        return [f"text_shape={getattr(tensor, 'shape', None)} (expected (10, 768))"]
    if not bool(tensor.isfinite().all()):
        return ["text_contains_non_finite_values"]
    return []


def validate_pointcloud(path: Path, expected_points: int = 513) -> list[str]:
    try:
        import trimesh

        cloud = trimesh.load(str(path), process=False)
        vertices = np.asarray(cloud.vertices)
    except Exception as exc:
        return [f"cannot_load_pointcloud: {type(exc).__name__}: {exc}"]
    errors = []
    if vertices.shape != (expected_points, 3):
        errors.append(
            f"pointcloud_shape={tuple(vertices.shape)} (expected ({expected_points}, 3))"
        )
    if not np.isfinite(vertices).all():
        errors.append("pointcloud_contains_non_finite_values")
    return errors


def validate_remesh(path: Path, expected_faces: int = 16_384) -> list[str]:
    try:
        import trimesh

        mesh = trimesh.load_mesh(str(path), process=False)
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
    except Exception as exc:
        return [f"cannot_load_remesh: {type(exc).__name__}: {exc}"]
    errors = []
    if faces.ndim != 2 or faces.shape[1:] != (3,):
        errors.append(f"remesh_faces_shape={tuple(faces.shape)}")
    elif len(faces) != expected_faces:
        errors.append(f"remesh_face_count={len(faces)} (expected {expected_faces})")
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) == 0:
        errors.append(f"remesh_vertices_shape={tuple(vertices.shape)}")
    elif not np.isfinite(vertices).all():
        errors.append("remesh_contains_non_finite_vertices")
    return errors


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def audit_artifacts(
    single_before: Path,
    single_after: Path,
    remesh_before: Path,
    point_before: Path,
    point_after: Path,
    rotation_dir: Path,
    splits: dict[str, Path],
    report_path: Path,
    text_dir: Path | None = None,
    check_content: bool = False,
    group_map_path: Path | None = None,
    group_pid_column: str = "pid",
    group_id_column: str = "group_id",
    require_all_paired_teeth: bool = False,
) -> dict:
    directories = {
        "single_before": (single_before, "obj"),
        "single_after": (single_after, "obj"),
        "remesh_before": (remesh_before, "obj"),
        "point_before": (point_before, "ply"),
        "point_after": (point_after, "ply"),
    }
    indexes = {}
    unexpected = {}
    for name, (path, suffix) in directories.items():
        indexes[name], unexpected[name] = index_tooth_directory(path, suffix)
    rotation_cases, unexpected["rotation"] = index_case_directory(rotation_dir, "npy")
    text_cases = None
    if text_dir is not None:
        text_cases, unexpected["text"] = index_case_directory(text_dir, "pt")

    split_ids = {name: read_split(path) for name, path in splits.items()}
    owners: dict[str, list[str]] = defaultdict(list)
    for split_name, case_ids in split_ids.items():
        for case_id in case_ids:
            owners[case_id].append(split_name)
    overlaps = {case_id: names for case_id, names in owners.items() if len(names) > 1}

    group_integrity = {"enabled": False}
    leaking_group_cases: set[str] = set()
    missing_group_cases: set[str] = set()
    if group_map_path is not None:
        group_by_case = read_group_map(
            group_map_path,
            pid_column=group_pid_column,
            group_column=group_id_column,
        )
        group_integrity, leaking_group_cases, missing_group_cases = analyze_group_splits(
            split_ids, group_by_case
        )

    cases = {}
    for case_id in sorted(owners):
        record = audit_case(
            case_id,
            indexes["single_before"],
            indexes["single_after"],
            indexes["remesh_before"],
            indexes["point_before"],
            indexes["point_after"],
            rotation_cases,
            text_cases,
        )
        content_errors = []
        if check_content and record["has_rotation_matrix"]:
            content_errors.extend(
                validate_rotation(rotation_dir / f"{case_id}.npy", record["training_slots"])
            )
        if check_content and text_dir is not None and record["has_text_embedding"]:
            content_errors.extend(validate_text(text_dir / f"{case_id}.pt"))
        if check_content:
            for slot in record["training_slots"]:
                for label, root in (
                    ("before_point", point_before),
                    ("after_point", point_after),
                ):
                    errors = validate_pointcloud(root / f"{case_id}_{slot}.ply")
                    content_errors.extend(f"slot_{slot}_{label}: {error}" for error in errors)
                errors = validate_remesh(remesh_before / f"{case_id}_{slot}.obj")
                content_errors.extend(f"slot_{slot}_remesh: {error}" for error in errors)
        if content_errors:
            record["status"] = "invalid"
            record["reasons"].append("invalid_artifact_content")
            record["content_errors"] = content_errors
        if case_id in missing_group_cases:
            record["status"] = "invalid"
            record["reasons"].append("missing_group_id")
        if case_id in leaking_group_cases:
            record["status"] = "invalid"
            record["reasons"].append("cross_split_group_leakage")
        if require_all_paired_teeth and record["paired_tooth_warnings"]:
            record["status"] = "invalid"
            record["reasons"].append("incomplete_paired_tooth_artifacts")
        cases[case_id] = record

    split_summary = {}
    for name, case_ids in split_ids.items():
        invalid = [case_id for case_id in case_ids if cases[case_id]["status"] != "valid"]
        zero_geometry = [
            case_id for case_id in case_ids if not cases[case_id]["training_slots"]
        ]
        partial_tooth_artifacts = [
            case_id for case_id in case_ids if cases[case_id]["warnings"]
        ]
        incomplete_paired_teeth = [
            case_id
            for case_id in case_ids
            if cases[case_id]["paired_tooth_warnings"]
        ]
        split_summary[name] = {
            "case_count": len(case_ids),
            "valid_case_count": len(case_ids) - len(invalid),
            "invalid_case_ids": invalid,
            "zero_training_geometry_case_ids": zero_geometry,
            "partial_tooth_artifact_case_ids": partial_tooth_artifacts,
            "incomplete_paired_tooth_case_ids": incomplete_paired_teeth,
        }

    issue_counts = Counter(
        reason for record in cases.values() for reason in record["reasons"]
    )
    warning_counts = Counter(
        warning for record in cases.values() for warning in record["warnings"]
    )
    tooth_gap_counts = {
        field: sum(len(record[field]) for record in cases.values())
        for field in (
            "paired_mesh_without_remesh",
            "paired_mesh_without_point_pair",
            "point_pair_without_paired_mesh",
            "remesh_without_paired_mesh",
        )
    }
    payload = {
        "format": REPORT_FORMAT,
        "parameters": {
            **{name: str(path.resolve()) for name, (path, _suffix) in directories.items()},
            "rotation_dir": str(rotation_dir.resolve()),
            "text_dir": str(text_dir.resolve()) if text_dir else None,
            "splits": {name: str(path.resolve()) for name, path in splits.items()},
            "check_content": check_content,
            "group_map": str(group_map_path.resolve()) if group_map_path else None,
            "group_map_sha256": _sha256_file(group_map_path) if group_map_path else None,
            "group_pid_column": group_pid_column if group_map_path else None,
            "group_id_column": group_id_column if group_map_path else None,
            "require_all_paired_teeth": require_all_paired_teeth,
        },
        "summary": {
            "unique_split_cases": len(cases),
            "valid_cases": sum(record["status"] == "valid" for record in cases.values()),
            "invalid_cases": sum(record["status"] != "valid" for record in cases.values()),
            "issue_counts": dict(sorted(issue_counts.items())),
            "warning_counts": dict(sorted(warning_counts.items())),
            "tooth_gap_counts": tooth_gap_counts,
            "split_overlaps": overlaps,
            "unexpected_file_counts": {
                name: len(values) for name, values in sorted(unexpected.items())
            },
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": _package_version("torch") if text_dir is not None else None,
            "trimesh": _package_version("trimesh") if check_content else None,
        },
        "split_summary": split_summary,
        "group_integrity": group_integrity,
        "cases": cases,
    }
    _write_json(payload, report_path)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-before", type=Path, required=True)
    parser.add_argument("--single-after", type=Path, required=True)
    parser.add_argument("--remesh-before", type=Path, required=True)
    parser.add_argument("--point-before", type=Path, required=True)
    parser.add_argument("--point-after", type=Path, required=True)
    parser.add_argument("--rotation-dir", type=Path, required=True)
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument(
        "--split",
        action="append",
        type=parse_split_argument,
        required=True,
        metavar="NAME=PATH",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--check-content", action="store_true")
    parser.add_argument(
        "--group-map",
        type=Path,
        help=(
            "CSV mapping each stage-level PID to a patient/group ID; enables "
            "cross-split patient leakage checks"
        ),
    )
    parser.add_argument("--group-pid-column", default="pid")
    parser.add_argument("--group-id-column", default="group_id")
    parser.add_argument(
        "--require-all-paired-teeth",
        action="store_true",
        help="invalidate a case when any paired raw tooth lacks remesh or point artifacts",
    )
    parser.add_argument("--allow-invalid", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    splits = dict(args.split)
    if len(splits) != len(args.split):
        raise ValueError("split names must be unique")
    payload = audit_artifacts(
        single_before=args.single_before,
        single_after=args.single_after,
        remesh_before=args.remesh_before,
        point_before=args.point_before,
        point_after=args.point_after,
        rotation_dir=args.rotation_dir,
        text_dir=args.text_dir,
        splits=splits,
        report_path=args.report,
        check_content=args.check_content,
        group_map_path=args.group_map,
        group_pid_column=args.group_pid_column,
        group_id_column=args.group_id_column,
        require_all_paired_teeth=args.require_all_paired_teeth,
    )
    summary = payload["summary"]
    print(
        f"Artifact audit: {summary['valid_cases']} valid, "
        f"{summary['invalid_cases']} invalid, overlaps={len(summary['split_overlaps'])}"
    )
    has_errors = bool(summary["invalid_cases"] or summary["split_overlaps"])
    return 0 if args.allow_invalid or not has_errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
