"""Split paired full-mouth STL scans into normalized single-tooth meshes.

This is an audited, non-destructive release implementation of the retained
segmentation geometry, with stricter validation than the historical script. It
starts from an already prepared tooth-presence table; producing and clinically
verifying that table from screenshots/OCR is outside this script's scope.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import tempfile
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


SLOT_TO_FDI = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
FDI_TO_SLOT = {fdi: slot for slot, fdi in enumerate(SLOT_TO_FDI)}
UPPER_FDI = frozenset(SLOT_TO_FDI[:16])
LOWER_FDI = frozenset(SLOT_TO_FDI[16:])
PID_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")
TOOTH_LIST_PATTERN = re.compile(r"^\s*(\[[^\]]*\])\s*(\[[^\]]*\])\s*$")
MANIFEST_FORMAT = "ssmt.segment-teeth.v1"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_tooth_lists(value: str) -> tuple[list[int], list[int]]:
    """Parse the historical ``[upper][lower]`` tooth-presence representation."""
    match = TOOTH_LIST_PATTERN.fullmatch(value or "")
    if match is None:
        raise ValueError("expected two adjacent lists in the form [upper][lower]")

    parsed: list[list[int]] = []
    for group in match.groups():
        try:
            values = ast.literal_eval(group)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"invalid tooth list: {group}") from exc
        if not isinstance(values, list) or any(
            isinstance(item, bool) or not isinstance(item, int) for item in values
        ):
            raise ValueError("each tooth list must contain integers only")
        if len(values) != len(set(values)):
            raise ValueError("tooth identifiers must be unique within each jaw")
        parsed.append(values)

    upper, lower = parsed
    unknown_upper = sorted(set(upper) - UPPER_FDI)
    unknown_lower = sorted(set(lower) - LOWER_FDI)
    if unknown_upper or unknown_lower:
        raise ValueError(
            f"unexpected FDI identifiers (upper={unknown_upper}, lower={unknown_lower})"
        )
    return upper, lower


def choose_tooth_ids(
    ocr_value: str,
    fallback_value: str,
    upper_count: int,
    lower_count: int,
) -> tuple[list[int], list[int], dict[str, str]]:
    """Choose OCR/fallback IDs independently for each jaw, as in production."""
    parsed_sources = {}
    parse_errors = {}
    for source, raw_value in (("OCR", ocr_value), ("Seg", fallback_value)):
        try:
            parsed_sources[source] = parse_tooth_lists(raw_value)
        except ValueError as exc:
            parse_errors[source] = str(exc)

    selected = {}
    selected_sources = {}
    for jaw, position, count in (("upper", 0, upper_count), ("lower", 1, lower_count)):
        diagnostics = []
        for source in ("OCR", "Seg"):
            if source in parse_errors:
                diagnostics.append(f"{source}: {parse_errors[source]}")
                continue
            values = parsed_sources[source][position]
            if len(values) == count:
                selected[jaw] = values
                selected_sources[jaw] = source
                break
            diagnostics.append(f"{source}: IDs={len(values)}, components={count}")
        if jaw not in selected:
            raise ValueError(
                f"no tooth list matches the {jaw} jaw; " + "; ".join(diagnostics)
            )
    return selected["upper"], selected["lower"], selected_sources


def _single_match(paths: Sequence[Path], description: str) -> Path:
    matches = sorted(paths, key=lambda path: path.name)
    if len(matches) != 1:
        rendered = ", ".join(path.name for path in matches) or "none"
        raise FileNotFoundError(
            f"expected exactly one {description}, found {len(matches)}: {rendered}"
        )
    return matches[0]


def find_stage_scans(
    raw_root: Path,
    case_id: str,
    stage_keyword: str,
    upper_keyword: str,
    lower_keyword: str,
) -> tuple[Path, Path]:
    """Resolve one stage deterministically and reject ambiguous directory layouts."""
    case_dir = raw_root / case_id
    if not case_dir.is_dir():
        raise FileNotFoundError(f"case directory does not exist: {case_dir}")
    stage_dir = _single_match(
        [path for path in case_dir.iterdir() if path.is_dir() and stage_keyword in path.name],
        f"stage directory containing {stage_keyword!r}",
    )
    stl_files = [
        path for path in stage_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".stl"
    ]
    upper = _single_match(
        [path for path in stl_files if upper_keyword in path.name],
        f"upper-jaw STL containing {upper_keyword!r}",
    )
    lower = _single_match(
        [path for path in stl_files if lower_keyword in path.name],
        f"lower-jaw STL containing {lower_keyword!r}",
    )
    if upper == lower:
        raise ValueError(f"upper and lower scan resolve to the same file: {upper}")
    return upper, lower


def _load_mesh(path: Path):
    import trimesh

    mesh = trimesh.load_mesh(str(path))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected one triangular mesh, got {type(mesh).__name__}: {path}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"mesh is empty: {path}")
    return mesh


def _rotate_180_about_x(mesh) -> None:
    transform = np.eye(4, dtype=np.float64)
    transform[1, 1] = -1.0
    transform[2, 2] = -1.0
    mesh.apply_transform(transform)


def _tooth_components(mesh) -> list:
    parts = list(mesh.split(only_watertight=False))
    if len(parts) < 2:
        raise ValueError(
            "connected-component split must contain gingiva plus at least one tooth"
        )
    ranked = []
    for part in parts:
        volume = abs(float(part.volume))
        if not math.isfinite(volume):
            raise ValueError("connected component has non-finite volume")
        ranked.append((volume, part))
    ranked.sort(key=lambda item: item[0], reverse=True)
    teeth = [part for _volume, part in ranked[1:]]
    teeth.sort(key=lambda part: float(part.bounding_box.centroid[0]), reverse=True)
    return teeth


def segment_arches(upper_mesh, lower_mesh, scale: float = 40.0) -> tuple[list, list, dict]:
    """Apply the production orientation, joint centering, and component ordering."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")

    rotated = bool(upper_mesh.bounds[0, 2] < lower_mesh.bounds[0, 2])
    if rotated:
        _rotate_180_about_x(upper_mesh)
        _rotate_180_about_x(lower_mesh)

    vertices = np.vstack((upper_mesh.vertices, lower_mesh.vertices))
    center = np.asarray(vertices, dtype=np.float64).mean(axis=0)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("joint full-mouth vertex mean is invalid")
    upper_mesh.vertices = (np.asarray(upper_mesh.vertices) - center) / scale
    lower_mesh.vertices = (np.asarray(lower_mesh.vertices) - center) / scale

    upper_teeth = _tooth_components(upper_mesh)
    lower_teeth = _tooth_components(lower_mesh)
    metadata = {
        "rotated_180_about_x": rotated,
        "full_mouth_vertex_mean": center.tolist(),
        "scale_divisor": float(scale),
        "upper_components_including_gingiva": len(upper_teeth) + 1,
        "lower_components_including_gingiva": len(lower_teeth) + 1,
    }
    return upper_teeth, lower_teeth, metadata


def _filename(case_id: str, fdi: int, identifier: str) -> str:
    if identifier == "fdi":
        value = fdi
    elif identifier == "slot":
        value = FDI_TO_SLOT[fdi]
    else:
        raise ValueError(f"unsupported filename identifier: {identifier}")
    return f"{case_id}_{value}.obj"


def _prepare_stage(
    raw_root: Path,
    case_id: str,
    row: dict[str, str],
    stage: str,
    stage_keyword: str,
    upper_keyword: str,
    lower_keyword: str,
    scale: float,
) -> tuple[list[tuple[object, int]], dict]:
    columns = {
        "before": ("OCR_Pre", "Seg_Pre"),
        "after": ("OCR_Post", "Seg_Post"),
    }
    ocr_column, fallback_column = columns[stage]
    upper_path, lower_path = find_stage_scans(
        raw_root, case_id, stage_keyword, upper_keyword, lower_keyword
    )
    upper_mesh = _load_mesh(upper_path)
    lower_mesh = _load_mesh(lower_path)
    upper_teeth, lower_teeth, metadata = segment_arches(upper_mesh, lower_mesh, scale)
    upper_ids, lower_ids, source = choose_tooth_ids(
        row.get(ocr_column, ""),
        row.get(fallback_column, ""),
        len(upper_teeth),
        len(lower_teeth),
    )
    teeth = list(zip(upper_teeth, upper_ids)) + list(zip(lower_teeth, lower_ids))
    metadata.update(
        {
            "status": "prepared",
            "upper_scan": str(upper_path.resolve()),
            "lower_scan": str(lower_path.resolve()),
            "upper_scan_sha256": _sha256(upper_path),
            "lower_scan_sha256": _sha256(lower_path),
            "tooth_id_source": source,
            "upper_fdi": upper_ids,
            "lower_fdi": lower_ids,
        }
    )
    return teeth, metadata


def _commit_case(
    output_root: Path,
    case_id: str,
    prepared: dict[str, list[tuple[object, int]]],
    identifier: str,
    overwrite: bool,
) -> dict[str, list[str]]:
    expected = {
        stage: [_filename(case_id, fdi, identifier) for _mesh, fdi in teeth]
        for stage, teeth in prepared.items()
    }
    destinations = {
        "before": output_root / "single_before",
        "after": output_root / "single_after",
    }
    for destination in destinations.values():
        destination.mkdir(parents=True, exist_ok=True)
    existing = {
        stage: sorted(destination.glob(f"{case_id}_*.obj"))
        for stage, destination in destinations.items()
    }
    if not overwrite and any(existing.values()):
        raise FileExistsError(
            f"outputs already exist for {case_id}; pass --overwrite to replace that case"
        )

    temporary_parent = output_root / ".segment_tmp"
    temporary_parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=f"{case_id}-", dir=temporary_parent))
    backed_up: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    preserve_temporary = False
    try:
        for stage, teeth in prepared.items():
            temporary_stage = temporary_root / stage
            temporary_stage.mkdir()
            for mesh, fdi in teeth:
                target = temporary_stage / _filename(case_id, fdi, identifier)
                mesh.export(target)
                if not target.is_file() or target.stat().st_size == 0:
                    raise RuntimeError(f"failed to export non-empty OBJ: {target.name}")

        if overwrite:
            backup_root = temporary_root / "backup"
            for stage, stale_paths in existing.items():
                backup_stage = backup_root / stage
                backup_stage.mkdir(parents=True, exist_ok=True)
                for stale_path in stale_paths:
                    backup_path = backup_stage / stale_path.name
                    os.replace(stale_path, backup_path)
                    backed_up.append((backup_path, stale_path))

        for stage, filenames in expected.items():
            destination = destinations[stage]
            for filename in filenames:
                output_path = destination / filename
                os.replace(temporary_root / stage / filename, output_path)
                installed.append(output_path)
    except Exception as commit_error:
        rollback_errors = []
        for output_path in reversed(installed):
            try:
                output_path.unlink(missing_ok=True)
            except OSError as exc:
                rollback_errors.append(f"remove {output_path}: {exc}")
        for backup_path, original_path in reversed(backed_up):
            try:
                os.replace(backup_path, original_path)
            except OSError as exc:
                rollback_errors.append(f"restore {original_path}: {exc}")
        if rollback_errors:
            preserve_temporary = True
            details = "; ".join(rollback_errors)
            raise RuntimeError(
                f"case commit failed ({commit_error}); rollback also failed: {details}; "
                f"recovery files retained at {temporary_root}"
            ) from commit_error
        raise
    finally:
        if not preserve_temporary:
            shutil.rmtree(temporary_root, ignore_errors=True)
        try:
            temporary_parent.rmdir()
        except OSError:
            pass
    return expected


def process_case(
    raw_root: Path,
    output_root: Path,
    case_id: str,
    row: dict[str, str],
    before_keyword: str,
    after_keyword: str,
    upper_keyword: str,
    lower_keyword: str,
    scale: float,
    identifier: str,
    overwrite: bool,
) -> dict:
    if PID_PATTERN.fullmatch(case_id) is None:
        return {"case_id": case_id, "status": "failed", "error": "unsafe case identifier"}

    prepared: dict[str, list[tuple[object, int]]] = {}
    stage_records = {}
    for stage, keyword in (("before", before_keyword), ("after", after_keyword)):
        try:
            teeth, metadata = _prepare_stage(
                raw_root,
                case_id,
                row,
                stage,
                keyword,
                upper_keyword,
                lower_keyword,
                scale,
            )
            prepared[stage] = teeth
            stage_records[stage] = metadata
        except Exception as exc:
            stage_records[stage] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }

    if len(prepared) != 2:
        return {"case_id": case_id, "status": "failed", "stages": stage_records}

    try:
        outputs = _commit_case(output_root, case_id, prepared, identifier, overwrite)
    except Exception as exc:
        return {
            "case_id": case_id,
            "status": "failed",
            "stages": stage_records,
            "error": f"{type(exc).__name__}: {exc}",
        }
    for stage in ("before", "after"):
        stage_records[stage]["status"] = "success"
        stage_records[stage]["output_files"] = outputs[stage]
        output_directory = output_root / f"single_{stage}"
        stage_records[stage]["output_sha256"] = {
            filename: _sha256(output_directory / filename)
            for filename in outputs[stage]
        }
    return {"case_id": case_id, "status": "success", "stages": stage_records}


def _process_case_task(task: tuple) -> dict:
    return process_case(*task)


def read_tooth_table(table_path: Path) -> list[tuple[str, dict[str, str]]]:
    required = {"PID", "OCR_Pre", "OCR_Post", "Seg_Pre", "Seg_Post"}
    with table_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"tooth table is missing columns: {sorted(missing)}")
        records = []
        seen = set()
        for line_number, row in enumerate(reader, start=2):
            case_id = (row.get("PID") or "").strip()
            if not case_id:
                raise ValueError(f"empty PID at CSV line {line_number}")
            if case_id in seen:
                raise ValueError(f"duplicate PID in tooth table: {case_id}")
            seen.add(case_id)
            records.append((case_id, {key: value or "" for key, value in row.items()}))
    return sorted(records, key=lambda item: item[0])


def read_case_filter(path: Path) -> set[str]:
    case_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"case filter contains duplicates: {path}")
    return set(case_ids)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def run_segmentation(
    raw_root: Path,
    table_path: Path,
    output_root: Path,
    manifest_path: Path,
    workers: int = 16,
    case_filter: Path | None = None,
    before_keyword: str = "初始",
    after_keyword: str = "终末",
    upper_keyword: str = "上颌",
    lower_keyword: str = "下颌",
    scale: float = 40.0,
    identifier: str = "slot",
    overwrite: bool = False,
) -> dict:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw dataset root does not exist: {raw_root}")
    if not table_path.is_file():
        raise FileNotFoundError(f"tooth-presence table does not exist: {table_path}")
    if identifier not in {"fdi", "slot"}:
        raise ValueError("identifier must be 'fdi' or 'slot'")

    rows = read_tooth_table(table_path)
    if case_filter is not None:
        requested = read_case_filter(case_filter)
        available = {case_id for case_id, _row in rows}
        missing = requested - available
        if missing:
            raise ValueError(f"case filter IDs absent from tooth table: {sorted(missing)}")
        rows = [item for item in rows if item[0] in requested]
    if not rows:
        raise ValueError("no cases selected")

    output_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            raw_root,
            output_root,
            case_id,
            row,
            before_keyword,
            after_keyword,
            upper_keyword,
            lower_keyword,
            scale,
            identifier,
            overwrite,
        )
        for case_id, row in rows
    ]
    cases = []
    if workers == 1:
        cases = [_process_case_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_process_case_task, task): task[2] for task in tasks}
            for future in as_completed(futures):
                case_id = futures[future]
                try:
                    cases.append(future.result())
                except Exception as exc:
                    cases.append(
                        {
                            "case_id": case_id,
                            "status": "failed_worker",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    cases.sort(key=lambda record: record["case_id"])
    statuses = Counter(record["status"] for record in cases)
    payload = {
        "format": MANIFEST_FORMAT,
        "parameters": {
            "raw_root": str(raw_root.resolve()),
            "tooth_table": str(table_path.resolve()),
            "tooth_table_sha256": _sha256(table_path),
            "case_filter": str(case_filter.resolve()) if case_filter else None,
            "case_filter_sha256": _sha256(case_filter) if case_filter else None,
            "before_keyword": before_keyword,
            "after_keyword": after_keyword,
            "upper_keyword": upper_keyword,
            "lower_keyword": lower_keyword,
            "scale_divisor": scale,
            "filename_identifier": identifier,
            "slot_to_fdi": list(SLOT_TO_FDI),
            "workers": workers,
            "overwrite": overwrite,
        },
        "summary": {"case_count": len(cases), "status_counts": dict(sorted(statuses.items()))},
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "trimesh": _package_version("trimesh"),
        },
        "cases": cases,
    }
    _write_json(payload, manifest_path)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--tooth-table", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case-file", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--before-keyword", default="初始")
    parser.add_argument("--after-keyword", default="终末")
    parser.add_argument("--upper-keyword", default="上颌")
    parser.add_argument("--lower-keyword", default="下颌")
    parser.add_argument("--scale", type=float, default=40.0)
    parser.add_argument(
        "--filename-identifier",
        choices=("slot", "fdi"),
        default="slot",
        help="Use model slot IDs (0-31) or FDI IDs in output filenames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="Return success after recording failed cases in the manifest.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_segmentation(
        raw_root=args.raw_root,
        table_path=args.tooth_table,
        output_root=args.output_root,
        manifest_path=args.manifest,
        workers=args.workers,
        case_filter=args.case_file,
        before_keyword=args.before_keyword,
        after_keyword=args.after_keyword,
        upper_keyword=args.upper_keyword,
        lower_keyword=args.lower_keyword,
        scale=args.scale,
        identifier=args.filename_identifier,
        overwrite=args.overwrite,
    )
    summary = payload["summary"]
    print(f"Segmentation complete: {summary['case_count']} cases; {summary['status_counts']}")
    failures = summary["case_count"] - summary["status_counts"].get("success", 0)
    if failures and not args.allow_failures:
        print(f"Refusing a partial dataset: inspect {args.manifest}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
