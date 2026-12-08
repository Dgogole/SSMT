"""Create ICP pose targets and rigidly aligned pretreatment tooth meshes."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np


MANIFEST_FORMAT = "ssmt-icp-registration-v1"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def discover_case_ids(before_dir: Path) -> list[str]:
    """Discover stable case IDs from ``{case_id}_{slot}.obj`` filenames."""
    case_ids = set()
    for mesh_path in before_dir.glob("*.obj"):
        stem_parts = mesh_path.stem.rsplit("_", 1)
        if len(stem_parts) != 2 or not stem_parts[0]:
            continue
        try:
            int(stem_parts[1])
        except ValueError:
            continue
        case_ids.add(stem_parts[0])
    return sorted(case_ids)


def read_case_ids(index_file: Path) -> list[str]:
    """Read, de-duplicate, and sort one case ID per line (or first CSV field)."""
    case_ids: list[str] = []
    with index_file.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            case_id = line.split(",", 1)[0].strip()
            if line_number == 1 and case_id.lower() in {
                "id",
                "index",
                "patient_id",
                "case_id",
                "pid",
            }:
                continue
            if not case_id:
                raise ValueError(f"Empty case ID at {index_file}:{line_number}")
            case_ids.append(case_id)
    unique_ids = sorted(set(case_ids))
    if not unique_ids:
        raise ValueError(f"No case IDs found in {index_file}")
    return unique_ids


def _load_mesh(mesh_path: Path):
    import trimesh

    mesh = trimesh.load_mesh(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"Expected one triangular mesh, got {type(mesh).__name__}: {mesh_path}"
        )
    vertices = np.asarray(mesh.vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 3:
        raise ValueError(f"Expected at least three Nx3 vertices: {mesh_path}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"Mesh contains NaN or infinity: {mesh_path}")
    return mesh


def estimate_icp(
    before_vertices: np.ndarray,
    after_vertices: np.ndarray,
    threshold: float,
    max_iterations: int,
) -> tuple[np.ndarray, float]:
    """Estimate the production rigid ICP transform between centered vertices."""
    import trimesh

    matrix, _transformed, cost = trimesh.registration.icp(
        before_vertices,
        after_vertices,
        threshold=threshold,
        max_iterations=max_iterations,
        reflection=False,
        scale=False,
    )
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise RuntimeError("ICP returned an invalid 4x4 transform")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-5):
        raise RuntimeError("ICP returned a non-orthogonal rotation")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-5):
        raise RuntimeError("ICP returned a rotation outside SO(3)")
    cost_value = float(cost)
    if not np.isfinite(cost_value):
        raise RuntimeError("ICP returned a non-finite cost")
    return matrix, cost_value


def _atomic_export_mesh(mesh, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
    )
    try:
        mesh.export(temporary_path)
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Failed to export aligned mesh: {output_path}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_save_matrix(matrix: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
    )
    try:
        np.save(temporary_path, matrix, allow_pickle=False)
        saved = np.load(temporary_path, allow_pickle=False)
        if saved.shape != matrix.shape or not np.isfinite(saved).all():
            raise RuntimeError(f"Failed to validate rotation matrix: {output_path}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _publish_staged_case(
    aligned_dir: Path,
    matrix_dir: Path,
    case_id: str,
    staged_aligned_dir: Path,
    staged_matrix_path: Path,
    aligned_temporary_root: Path,
    matrix_temporary_root: Path,
    overwrite: bool,
) -> tuple[bool, str | None, bool]:
    """Publish one complete case, rolling back every per-file replacement on error."""
    matrix_path = matrix_dir / f"{case_id}.npy"
    existing_aligned = sorted(aligned_dir.glob(f"{case_id}_*.obj"))
    if not overwrite and (matrix_path.exists() or existing_aligned):
        return False, "outputs appeared while registration was running", False

    aligned_backup_dir = aligned_temporary_root / "backup"
    matrix_backup_dir = matrix_temporary_root / "backup"
    backed_up: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        if matrix_path.exists():
            matrix_backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = matrix_backup_dir / matrix_path.name
            os.replace(matrix_path, backup_path)
            backed_up.append((backup_path, matrix_path))
        if existing_aligned:
            aligned_backup_dir.mkdir(parents=True, exist_ok=True)
            for existing_path in existing_aligned:
                backup_path = aligned_backup_dir / existing_path.name
                os.replace(existing_path, backup_path)
                backed_up.append((backup_path, existing_path))

        for staged_path in sorted(staged_aligned_dir.glob(f"{case_id}_*.obj")):
            output_path = aligned_dir / staged_path.name
            os.replace(staged_path, output_path)
            installed.append(output_path)

        # Install the matrix last: a concurrent validator cannot accept a case
        # until every aligned mesh has been published.
        os.replace(staged_matrix_path, matrix_path)
        installed.append(matrix_path)
        return True, None, False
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

        error = f"case output commit failed: {type(commit_error).__name__}: {commit_error}"
        preserve_temporary = bool(rollback_errors)
        if rollback_errors:
            recovery_paths = f"{aligned_temporary_root}, {matrix_temporary_root}"
            error += (
                "; rollback also failed: "
                + "; ".join(rollback_errors)
                + f"; recovery files retained at {recovery_paths}"
            )
        return False, error, preserve_temporary


def register_case(
    before_dir: Path,
    after_dir: Path,
    aligned_dir: Path,
    matrix_dir: Path,
    case_id: str,
    num_teeth: int = 32,
    threshold: float = 1.0e-5,
    max_iterations: int = 20,
    overwrite: bool = False,
) -> dict:
    """Register one case and return its complete per-tooth manifest record."""
    aligned_dir.mkdir(parents=True, exist_ok=True)
    matrix_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = matrix_dir / f"{case_id}.npy"
    existing_aligned = sorted(aligned_dir.glob(f"{case_id}_*.obj"))
    if (matrix_path.exists() or existing_aligned) and not overwrite:
        existing_outputs = [str(path) for path in existing_aligned]
        if matrix_path.exists():
            existing_outputs.append(str(matrix_path))
        return {
            "case_id": case_id,
            "status": "failed_existing_output",
            "paired_teeth": 0,
            "registered_teeth": 0,
            "failed_teeth": 0,
            "published": False,
            "matrix_path": None,
            "teeth": [],
            "error": "Outputs already exist (use --overwrite): "
            + ", ".join(existing_outputs),
        }

    import trimesh

    aligned_temporary_root = Path(
        tempfile.mkdtemp(prefix=f".register-{case_id}-", dir=aligned_dir)
    )
    try:
        matrix_temporary_root = Path(
            tempfile.mkdtemp(prefix=f".register-{case_id}-", dir=matrix_dir)
        )
    except Exception:
        shutil.rmtree(aligned_temporary_root, ignore_errors=True)
        raise
    staged_aligned_dir = aligned_temporary_root / "new"
    staged_aligned_dir.mkdir()
    staged_matrix_dir = matrix_temporary_root / "new"
    staged_matrix_dir.mkdir()
    staged_matrix_path = staged_matrix_dir / matrix_path.name

    rotations = np.tile(np.eye(3, dtype=np.float64), (num_teeth, 1, 1))
    tooth_records = []
    paired_count = 0
    registered_count = 0
    failed_count = 0
    published = False
    preserve_temporary = False
    publish_error = None

    try:
        for tooth_slot in range(num_teeth):
            filename = f"{case_id}_{tooth_slot}.obj"
            before_path = before_dir / filename
            after_path = after_dir / filename
            aligned_path = aligned_dir / filename
            record = {
                "tooth_slot": tooth_slot,
                "before_path": str(before_path),
                "after_path": str(after_path),
                "aligned_path": str(aligned_path),
                "status": None,
                "cost": None,
                "published": False,
            }

            before_exists = before_path.is_file()
            after_exists = after_path.is_file()
            if not before_exists or not after_exists:
                if before_exists:
                    record["status"] = "missing_after"
                elif after_exists:
                    record["status"] = "missing_before"
                else:
                    record["status"] = "missing_both"
                tooth_records.append(record)
                continue

            paired_count += 1
            try:
                before_mesh = _load_mesh(before_path)
                after_mesh = _load_mesh(after_path)
                before_centroid = np.asarray(before_mesh.centroid, dtype=np.float64)
                after_centroid = np.asarray(after_mesh.centroid, dtype=np.float64)
                matrix_icp, cost = estimate_icp(
                    np.asarray(before_mesh.vertices, dtype=np.float64) - before_centroid,
                    np.asarray(after_mesh.vertices, dtype=np.float64) - after_centroid,
                    threshold=threshold,
                    max_iterations=max_iterations,
                )

                rotation = matrix_icp[:3, :3]
                to_origin = trimesh.transformations.translation_matrix(-before_centroid)
                to_target = trimesh.transformations.translation_matrix(after_centroid)
                full_transform = to_target @ matrix_icp @ to_origin
                aligned_mesh = before_mesh.copy()
                aligned_mesh.apply_transform(full_transform)
                _atomic_export_mesh(aligned_mesh, staged_aligned_dir / filename)
                rotations[tooth_slot] = rotation.T

                record.update(
                    {
                        "status": "registered",
                        "cost": cost,
                        "before_vertices": int(len(before_mesh.vertices)),
                        "after_vertices": int(len(after_mesh.vertices)),
                    }
                )
                registered_count += 1
            except Exception as exc:
                record.update(
                    {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                failed_count += 1
            tooth_records.append(record)

        if paired_count == 0:
            case_status = "failed_no_pairs"
        elif registered_count == 0:
            case_status = "failed_registration"
        elif failed_count:
            case_status = "partial_failure"
        else:
            case_status = "success"

        if case_status == "success":
            try:
                _atomic_save_matrix(rotations, staged_matrix_path)
                published, publish_error, preserve_temporary = _publish_staged_case(
                    aligned_dir=aligned_dir,
                    matrix_dir=matrix_dir,
                    case_id=case_id,
                    staged_aligned_dir=staged_aligned_dir,
                    staged_matrix_path=staged_matrix_path,
                    aligned_temporary_root=aligned_temporary_root,
                    matrix_temporary_root=matrix_temporary_root,
                    overwrite=overwrite,
                )
            except Exception as exc:
                publish_error = f"failed to stage matrix: {type(exc).__name__}: {exc}"
            if not published:
                case_status = "failed_publish"
            else:
                for record in tooth_records:
                    if record["status"] == "registered":
                        record["published"] = True
    finally:
        if not preserve_temporary:
            shutil.rmtree(aligned_temporary_root, ignore_errors=True)
            shutil.rmtree(matrix_temporary_root, ignore_errors=True)

    result = {
        "case_id": case_id,
        "status": case_status,
        "paired_teeth": paired_count,
        "registered_teeth": registered_count,
        "failed_teeth": failed_count,
        "published": published,
        "matrix_path": str(matrix_path) if published else None,
        "teeth": tooth_records,
    }
    if publish_error is not None:
        result["error"] = publish_error
    return result


def _register_task(task: tuple) -> dict:
    return register_case(*task)


def _write_manifest(payload: dict, manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(
        f".{manifest_path.name}.tmp-{os.getpid()}"
    )
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run_registration(
    before_dir: Path,
    after_dir: Path,
    aligned_dir: Path,
    matrix_dir: Path,
    manifest_path: Path,
    workers: int,
    index_file: Path | None = None,
    num_teeth: int = 32,
    threshold: float = 1.0e-5,
    max_iterations: int = 20,
    overwrite: bool = False,
) -> dict:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if num_teeth <= 0:
        raise ValueError("num_teeth must be positive")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    if not before_dir.is_dir():
        raise FileNotFoundError(f"Before directory does not exist: {before_dir}")
    if not after_dir.is_dir():
        raise FileNotFoundError(f"After directory does not exist: {after_dir}")

    if index_file is None:
        case_ids = discover_case_ids(before_dir)
    else:
        if not index_file.is_file():
            raise FileNotFoundError(f"Index file does not exist: {index_file}")
        case_ids = read_case_ids(index_file)
    if not case_ids:
        raise ValueError(f"No case IDs found in {before_dir}")

    aligned_dir.mkdir(parents=True, exist_ok=True)
    matrix_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            before_dir,
            after_dir,
            aligned_dir,
            matrix_dir,
            case_id,
            num_teeth,
            threshold,
            max_iterations,
            overwrite,
        )
        for case_id in case_ids
    ]

    cases = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_register_task, task): task[4] for task in tasks}
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                cases.append(future.result())
            except Exception as exc:
                cases.append(
                    {
                        "case_id": case_id,
                        "status": "failed_worker",
                        "paired_teeth": 0,
                        "registered_teeth": 0,
                        "failed_teeth": 0,
                        "teeth": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    cases.sort(key=lambda case: case["case_id"])

    status_counts = Counter(case["status"] for case in cases)
    tooth_status_counts = Counter(
        tooth["status"] for case in cases for tooth in case.get("teeth", [])
    )
    payload = {
        "format": MANIFEST_FORMAT,
        "parameters": {
            "before_dir": str(before_dir.resolve()),
            "after_dir": str(after_dir.resolve()),
            "aligned_dir": str(aligned_dir.resolve()),
            "matrix_dir": str(matrix_dir.resolve()),
            "index_file": str(index_file.resolve()) if index_file else None,
            "workers": workers,
            "num_teeth": num_teeth,
            "threshold": threshold,
            "max_iterations": max_iterations,
            "scale": False,
            "reflection": False,
            "overwrite": overwrite,
        },
        "summary": {
            "case_count": len(cases),
            "case_status_counts": dict(sorted(status_counts.items())),
            "tooth_status_counts": dict(sorted(tooth_status_counts.items())),
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "trimesh": _package_version("trimesh"),
        },
        "cases": cases,
    }
    _write_manifest(payload, manifest_path)

    failed_cases = [case for case in cases if case["status"] != "success"]
    if failed_cases:
        details = ", ".join(
            f"{case['case_id']}={case['status']}" for case in failed_cases[:20]
        )
        if len(failed_cases) > 20:
            details += f", ... ({len(failed_cases) - 20} more)"
        raise RuntimeError(
            f"Registration completed with {len(failed_cases)}/{len(cases)} failed "
            f"cases; see {manifest_path}: {details}"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before",
        "--single-before",
        "--single_before",
        dest="before",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--after",
        "--single-after",
        "--single_after",
        dest="after",
        type=Path,
        required=True,
    )
    parser.add_argument("--aligned-output", type=Path, required=True)
    parser.add_argument(
        "--matrix-output",
        "--outputroot",
        dest="matrix_output",
        type=Path,
        required=True,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index-file", "--index_file", dest="index_file", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--num-teeth", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=1.0e-5)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_registration(
        before_dir=args.before,
        after_dir=args.after,
        aligned_dir=args.aligned_output,
        matrix_dir=args.matrix_output,
        manifest_path=args.manifest,
        workers=args.workers,
        index_file=args.index_file,
        num_teeth=args.num_teeth,
        threshold=args.threshold,
        max_iterations=args.max_iterations,
        overwrite=args.overwrite,
    )
    summary = payload["summary"]
    print(
        f"Registration complete: {summary['case_count']} cases; "
        f"tooth statuses={summary['tooth_status_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
