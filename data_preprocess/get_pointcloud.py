"""Build paired point clouds from before and ICP-aligned-before tooth meshes.

The aligned input is expected to be a transformed copy of the corresponding
before mesh, rather than the raw post-treatment mesh.  Farthest-point sampling
is therefore performed on the before vertices and the same vertex indices are
used for the aligned target.  Each output contains ``sample_num`` sampled
vertices followed by the mesh's area-weighted surface centroid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import open3d as o3d
import trimesh


DEFAULT_SAMPLE_NUM = 512
DEFAULT_SEED = 42
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class PointCloudTask:
    """Serializable description of one matched before/aligned mesh pair."""

    filename: str
    before_path: str
    aligned_path: str
    before_output: str
    aligned_output: str
    sample_num: int
    per_tooth_seed: int


def _validate_points(points: np.ndarray, *, name: str) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3], got {points.shape}")
    if points.shape[0] == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains NaN or infinite coordinates")
    return points


def farthest_point_sample(
    points: np.ndarray,
    npoint: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample unique vertex indices with deterministic farthest-point sampling.

    The first index is drawn from ``rng``.  Subsequent indices maximize the
    minimum squared Euclidean distance to all vertices selected so far.  Ties
    are resolved by ``numpy.argmax`` and are therefore stable by vertex order.
    """

    points = _validate_points(points, name="points")
    if npoint <= 0:
        raise ValueError(f"npoint must be positive, got {npoint}")
    if points.shape[0] < npoint:
        raise ValueError(
            f"cannot sample {npoint} unique vertices from {points.shape[0]} vertices"
        )

    vertex_count = points.shape[0]
    indices = np.empty(npoint, dtype=np.int64)
    min_squared_distance = np.full(vertex_count, np.inf, dtype=np.float64)
    available = np.ones(vertex_count, dtype=bool)
    farthest = int(rng.integers(0, vertex_count))

    for sample_index in range(npoint):
        indices[sample_index] = farthest
        available[farthest] = False

        offset = points - points[farthest]
        squared_distance = np.einsum("ij,ij->i", offset, offset)
        np.minimum(min_squared_distance, squared_distance, out=min_squared_distance)

        if sample_index + 1 < npoint:
            candidate_distance = min_squared_distance.copy()
            candidate_distance[~available] = -np.inf
            farthest = int(np.argmax(candidate_distance))

    return points[indices], indices


def derive_per_tooth_seed(global_seed: int, filename: str) -> int:
    """Derive a stable seed from the global seed and the complete filename."""

    if global_seed < 0:
        raise ValueError(f"global seed must be non-negative, got {global_seed}")
    digest = hashlib.sha256(filename.encode("utf-8")).digest()
    filename_words = np.frombuffer(digest, dtype="<u4").astype(np.uint64)
    seed_sequence = np.random.SeedSequence(
        [int(global_seed), *(int(word) for word in filename_words)]
    )
    return int(seed_sequence.generate_state(1, dtype=np.uint64)[0])


def _load_mesh(path: Path, *, role: str) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(
            f"{role} mesh must contain exactly one triangular mesh, "
            f"got {type(mesh).__name__}"
        )

    vertices = _validate_points(mesh.vertices, name=f"{role} vertices")
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise ValueError(
            f"{role} mesh must contain triangular surface faces, got {faces.shape}"
        )
    if faces.min() < 0 or faces.max() >= vertices.shape[0]:
        raise ValueError(f"{role} mesh contains out-of-range face indices")

    centroid = np.asarray(mesh.centroid, dtype=np.float64).reshape(-1)
    if centroid.shape != (3,) or not np.isfinite(centroid).all():
        raise ValueError(f"{role} mesh has an invalid surface centroid")
    return mesh, vertices, faces


def _validate_correspondence(
    before_vertices: np.ndarray,
    before_faces: np.ndarray,
    aligned_vertices: np.ndarray,
    aligned_faces: np.ndarray,
) -> None:
    if before_vertices.shape != aligned_vertices.shape:
        raise ValueError(
            "before/aligned vertex counts differ: "
            f"{before_vertices.shape[0]} != {aligned_vertices.shape[0]}"
        )
    if before_faces.shape != aligned_faces.shape:
        raise ValueError(
            "before/aligned face counts differ: "
            f"{before_faces.shape[0]} != {aligned_faces.shape[0]}"
        )
    if not np.array_equal(before_faces, aligned_faces):
        raise ValueError(
            "before/aligned topology differs; aligned input must preserve exact "
            "before-mesh face indices"
        )


def _index_sha256(indices: np.ndarray) -> str:
    stable_indices = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(stable_indices.tobytes(order="C")).hexdigest()


def _stage_point_cloud(points: np.ndarray, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".ply", dir=destination.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    try:
        written = o3d.io.write_point_cloud(
            str(temporary_path),
            point_cloud,
            write_ascii=False,
            compressed=False,
            print_progress=False,
        )
        if not written:
            raise OSError(f"Open3D failed to write {destination}")
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def _commit_pair(staged_pairs: Sequence[tuple[Path, Path]]) -> None:
    """Replace both outputs, restoring prior files if either replacement fails."""

    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        for _, destination in staged_pairs:
            if destination.exists():
                descriptor, backup_name = tempfile.mkstemp(
                    prefix=f".{destination.stem}.",
                    suffix=".backup",
                    dir=destination.parent,
                )
                os.close(descriptor)
                backup_path = Path(backup_name)
                try:
                    os.replace(destination, backup_path)
                except OSError:
                    backup_path.unlink(missing_ok=True)
                    raise
                backups[destination] = backup_path

        for staged_path, destination in staged_pairs:
            os.replace(staged_path, destination)
            installed.append(destination)
    except Exception as error:
        rollback_errors: list[str] = []
        for destination in reversed(installed):
            try:
                destination.unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(f"remove {destination}: {rollback_error}")
        for destination, backup_path in backups.items():
            try:
                os.replace(backup_path, destination)
            except OSError as rollback_error:
                rollback_errors.append(f"restore {destination}: {rollback_error}")
        detail = ""
        if rollback_errors:
            detail = "; rollback errors: " + "; ".join(rollback_errors)
        raise OSError(f"could not commit output pair: {error}{detail}") from error
    else:
        for backup_path in backups.values():
            backup_path.unlink(missing_ok=True)


def _record_template(task: PointCloudTask) -> dict[str, Any]:
    return {
        "filename": task.filename,
        "status": "failed",
        "per_tooth_seed": task.per_tooth_seed,
        "vertex_count": None,
        "sample_count": task.sample_num,
        "output_point_count": None,
        "first_index": None,
        "first_point": None,
        "index_sha256": None,
        "before_output": task.before_output,
        "aligned_output": task.aligned_output,
        "message": "",
    }


def process_mesh_pair(task: PointCloudTask) -> dict[str, Any]:
    """Process one tooth pair and return a non-silent manifest record."""

    record = _record_template(task)
    staged_paths: list[Path] = []
    try:
        before_mesh, before_vertices, before_faces = _load_mesh(
            Path(task.before_path), role="before"
        )
        aligned_mesh, aligned_vertices, aligned_faces = _load_mesh(
            Path(task.aligned_path), role="aligned"
        )
        _validate_correspondence(
            before_vertices, before_faces, aligned_vertices, aligned_faces
        )

        rng = np.random.default_rng(task.per_tooth_seed)
        before_sample, indices = farthest_point_sample(
            before_vertices, task.sample_num, rng
        )
        aligned_sample = aligned_vertices[indices]
        before_centroid = np.asarray(before_mesh.centroid, dtype=np.float64)[None, :]
        aligned_centroid = np.asarray(aligned_mesh.centroid, dtype=np.float64)[None, :]
        before_points = np.concatenate((before_sample, before_centroid), axis=0)
        aligned_points = np.concatenate((aligned_sample, aligned_centroid), axis=0)

        before_output = Path(task.before_output)
        aligned_output = Path(task.aligned_output)
        staged_before = _stage_point_cloud(before_points, before_output)
        staged_paths.append(staged_before)
        staged_aligned = _stage_point_cloud(aligned_points, aligned_output)
        staged_paths.append(staged_aligned)
        _commit_pair(
            ((staged_before, before_output), (staged_aligned, aligned_output))
        )

        record.update(
            {
                "status": "processed",
                "vertex_count": int(before_vertices.shape[0]),
                "output_point_count": int(before_points.shape[0]),
                "first_index": int(indices[0]),
                "first_point": before_points[0].tolist(),
                "index_sha256": _index_sha256(indices),
            }
        )
    except Exception as error:
        record["message"] = f"{type(error).__name__}: {error}"
    finally:
        for staged_path in staged_paths:
            staged_path.unlink(missing_ok=True)
    return record


def _obj_files(root: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in sorted(root.iterdir(), key=lambda item: (item.name.casefold(), item.name))
        if path.is_file() and path.suffix.lower() == ".obj"
    }


def _missing_record(
    *,
    filename: str,
    status: str,
    message: str,
    before_output_root: Path,
    aligned_output_root: Path,
    sample_num: int,
) -> dict[str, Any]:
    output_name = Path(filename).with_suffix(".ply").name
    return {
        "filename": filename,
        "status": status,
        "per_tooth_seed": None,
        "vertex_count": None,
        "sample_count": sample_num,
        "output_point_count": None,
        "first_index": None,
        "first_point": None,
        "index_sha256": None,
        "before_output": str(before_output_root / output_name),
        "aligned_output": str(aligned_output_root / output_name),
        "message": message,
    }


def _write_manifest(manifest: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def preprocess_point_clouds(
    *,
    mesh_before: Path | str,
    mesh_aligned: Path | str,
    pcd_before: Path | str,
    pcd_aligned: Path | str,
    manifest_path: Path | str,
    sample_num: int = DEFAULT_SAMPLE_NUM,
    seed: int = DEFAULT_SEED,
    workers: int = 1,
) -> dict[str, Any]:
    """Process all paired OBJ files and always write a deterministic manifest."""

    if sample_num <= 0:
        raise ValueError(f"sample_num must be positive, got {sample_num}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if workers <= 0:
        raise ValueError(f"workers must be positive, got {workers}")

    mesh_before = Path(mesh_before).expanduser().resolve()
    mesh_aligned = Path(mesh_aligned).expanduser().resolve()
    pcd_before = Path(pcd_before).expanduser().resolve()
    pcd_aligned = Path(pcd_aligned).expanduser().resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()

    if not mesh_before.is_dir():
        raise NotADirectoryError(f"before mesh directory does not exist: {mesh_before}")
    if not mesh_aligned.is_dir():
        raise NotADirectoryError(f"aligned mesh directory does not exist: {mesh_aligned}")
    if pcd_before == pcd_aligned:
        raise ValueError("before and aligned output directories must be different")
    pcd_before.mkdir(parents=True, exist_ok=True)
    pcd_aligned.mkdir(parents=True, exist_ok=True)

    before_files = _obj_files(mesh_before)
    aligned_files = _obj_files(mesh_aligned)
    all_filenames = sorted(
        before_files.keys() | aligned_files.keys(), key=lambda name: (name.casefold(), name)
    )
    if not all_filenames:
        raise ValueError(
            "no OBJ meshes found in either the before or aligned input directory"
        )

    records_by_filename: dict[str, dict[str, Any]] = {}
    tasks: list[PointCloudTask] = []
    for filename in all_filenames:
        if filename not in before_files:
            records_by_filename[filename] = _missing_record(
                filename=filename,
                status="missing_before",
                message="aligned mesh exists but corresponding before mesh is missing",
                before_output_root=pcd_before,
                aligned_output_root=pcd_aligned,
                sample_num=sample_num,
            )
            continue
        if filename not in aligned_files:
            records_by_filename[filename] = _missing_record(
                filename=filename,
                status="missing_aligned",
                message="before mesh exists but corresponding ICP-aligned mesh is missing",
                before_output_root=pcd_before,
                aligned_output_root=pcd_aligned,
                sample_num=sample_num,
            )
            continue

        output_name = Path(filename).with_suffix(".ply").name
        tasks.append(
            PointCloudTask(
                filename=filename,
                before_path=str(before_files[filename]),
                aligned_path=str(aligned_files[filename]),
                before_output=str(pcd_before / output_name),
                aligned_output=str(pcd_aligned / output_name),
                sample_num=sample_num,
                per_tooth_seed=derive_per_tooth_seed(seed, filename),
            )
        )

    if workers == 1 or len(tasks) <= 1:
        processed_records = [process_mesh_pair(task) for task in tasks]
    else:
        with multiprocessing.Pool(processes=workers) as pool:
            processed_records = pool.map(process_mesh_pair, tasks)

    for record in processed_records:
        records_by_filename[record["filename"]] = record
    records = [records_by_filename[filename] for filename in all_filenames]
    status_counts = Counter(record["status"] for record in records)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "global_seed": seed,
        "sample_num": sample_num,
        "sampling": {
            "algorithm": "farthest point sampling on before-mesh vertices",
            "seed_derivation": "SeedSequence(global_seed, SHA-256 UTF-8 filename)",
            "correspondence": "the same ordered vertex indices select aligned targets",
        },
        "centroid": "trimesh area-weighted surface centroid, appended as final point",
        "inputs": {
            "mesh_before": str(mesh_before),
            "mesh_aligned": str(mesh_aligned),
        },
        "outputs": {
            "pcd_before": str(pcd_before),
            "pcd_aligned": str(pcd_aligned),
        },
        "counts": {
            "total": len(records),
            "processed": status_counts["processed"],
            "failed": status_counts["failed"],
            "missing_before": status_counts["missing_before"],
            "missing_aligned": status_counts["missing_aligned"],
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "open3d": getattr(o3d, "__version__", None),
            "trimesh": getattr(trimesh, "__version__", None),
        },
        "records": records,
    }
    _write_manifest(manifest, manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sample paired point clouds from before meshes and ICP-aligned copies "
            "of those before meshes. Raw post-treatment meshes are not valid input."
        )
    )
    parser.add_argument(
        "--mesh-before",
        "--mesh_before",
        required=True,
        dest="mesh_before",
        help="directory of before-treatment single-tooth OBJ meshes",
    )
    parser.add_argument(
        "--mesh-aligned",
        "--mesh_aligned",
        required=True,
        dest="mesh_aligned",
        help="directory of ICP-aligned copies of the before meshes",
    )
    parser.add_argument(
        "--pcd-before",
        "--pcd_before",
        required=True,
        dest="pcd_before",
        help="output directory for before point clouds",
    )
    parser.add_argument(
        "--pcd-aligned",
        "--pcd_aligned",
        required=True,
        dest="pcd_aligned",
        help="output directory for aligned target point clouds",
    )
    parser.add_argument(
        "--manifest",
        help=(
            "JSON audit manifest path (default: "
            "<pcd-before>/pointcloud_preprocess_manifest.json)"
        ),
    )
    parser.add_argument(
        "--num-points",
        "--num_points",
        "--sample-num",
        "--sample_num",
        dest="sample_num",
        type=int,
        default=DEFAULT_SAMPLE_NUM,
        help=f"number of FPS vertices before appending the centroid (default: {DEFAULT_SAMPLE_NUM})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"non-negative global seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of worker processes (default: 1)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    manifest_path = args.manifest or str(
        Path(args.pcd_before) / "pointcloud_preprocess_manifest.json"
    )

    try:
        manifest = preprocess_point_clouds(
            mesh_before=args.mesh_before,
            mesh_aligned=args.mesh_aligned,
            pcd_before=args.pcd_before,
            pcd_aligned=args.pcd_aligned,
            manifest_path=manifest_path,
            sample_num=args.sample_num,
            seed=args.seed,
            workers=args.workers,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")

    counts = manifest["counts"]
    print(
        "point-cloud preprocessing: "
        f"processed={counts['processed']}, failed={counts['failed']}, "
        f"missing_before={counts['missing_before']}, "
        f"missing_aligned={counts['missing_aligned']}; manifest={manifest_path}"
    )
    unsuccessful = [
        record for record in manifest["records"] if record["status"] != "processed"
    ]
    for record in unsuccessful:
        print(
            f"[{record['status']}] {record['filename']}: {record['message']}",
            file=sys.stderr,
        )
    return 1 if unsuccessful else 0


if __name__ == "__main__":
    raise SystemExit(main())
