"""Simplify repaired single-tooth meshes to a fixed face count."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable


def list_mesh_files(input_dir: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".obj"
        ),
        key=lambda path: path.name,
    )


def _load_mesh(mesh_path: Path):
    import trimesh

    mesh = trimesh.load_mesh(str(mesh_path))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"Expected a single triangular mesh, got {type(mesh).__name__}: "
            f"{mesh_path}"
        )
    return mesh


def _validated_face_count(mesh_path: Path, expected: int | None = None) -> int:
    face_count = int(_load_mesh(mesh_path).faces.shape[0])
    if face_count <= 0:
        raise ValueError(f"Mesh has no faces: {mesh_path}")
    if expected is not None and face_count != expected:
        raise ValueError(
            f"Expected {expected} faces but found {face_count}: {mesh_path}"
        )
    return face_count


def simplify_mesh(
    input_path: Path,
    output_path: Path,
    target_faces: int = 256,
    aggressiveness: int = 7,
    preserve_border: bool = True,
    overwrite: bool = False,
) -> tuple[str, int, bool]:
    """Simplify one mesh and return ``(filename, output_faces, reused)``."""
    if output_path.exists() and not overwrite:
        return input_path.name, _validated_face_count(output_path, target_faces), True

    import pyfqmr

    mesh = _load_mesh(input_path)
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(mesh.vertices, mesh.faces)
    simplifier.simplify_mesh(
        target_count=target_faces,
        aggressiveness=aggressiveness,
        preserve_border=preserve_border,
        verbose=0,
    )
    vertices, faces, _normals = simplifier.getMesh()
    if int(faces.shape[0]) != target_faces:
        raise RuntimeError(
            f"pyfqmr returned {faces.shape[0]} faces instead of {target_faces} "
            f"for {input_path.name}"
        )
    mesh.vertices = vertices
    mesh.faces = faces

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
    )
    try:
        mesh.export(temporary_path)
        output_faces = _validated_face_count(temporary_path, target_faces)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return input_path.name, output_faces, False


def _simplify_task(
    task: tuple[Path, Path, int, int, bool, bool]
) -> tuple[str, int, bool]:
    return simplify_mesh(*task)


def run_simplify(
    input_dir: Path,
    output_dir: Path,
    target_faces: int,
    aggressiveness: int,
    preserve_border: bool,
    workers: int,
    overwrite: bool = False,
) -> list[tuple[str, int, bool]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if target_faces <= 0:
        raise ValueError("target_faces must be positive")
    if aggressiveness < 0:
        raise ValueError("aggressiveness must be non-negative")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = list_mesh_files(input_dir)
    if not inputs:
        raise FileNotFoundError(f"No OBJ meshes found in {input_dir}")
    tasks = [
        (
            path,
            output_dir / path.name,
            target_faces,
            aggressiveness,
            preserve_border,
            overwrite,
        )
        for path in inputs
    ]
    results: list[tuple[str, int, bool]] = []
    failures: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_simplify_task, task): task[0].name for task in tasks}
        for future in as_completed(futures):
            filename = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append(f"{filename}: {exc}")
    if failures:
        raise RuntimeError(
            f"Simplification failed for {len(failures)}/{len(tasks)} meshes:\n"
            + "\n".join(sorted(failures))
        )
    return sorted(results, key=lambda item: item[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        "--manifold",
        "--manifold_before",
        dest="input",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        "--simplify",
        "--simplify_before",
        dest="output",
        type=Path,
        required=True,
    )
    parser.add_argument("--target-faces", type=int, default=256)
    parser.add_argument("--aggressiveness", type=int, default=7)
    parser.add_argument(
        "--preserve-border",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_simplify(
        input_dir=args.input,
        output_dir=args.output,
        target_faces=args.target_faces,
        aggressiveness=args.aggressiveness,
        preserve_border=args.preserve_border,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    reused = sum(int(item[2]) for item in results)
    print(f"Simplification complete: {len(results)} meshes ({reused} reused)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
