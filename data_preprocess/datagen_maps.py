"""Generate fixed-resolution tooth meshes with MAPS remeshing."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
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


def expected_face_count(base_size: int, depth: int) -> int:
    """Each MAPS subdivision replaces every triangle with four children."""
    if base_size <= 0:
        raise ValueError("base_size must be positive")
    if depth < 0:
        raise ValueError("depth must be non-negative")
    return base_size * (4 ** depth)


def derive_file_seed(seed: int, filename: str) -> int:
    """Derive a stable per-file seed independent of worker scheduling."""
    digest = hashlib.sha256(f"{seed}:{filename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _load_mesh(mesh_path: Path):
    import trimesh

    mesh = trimesh.load_mesh(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"Expected a single triangular mesh, got {type(mesh).__name__}: "
            f"{mesh_path}"
        )
    return mesh


def _maps_class():
    # The bundled MAPS package retains an absolute ``maps.utils`` import, so
    # make its parent importable for both ``python file.py`` and module imports.
    module_dir = str(Path(__file__).resolve().parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    from maps import MAPS

    return MAPS


def _validated_face_count(mesh_path: Path, expected: int) -> int:
    face_count = int(_load_mesh(mesh_path).faces.shape[0])
    if face_count != expected:
        raise ValueError(
            f"Expected {expected} faces but found {face_count}: {mesh_path}"
        )
    return face_count


def remesh_shape(
    input_path: Path,
    output_path: Path,
    base_size: int = 256,
    depth: int = 3,
    timeout: float = 20.0,
    seed: int = 42,
    overwrite: bool = False,
) -> tuple[str, int, bool]:
    """Remesh one tooth and return ``(filename, output_faces, reused)``."""
    expected = expected_face_count(base_size, depth)
    if output_path.exists() and not overwrite:
        return input_path.name, _validated_face_count(output_path, expected), True

    file_seed = derive_file_seed(seed, input_path.name)
    random.seed(file_seed)
    try:
        import numpy as np

        np.random.seed(file_seed)
    except ImportError:
        # trimesh/MAPS will provide a clearer dependency error immediately below.
        pass

    mesh = _load_mesh(input_path)
    MAPS = _maps_class()
    maps = MAPS(
        mesh.vertices,
        mesh.faces,
        base_size=base_size,
        timeout=timeout,
        verbose=False,
    )
    if int(maps.base_size) != base_size:
        raise RuntimeError(
            f"MAPS reached {maps.base_size} base faces instead of {base_size} "
            f"for {input_path.name}; the {timeout:g}s decimation timeout may have expired"
        )
    remeshed = maps.mesh_upsampling(depth=depth)
    output_faces = int(remeshed.faces.shape[0])
    if output_faces != expected:
        raise RuntimeError(
            f"MAPS returned {output_faces} faces instead of {expected} for "
            f"{input_path.name}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
    )
    try:
        remeshed.export(temporary_path)
        _validated_face_count(temporary_path, expected)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return input_path.name, output_faces, False


def _remesh_task(
    task: tuple[Path, Path, int, int, float, int, bool]
) -> tuple[str, int, bool]:
    return remesh_shape(*task)


def run_maps(
    input_dir: Path,
    output_dir: Path,
    base_size: int,
    depth: int,
    timeout: float,
    seed: int,
    workers: int,
    overwrite: bool = False,
) -> list[tuple[str, int, bool]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    expected_face_count(base_size, depth)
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
            base_size,
            depth,
            timeout,
            seed,
            overwrite,
        )
        for path in inputs
    ]
    results: list[tuple[str, int, bool]] = []
    failures: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_remesh_task, task): task[0].name for task in tasks}
        for future in as_completed(futures):
            filename = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append(f"{filename}: {exc}")
    if failures:
        raise RuntimeError(
            f"MAPS remeshing failed for {len(failures)}/{len(tasks)} meshes:\n"
            + "\n".join(sorted(failures))
        )
    return sorted(results, key=lambda item: item[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--simplify", dest="input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_maps(
        input_dir=args.input,
        output_dir=args.output,
        base_size=args.base_size,
        depth=args.depth,
        timeout=args.timeout,
        seed=args.seed,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    reused = sum(int(item[2]) for item in results)
    expected = expected_face_count(args.base_size, args.depth)
    print(
        f"MAPS complete: {len(results)} meshes ({reused} reused), "
        f"{expected} faces per mesh"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
