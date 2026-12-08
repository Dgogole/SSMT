"""Repair single-tooth meshes with the vendored Manifold executable."""

from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFOLD_BIN = REPO_ROOT / "Manifold" / "build" / "manifold"


def list_mesh_files(input_dir: Path) -> list[Path]:
    """Return OBJ inputs in a stable, case-sensitive filename order."""
    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".obj"
        ),
        key=lambda path: path.name,
    )


def _face_count(mesh_path: Path) -> int:
    # Keep heavyweight geometry dependencies out of module import so ``--help``
    # remains usable before the preprocessing environment is activated.
    import vedo

    return int(len(vedo.Mesh(str(mesh_path)).cells))


def repair_mesh(
    input_path: Path,
    output_path: Path,
    manifold_bin: Path,
    resolution_scale: float = 1.2,
    overwrite: bool = False,
) -> tuple[str, int, bool]:
    """Repair one mesh and return ``(filename, output_faces, reused)``."""
    if output_path.exists() and not overwrite:
        output_faces = _face_count(output_path)
        if output_faces <= 0:
            raise ValueError(f"Existing Manifold output is empty: {output_path}")
        return input_path.name, output_faces, True

    original_faces = _face_count(input_path)
    if original_faces <= 0:
        raise ValueError(f"Input mesh has no faces: {input_path}")
    resolution = max(1, int(original_faces * resolution_scale))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}"
    )
    try:
        completed = subprocess.run(
            [str(manifold_bin), str(input_path), str(temporary_path), str(resolution)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip()
            raise RuntimeError(
                f"Manifold failed for {input_path.name} with exit code "
                f"{completed.returncode}: {detail or 'no stderr'}"
            )
        if not temporary_path.is_file():
            raise RuntimeError(f"Manifold produced no output for {input_path.name}")
        output_faces = _face_count(temporary_path)
        if output_faces <= 0:
            raise RuntimeError(f"Manifold produced an empty mesh for {input_path.name}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return input_path.name, output_faces, False


def _repair_task(task: tuple[Path, Path, Path, float, bool]) -> tuple[str, int, bool]:
    return repair_mesh(*task)


def run_manifold(
    input_dir: Path,
    output_dir: Path,
    manifold_bin: Path,
    resolution_scale: float,
    workers: int,
    overwrite: bool = False,
) -> list[tuple[str, int, bool]]:
    if workers <= 0:
        raise ValueError("workers must be positive")
    if resolution_scale <= 0:
        raise ValueError("resolution_scale must be positive")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not manifold_bin.is_file():
        raise FileNotFoundError(
            f"Manifold executable does not exist: {manifold_bin}. "
            "Build it with `cmake -S Manifold -B Manifold/build && "
            "cmake --build Manifold/build --config Release`."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = list_mesh_files(input_dir)
    if not inputs:
        raise FileNotFoundError(f"No OBJ meshes found in {input_dir}")
    tasks = [
        (path, output_dir / path.name, manifold_bin, resolution_scale, overwrite)
        for path in inputs
    ]
    results: list[tuple[str, int, bool]] = []
    failures: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_repair_task, task): task[0].name for task in tasks}
        for future in as_completed(futures):
            filename = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # surfaced and summarized after all workers finish
                failures.append(f"{filename}: {exc}")
    if failures:
        raise RuntimeError(
            f"Manifold failed for {len(failures)}/{len(tasks)} meshes:\n"
            + "\n".join(sorted(failures))
        )
    return sorted(results, key=lambda item: item[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", "--dataroot", dest="input", type=Path, required=True
    )
    parser.add_argument(
        "--output", "--manifold", dest="output", type=Path, required=True
    )
    parser.add_argument("--manifold-bin", type=Path, default=DEFAULT_MANIFOLD_BIN)
    parser.add_argument("--resolution-scale", type=float, default=1.2)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_manifold(
        input_dir=args.input,
        output_dir=args.output,
        manifold_bin=args.manifold_bin,
        resolution_scale=args.resolution_scale,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    reused = sum(int(item[2]) for item in results)
    print(f"Manifold complete: {len(results)} meshes ({reused} reused)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
