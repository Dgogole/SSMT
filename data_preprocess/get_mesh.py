"""Redirect the historical entry-point path to the released tooth pipeline.

The earlier version of this file implemented an unrelated nearest-vertex JSON
label workflow and was not the pipeline used to build the SSMT artifacts.  New
This preserves the path, not the former command-line contract. New code should
invoke :mod:`data_preprocess.segment_teeth` directly.
"""

try:
    from .segment_teeth import main
except ImportError:  # Support ``python data_preprocess/get_mesh.py``.
    from segment_teeth import main


if __name__ == "__main__":
    raise SystemExit(main())
