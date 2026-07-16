# Stage 2 project guidance

## Read first

1. `README.md`
2. `docs/stage2/STAGE2-STATUS-2026-07-15.md`
3. `docs/plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md`
4. `docs/stage2/STAGE2-RUNBOOK.md`
5. `docs/stage2/STAGE2-IMPLEMENTATION.md`

## Boundaries

- This is an independent repository for Stage 2 research.
- Customer capture remains one ordinary phone video.
- The classical measured COLMAP HQ 500K result is the quality control.
- Keep the uniform-256 binary-SDF stack as coarse/fallback research; do not present it as the HQ path.
- Do not add a new backend before the documented masked-COLMAP baseline and 48/64-view comparison are measured.
- DSINE normal refinement remains in the separate `vggt-dsine-refiner` repository.
- TRELLIS AI-worker runtime work remains in `trellis2-vram-test`.

## Local-only state

Never commit `weights/`, outputs, run directories, environments, caches, downloaded source trees, videos, or meshes. Promote small durable findings into authored reports.

## Execution and validation

- Use `Ubuntu-24.04` and `/home/ben/photo3d-pipeline/.venv/bin/python`.
- Set `PYTHONPATH` so this repository's `stage2` package is importable.
- Use a new immutable run ID and preserve existing runs.
- Run the narrowest relevant tests, then `tests/test_stage2_core.py` and `tests/test_hq500k_pipeline.py` when the orchestration boundary changes.
- Distinguish implemented, wired, runtime-qualified, benchmarked, and promoted status.

## Git and handoffs

- Preserve the dirty worktree and stage explicit paths only.
- Verify `origin` before pushing.
- Keep current status, runbooks, recovery hashes, and next steps consistent with source and artifacts.
