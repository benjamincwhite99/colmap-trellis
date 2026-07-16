# Stage 2 implementation index

Updated 2026-07-15.

Stage 2 is an isolated experiment system for evidence-accounted reconstruction.
It contains two executable candidate stacks, but neither is automatically
promoted into the production path. The planned `masked_colmap_hq` profile is
not yet an executable third stack.

Read these documents in order:

1. [`STAGE2-STATUS-2026-07-15.md`](STAGE2-STATUS-2026-07-15.md) - what exists,
   what ran, and the Phoenix results.
2. [`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md) -
   the next quality-first implementation, test matrix, and promotion gates.
3. [`HQ-500K-RECOVERY.md`](../recovery/HQ-500K-RECOVERY.md) - exact known-good artifact
   hashes, recovery commands, lineage, and rebuild caveats.
4. [`STAGE2-RUNBOOK.md`](STAGE2-RUNBOOK.md) - exact local commands and artifact
   locations.
5. [`STAGE2-NEXT-STEPS.md`](STAGE2-NEXT-STEPS.md) - prioritized implementation
   and benchmark work.
6. [`STAGE-2-UPGRADES.md`](../research/STAGE-2-UPGRADES.md) - the broader research and
   product roadmap.
7. [`THIRD_PARTY_STAGE2.md`](THIRD_PARTY_STAGE2.md) - dependency and license
   eligibility.

## Status vocabulary

- **Implemented:** source and contract tests exist.
- **Wired:** reachable from an executable Stage 2 DAG.
- **Runtime-qualified:** the external executable/model has run in the target
  local environment.
- **Benchmarked:** a leakage-aware candidate and metrics exist for Phoenix.
- **Promoted:** benchmark-derived gates allow the result to influence the
  accepted production path.

These terms are intentionally separate. A backend adapter is not a runtime
qualification, and a completed smoke test is not a quality promotion.

## Executable stacks

### `classical_core`

This stack starts from the parent's COLMAP dense workspace:

```text
existing COLMAP depth/fusion
  -> surface evidence
  -> master SDF/prior accounting
  -> constrained fitting and adaptive extraction
  -> held-out record-only evaluation
  -> isolated GLB/STL
```

It remains the classical surface-quality control,
`phoenix-core-hq500k-v1`, but it does not eliminate the expensive COLMAP
PatchMatch stage.

### `hybrid_fast_hq`

This stack branches after sparse SfM and masks:

```text
COLMAP sparse cameras
  -> DA3 pose-conditioned depth
  -> VGGT conservative object envelope
  -> camera-ray coarse SDF
  -> coherent CUMVS crop witnesses
  -> authoritative master SDF
  -> post-SDF CasDiff uncertainty routing and optional witnesses
  -> final SDF
  -> adaptive extraction
  -> held-out record-only evaluation
  -> isolated GLB/STL
```

The parent graph deliberately omits full COLMAP dense reconstruction, Poisson,
old decimation, texturing, and old exports under this profile. VGGT and CUMVS
have run successfully on a fresh Phoenix video-to-STL job. CasDiffMVS inference
and GLUEMAP remain gated/diagnostic adapters with zero influence on that run.

The full detail-quality pass subsequently established that this profile's
uniform 256 binary SDF is a hard visible quality ceiling. Keep the profile for
fast coarse/fallback use and research, not as the current HQ implementation
target. The next HQ work is the measured `masked_colmap_hq` plan linked above.

## Implemented foundation

- Coordinate-frame, transform, scale, candidate, evidence, depth-observation,
  and evaluation contracts with schema and round-trip validation.
- Atomic artifacts, run locking, content-addressed DAG steps, transitive
  prerequisites, failed-step records, immutable held-outs/seeds/scale, and
  isolated aliases.
- Lossless capture auditing, native image transforms, calibration segments,
  dense workspaces, auxiliary localization, video graphs, and frame selection.
- COLMAP depth/normal/consistency parsing, transparent confidence channels,
  appearance stability, frequency escrow, and estimator/split agreement.
- Deterministic similarity registration, bounded local alignment,
  confidence-weighted fitting, and adaptive topology.
- Sparse master SDF storage and authoritative extraction with source and
  prior-only provenance.
- Record-only held-out rendering, print checks, slicer hooks, promotion-gate
  framework, and benchmark catalog validation.
- Backend adapters for COLMAP, OpenMVS RefineMesh, DA3, CUMVS, CasDiffMVS,
  PixSfM, RoMa, GLUEMAP, LIMAP, Gaussian witnesses, neural SDFs, and gated
  generative systems.

Several research modules are contract-complete but have not been runtime or
quality qualified. See the status truth table rather than inferring completion
from the number of files under `stage2/`.

## Parent integration

The production pipeline accepts Stage 2 bootstrap and execution parameters.
Runs remain under:

```text
<job>/stage2/runs/<run_id>/
```

For `hybrid_fast_hq`, `active_stage_graph()` stops the parent after sparse SfM,
runs aligned masks, then invokes `RunStage2Core`. For other profiles, the
normal parent path remains intact and Stage 2 is appended as an isolated
candidate.

Physical output uses `OUTPUT_MM` only when a known distance and two picked mesh
points are supplied. Otherwise it uses `OUTPUT_NORMALIZED`; millimetre
wall/feature checks are disabled and the STL is named `model_normalized.stl`.

## Quick diagnostics

From WSL, with the repository root as the current directory:

```bash
export PYTHONPATH="$PWD/colmap-trellis"
PY=/home/ben/photo3d-pipeline/.venv/bin/python

$PY -m stage2.cli audit-dependencies
$PY -m stage2.cli video-graph 120
$PY -m stage2.cli validate-benchmark colmap-trellis/benchmarks/catalog.json
$PY colmap-trellis/tests/test_stage2_core.py
```

For DA3 and hybrid execution commands, use `STAGE2-RUNBOOK.md`.

## Not complete or promoted

- The fresh hybrid matches the classical held-out silhouette mean at a 5:16
  customer-path runtime, but its surface is visibly grainy/blocky and shallow
  relief is poor. Silhouette metrics do not validate detail fidelity.
- VGGT background isolation is wired and runtime-qualified as a conservative
  low-frequency envelope; it must not be treated as measured detail.
- CUMVS crop routing and master-SDF weighting require source ablation and
  bounded residual fitting. Sparse oriented-point fusion may be adding grain.
- The uniform 256 SDF is a likely detail-resolution ceiling; adaptive or
  multiresolution narrow-band extraction is not implemented.
- The current 500,000-triangle target is only a ceiling; the fresh extraction
  produced 251,182 triangles and does not subdivide to spend the remainder.
- Held-out depth/normal and explicit roughness/relief metrics are not complete.
- CasDiffMVS has no cleared, qualified checkpoint/runtime in the current runs.
- GLUEMAP has not completed a qualified Phoenix camera A/B.
- Numerical routing, deviation, line, and promotion thresholds are not
  benchmark-calibrated.
- The 15-30-object ground-truth corpus and physical-print protocol have not
  been completed.
- Modal does not yet package and qualify the local DA3/CUMVS stack.
- Point-conditioned ReconViaGen remains contingent on the real checkpoint
  input contract; no fake conditioning is allowed.

Until those prerequisites are satisfied, all research candidates remain
record-only or evaluation-only and the classical production path remains the
fallback.
