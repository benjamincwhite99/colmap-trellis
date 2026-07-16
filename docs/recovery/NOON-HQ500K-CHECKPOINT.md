# Classical Stage 2 HQ 500K checkpoint

Captured 2026-07-15 at the end of the detail-quality session.

## The path to preserve

```text
one Phoenix phone video
  -> selected lossless frames
  -> COLMAP sparse solve and bundle adjustment
  -> detail_strict PatchMatch
  -> strict StereoFusion
  -> screened Poisson depth 10
  -> fill/repair and Taubin smoothing
  -> 500K classical base
  -> bounded Stage 2 evidence fit
  -> normalized STL and HQ GLB
```

This is the path that produced the smooth, known-good 500K result. The costly
part was classical dense COLMAP; PatchMatch alone took about 106 minutes. The
later Stage 2 500K export reused that measured reconstruction and took only a
few minutes.

## New canonical baseline

`hq500k_pipeline.py` is the clean orchestration baseline derived from the
producing lineage. It retains the measured geometry path through repaired
high-poly Poisson output, then runs the classical Stage 2 evidence fit and 500K
export directly. It intentionally omits the old decimation, texture, preview,
and package tail because those artifacts did not feed the accepted Stage 2
surface.

It also writes `metadata/hq500k_baseline_spec.json` with the input hash, full
resolved graph, parameters, runtime tools, and hashes of the entry point,
parent engine, and the classical Stage 2 dependency closure. Unrelated hybrid
research modules are outside that source closure. Resume fails closed if any
of the baseline's immutable values drift.

Completion also fails closed unless the final candidate has exactly 500,000
triangles, is watertight, winding-consistent, one component, has no held-out
leakage, and completes at least two held-out evaluations.

## Guarded launcher

Run from PowerShell:

```powershell
& '.\colmap-trellis\scripts\run_classical_hq500k.ps1' `
  -JobDir 'jobs-ai\phoenix-hq500k-rebuild-NEW' `
  -RunId 'phoenix-core-hq500k-rebuild-NEW'
```

Print the resolved command without running it:

```powershell
& '.\colmap-trellis\scripts\run_classical_hq500k.ps1' -PrintOnly
```

The PowerShell launcher calls the new `hq500k_pipeline.py` entry point. The
Python baseline owns and audits `detail_strict`, strict fusion, lossless Stage 2
frames, native maximum 1600, 500K base/target triangles, 12,000 evidence samples
per view, SDF resolution 256, and held-out evaluation size 512. It refuses to
overwrite the immutable producing job or reuse its run ID. Pass `-Resume` only
for a job originally created by this new baseline with unchanged source hashes.

## Actual producing history

The fresh parent job was started at 12:00 PM with:

```powershell
wsl -d Ubuntu-24.04 -u ben `
  --cd 'C:\Users\Ben\Desktop\3d Model Pipeline Worker' -- `
  /home/ben/photo3d-pipeline/.venv/bin/python reconstruction_pipeline.py `
  --input jobs-ai/phase-b-phoenix/raw/IMG_1901.MOV `
  --job-dir jobs-ai/stage2-phoenix-core-v1-20260715 `
  --tier print `
  --dense-profile detail_strict `
  --stage2-lossless-frames `
  --stage2-run-id phoenix-core-v1 `
  --stage2-profile core-v1 `
  --stage2-execute `
  --stage2-native-max 1600 `
  --stage2-base-triangles 50000 `
  --stage2-target-triangles 80000 `
  --stage2-evidence-per-view 5000 `
  --stage2-sdf-resolution 128 `
  --stage2-evaluation-max-size 384
```

After fixing Stage 2 integration errors and retaining the completed classical
job, the final 500K run was started at 2:47 PM by calling `run_job` on that
cached job with these resolved settings:

```text
tier=print
surface=auto
dense_profile=detail_strict
sam2_carve_profile=off
coverage_selection=off
stage2_lossless_frames=true
stage2_run_id=phoenix-core-hq500k-v1
stage2_profile=core-v1-hq500k
stage2_execute=true
stage2_native_max=1600
stage2_base_triangles=500000
stage2_target_triangles=500000
stage2_evidence_per_view=12000
stage2_sdf_resolution=256
stage2_evaluation_max_size=512
```

The new baseline carries the final resolved settings into a clean,
non-redundant video-to-model route. It is the canonical rebuild entry point,
but not a claim of byte-identical reproduction.

## Immutable known-good result

```text
job: jobs-ai/stage2-phoenix-core-v1-20260715
run: jobs-ai/stage2-phoenix-core-v1-20260715/stage2/runs/phoenix-core-hq500k-v1
profile: core-v1-hq500k
candidate: cand_0f52fdc62f6b4969
```

| Artifact | SHA-256 |
|---|---|
| `exports/model_normalized.stl` | `5078C2FC6F019D2D1095B8AEC6F30B9EA0487D465B7594940A1481F9112A9ACF` |
| `exports/model_hq.glb` | `0E45EAA06BEAD47D47CFB39546FF5C57E7F6FED0DCF9F41B28FA8E10433397AC` |

The Desktop copies currently byte-match these immutable exports.

## Source-recovery limit

The producing run recorded exact SHA-256 hashes for the Stage 2 package, but
the parent pipeline did not record a clean Git commit or a hash of
`reconstruction_pipeline.py`. Later work changed that pipeline and 14 of the 55
hashed Stage 2 source files. Therefore:

- exact artifact recovery is guaranteed from the immutable exports;
- the pipeline route and resolved settings are now pinned by this checkpoint;
- a fresh source rebuild is best-effort and must use a new job/run ID;
- do not describe a fresh rebuild as byte-identical unless its output hashes
  actually match.
