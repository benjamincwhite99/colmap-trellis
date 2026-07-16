# Phoenix HQ 500K artifact recovery

Updated 2026-07-15.

This document preserves the exact known-good classical HQ artifact and the
evidence needed to recover it without reconstructing the video again.

## Exact desktop artifacts

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `C:\Users\Ben\Desktop\phoenix_stage2_HQ_500k.stl` | 25,000,084 | `5078C2FC6F019D2D1095B8AEC6F30B9EA0487D465B7594940A1481F9112A9ACF` |
| `C:\Users\Ben\Desktop\phoenix_stage2_HQ_500k.glb` | 8,998,228 | `0E45EAA06BEAD47D47CFB39546FF5C57E7F6FED0DCF9F41B28FA8E10433397AC` |

These files byte-match the immutable exports under:

```text
job: jobs-ai/stage2-phoenix-core-v1-20260715
run: jobs-ai/stage2-phoenix-core-v1-20260715/stage2/runs/phoenix-core-hq500k-v1
profile: core-v1-hq500k
candidate: cand_0f52fdc62f6b4969
```

Canonical sources:

```text
STL: jobs-ai/stage2-phoenix-core-v1-20260715/stage2/runs/phoenix-core-hq500k-v1/exports/model_normalized.stl
GLB: jobs-ai/stage2-phoenix-core-v1-20260715/stage2/runs/phoenix-core-hq500k-v1/exports/model_hq.glb
```

## Byte-exact recovery

From PowerShell at the workspace root:

```powershell
$run = 'C:\Users\Ben\Desktop\3d Model Pipeline Worker\jobs-ai\stage2-phoenix-core-v1-20260715\stage2\runs\phoenix-core-hq500k-v1\exports'
$desktop = 'C:\Users\Ben\Desktop'

Copy-Item -LiteralPath "$run\model_normalized.stl" `
  -Destination "$desktop\phoenix_stage2_HQ_500k.stl" -Force
Copy-Item -LiteralPath "$run\model_hq.glb" `
  -Destination "$desktop\phoenix_stage2_HQ_500k.glb" -Force

Get-FileHash -Algorithm SHA256 -LiteralPath "$desktop\phoenix_stage2_HQ_500k.stl"
Get-FileHash -Algorithm SHA256 -LiteralPath "$desktop\phoenix_stage2_HQ_500k.glb"
```

The returned hashes must exactly equal the two values above. This recovery is
preferred to a rerun because it restores the already-validated bytes.

Do not reuse or overwrite the immutable run ID. If the run directory is ever
moved, preserve the whole directory plus this document and verify hashes after
copying.

## Lineage and measured result

The final 500K Stage 2 surface came from the classical measured pipeline:

```text
one Phoenix phone video
  -> COLMAP sparse solve
  -> detail_strict PatchMatch
  -> strict stereo fusion
  -> screened Poisson depth 10
  -> fill/repair + Taubin 8
  -> 500K classical base candidate
  -> bounded Stage 2 evidence fit
  -> normalized STL and HQ GLB
```

Recorded facts:

- 198 candidate frames; 100 selected frames;
- 93 dense views and 186 photometric/geometric depth maps;
- PatchMatch: window radius 7, 25 samples, 7 iterations;
- strict fusion: reprojection error 1.5, depth error 0.005, normal error 5;
- 1,105,314 fused points;
- raw Poisson: 1,729,209 triangles at depth 10;
- filled high-poly mesh: 1,612,538 triangles, watertight;
- final artifact: 500,000 triangles, watertight, winding-consistent, one
  component;
- normalized volume: `0.2945676762`;
- held-out silhouette IoUs: `0.7098498 / 0.8327946 / 0.8688866 /
  0.7063919`, mean `0.7794807`;
- held-out boundary distances: `4.798885 / 2.732798 / 2.588394 /
  6.304296` px, mean `4.106093` px.

Key artifact hashes inside the lineage:

| Artifact | SHA-256 |
|---|---|
| parent `mesh/filled_highpoly.ply` | `10050681FD0CFEC0FAF1B33C25C4D48B5D4B6A255FE0D106196A9F5CE0951299` |
| Stage 2 `dense_candidates/base_surface.ply` | `A75E5ABEA5874F03134AD6BF0F2D9C8A20308968AB47E107E26B9117B26ECF88` |
| final `steps/adaptive_extract/surface.ply` | `B42A5804096762D6306B48932DE1FED3E46024FFC019544B07ECB1B6BFEF3749` |

The Stage 2 evidence fit moved the already-good classical base only slightly.
The surface character visible in the HQ artifact primarily comes from measured
COLMAP dense reconstruction plus Poisson, not from the later binary-SDF fast
hybrid.

## Best-effort fresh rebuild recipe

Use this only if the immutable exports and intermediate artifacts are lost.
Create a new job and run ID; never overwrite the known-good run.

```bash
cd "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker"
export PYTHONPATH="$PWD/colmap-trellis"
PY=/home/ben/photo3d-pipeline/.venv/bin/python

$PY reconstruction_pipeline.py \
  --input jobs-ai/stage2-phoenix-core-v1-20260715/raw/IMG_1901.MOV \
  --job-dir jobs-ai/phoenix-hq500k-rebuild-NEW \
  --tier print \
  --dense-profile detail_strict \
  --sam2-carve-profile off \
  --coverage-selection off \
  --stage2-lossless-frames \
  --stage2-run-id phoenix-core-hq500k-rebuild-NEW \
  --stage2-profile core-v1-hq500k \
  --stage2-execute \
  --stage2-native-max 1600 \
  --stage2-base-triangles 500000 \
  --stage2-target-triangles 500000 \
  --stage2-evidence-per-view 12000 \
  --stage2-sdf-resolution 256 \
  --stage2-evaluation-max-size 512
```

Before using this command, confirm the current CLI help still accepts every
flag. The original quality report preserves the important settings, but it did
not preserve a clean source-code snapshot or an exact command line. The repo is
now modified beyond that run, so a fresh rebuild is not guaranteed to be
byte-identical or numerically identical. Exact recovery is possible from the
stored immutable exports; exact reproduction from source is not currently
guaranteed.

## Preservation checklist

1. Keep both immutable export files and the whole run directory.
2. Keep the parent job's `quality_report.json`, manifests, dense workspace, and
   `mesh/filled_highpoly.ply`.
3. Record a clean source commit and command line for every future promoted run.
4. Copy promoted artifacts by hash, not by a visually similar filename.
5. Never treat `hybrid_fast_hq` 500K subdivision as equivalent to this artifact;
   its representation and surface quality are different.
