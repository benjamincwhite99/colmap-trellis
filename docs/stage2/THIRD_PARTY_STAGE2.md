# Stage 2 dependency eligibility

This ledger is enforced in code by `stage2.dependencies`. A code license never
implicitly clears model weights, checkpoints, datasets, or transitive packages.

| Dependency | Code license/status | Stage 2 status | Notes |
|---|---|---|---|
| COLMAP | BSD-3-Clause | Production eligible | Baseline and native SfM/MVS profiles. |
| Depth Anything 3 | Apache-2.0 code | Evaluation only | DA3-Base is locally runtime-qualified on the RTX 5070 Ti; the model/checkpoint record remains part of each run manifest. |
| OpenCV 4.13 CUDA build | Apache-2.0 | Production eligible dependency | Local CUMVS build uses CUDA 13.3/SM120 and upstream contrib compatibility commit `f2854f4`. |
| OpenMVS RefineMesh | AGPL-3.0 | Evaluation only | Local adapter/runtime and an offline Phoenix A/B are qualified. Topology-preserving guarded refinement improved numerical metrics but did not remove the SDF terraces; forced remeshing was destructive. Legal decision required before geometry use ships. |
| GLUEMAP | BSD-3-Clause | Evaluation only | Backbone/checkpoint and third-party licenses remain separate. |
| PixSfM | Apache-2.0 | Evaluation only | Runtime/build qualification still required. |
| RoMa | MIT code | Evaluation only | Selected checkpoint and DINO component require a recorded audit. |
| LIMAP | BSD-3-Clause | Evaluation only | Detector/matcher weights are audited independently. |
| CUMVS | Apache-2.0 | Evaluation only | Locally compiled and runtime-qualified with CUDA 13.3/SM120; Phoenix crop integration succeeded but failed quality promotion. |
| CasDiffMVS | Apache-2.0 code | Evaluation only | Adapter exists; checkpoint availability, license, and target-runtime compatibility are still unresolved. |
| VGGT | Research/model terms require separate review | Evaluation only | Wired and runtime-qualified as the fast path's registered low-frequency envelope. Bounded carrier-fit ablations did not restore detail lost by the binary SDF. Checkpoint/model terms remain a separate product gate. |
| CoTracker | CC-BY-NC majority | Blocked | Never used by a production profile. |
| OpenVDB | Apache-2.0 | Production eligible | Python bindings/build must pass capability probe. |
| ReconViaGen | MIT wrapper | Evaluation only | `Stable-X/vggt-object-v0-1` checkpoint license remains unresolved. |
| 2DGS / GFSGS | unresolved end-to-end | Evaluation only | No direct final-mesh authority. |
| Neuralangelo | NVIDIA source terms | Evaluation only | Per-capture training branch only. |
