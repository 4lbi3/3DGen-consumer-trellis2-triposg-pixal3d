# Geometry follow-up, December 12, 2026

The [earlier measurements](REVIEW_DEC06_FOLLOWUP.md) reproduce the regression on a complex
imported mesh at 20,000 faces. The [new measurements](review-dec06-geometry.json) cover the
same object, its low-poly derivative, three synthetic meshes and a direct decode. The
baseline uses the projection and hidden-face functions from 577fb7c in the same exporter.
For the four previously failing comparisons the baseline GLBs match the earlier SHA-256
hashes exactly. This isolates the geometry change from other changes to the exporter.

## What changed

On the complex input at full projection, 232 of 4,666,468 faces were outside the projection
bounds on the baseline. Propagating the required holds changed a few hundred vertices.
Recomputing the collapse order from those positions changed surfaces far from those vertices.
With projection off, densely sampling the interiors of coarse source faces before decimation
also changed the allocation of triangles across the model. Even removing only complete
hidden components before meshoptimizer still produced a 25-pixel T2 region in an isolated
replay with the saved projection input.

* CuMesh uses the positions after the fixed damping passes for collapse costs and carries
  the converged positions with the same boundary weights, edge merges and index compaction.
  The meshoptimizer path applies its weld and fetch maps to the converged positions.
  The projection guard checks all faces again after each hold. A fallback discards the
  cost plan and returns the original positions. One-sided hole filling and external
  simplifiers without payload support use the converged positions directly.
* The first visibility test uses vertices, centroids and edge midpoints for the initial
  cut. The second test samples the interiors of large source triangles and renders all
  views again on the final positions. It deletes only entire connected components for
  which every face is hidden. It can leave some hidden triangles attached to visible
  surfaces and may finish below the requested face budget. The flood fill uses the same
  grid spacing and six-neighbor connectivity. It runs on the CPU within the padded source
  bounds while the GPU renders the views.
* Rebuild the CuMesh extension with setup before testing. The extra coordinate tensor
  costs 12 bytes per projected vertex when further holds are required. The native kernel
  reuses its previous vertex buffer as scratch space. Peak changes below are measurements
  on these inputs, not a bound for larger resolutions.

## Results

Linux on Vast, RTX 3060 12 GB, PyTorch 2.6.0+cu124, 512 pipeline, 1024 texture, two-sided
remesh. Each comparison uses 26 views at 512 pixels per side. T1 requires minimum IoU at
least 0.999. T2 limits both lost interior coverage and depth increases over two voxels to
0.1% per view, with no eight-connected region of nine pixels or more. T3 limits the
candidate-to-reference p99 distance to one voxel. T4 permits the larger of 5% or two
seconds of added export time, and at most 64 MiB more allocated GPU memory.
Time and memory columns are candidate minus baseline. Each timing is a single comparison.

| Input and simplifier | Target | Projection | Min IoU | Largest T2 region (px) | T3 p99 (voxels) | Time (s) | Peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Imported, meshoptimizer | 20,000 | 1 | 1.000000 | 1 | <0.000001 | -0.112 | -6.729 |
| Imported, CuMesh | 20,000 | 1 | 0.999976 | 0 | 0.000099 | -0.434 | -7.465 |
| Imported, meshoptimizer | 20,000 | 0 | 1.000000 | 0 | <0.000001 | -0.851 | -7.876 |
| 19,806 faces, meshoptimizer | 20,000 | 1 | 1.000000 | 0 | <0.000001 | -0.023 | +0.383 |
| Identical code, meshoptimizer | 20,000 | 1 | 1.000000 | 0 | <0.000001 | -0.079 | +0.000 |
| Translated, CuMesh | 200,000 | 1 | 1.000000 | 0 | <0.000001 | +0.372 | -0.001 |
| Thin, CuMesh | 200,000 | 1 | 1.000000 | 0 | <0.000001 | -0.756 | -0.018 |
| Ring, CuMesh | 200,000 | 1 | 1.000000 | 0 | <0.000001 | +0.086 | -0.013 |
| Direct decode, CuMesh | 200,000 | 1 | 1.000000 | 0 | <0.000001 | -0.043 | -86.917 |

All nine comparisons passed. Projection left zero faces outside the orientation and area
bounds in every projected candidate. All four source-relative comparisons found zero new
lost interior pixels. Existing losses remain. For example, on the complex mesh with full
projection the largest such region was 12 pixels with meshoptimizer and 60 with CuMesh
in both the reference and the candidate. At zero projection the second pass removed 1,216
faces without changing silhouette coverage.

The reverse distance in the JSON includes intentionally deleted internal surfaces. The
separate source-relative diagnostic excludes the one-pixel silhouette rim and measures
newly lost interior coverage relative to the imported GLB. It does not replace T2 or prove
that the source or the baseline is watertight.

As a separate geometry-only check the default 512 export passed T1 through T3 against the
archived normal-mode GLB from 83dd688. No timing comparison was made across those runs.
The native 512 run reproduced the same GLB byte for byte in the normal and staged paths.
Changing the cut-out fed a new conditioning tensor to the sampler and changed the GLB while
leaving the saved shape state intact.

The identical-code control compares both visibility inputs, both masks and the final GLB.
The CPU negative control still detects a 36-pixel opening despite IoU above 0.999.
The CPU checks also exercise the two-stage removal on open and closed boxes, 9,000
projection cases, a terminal flip and the fallback. The GPU transport check compares the
collapse topology and coordinates under a known translation through both simplifiers.
The 18 CPU suites and the 16 candidate checks from the CI workflow passed on Vast.
The final verifier was also run in both CPU environments. The saved GPU records were
checked again with the final verdict, requiring the second visibility trace for each
candidate. The original geometry thresholds were unchanged.

## Reproduction

Use the input hashes in the JSON and the commands in [the previous report](REVIEW_DEC06_FOLLOWUP.md).
Set `TRELLIS_MESHOPT_LIB` to a missing library in a fresh process for the CuMesh fallback.
For the 200,000-face fixtures use [the first report](REVIEW_DEC06.md). For the direct
decode omit the mesh argument, use the same PNG and set the pipeline to 512, projection
to 1, texture size to 1024 and target to 200000. Run the new native test with
`python tests/remesh/collapse_gpu.py` after sourcing env.sh. Windows, ROCm, one-sided
exports and 1024 geometry were outside this run.
