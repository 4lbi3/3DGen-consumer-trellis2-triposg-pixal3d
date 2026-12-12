# Second December 6 review, checked on December 12, 2026

The report compared `12ea520` with `577fb7c`. These checks start at `83dd688` and cover the
follow-up fixes. [Measurements and hashes](review-dec06-followup.json) include the failed
comparisons. All commands ran on Linux on Vast. The CPU runs used PyTorch 2.6.0+cpu.
The GPU was an RTX 3060 12 GB with PyTorch 2.6.0+cu124. No Windows, laptop or ROCm run.

## Regressions

* **A1** Startup and planning already checked the pinned 4,186-byte manifest without writing.
  An explicit repair could still unlink a shared blob or an external file. Repair now uses a
  separate download and atomically replaces just the damaged snapshot entry after validation.
  The HTTP fixture checks shared and external links. A separate process with UID 65534 opened
  History on a read-only cache and could not repair it. The damaged manifest survived.
* **A3** Conflicting CLI options and invalid references were already rejected. Verification
  now requires a budget and actual tiled execution for both decoders. Missing or duplicate-only
  traces fail even with identical output tensors. A 512 run at 500,000 voxels used eight tiles per
  decoder and matched whole-object decoding bit for bit.
* **A2** The GPU probe now recognizes each injected exception by identity, releases its reference
  outside the handler and runs a fresh control after each fault on the same engine. With a 5.5 GiB
  allocator cap, pipeline 512, four steps and reference seed 42, all five controls matched the
  reference GLB. The live allocation deltas while held, after release and after the control were
  zero bytes for load, sampling, shape decode, texture decode and export. The cap only limits the
  PyTorch allocator. The CPU loader test also checks eager loading after streaming and exceptions.
* **C1** A 64 x 64 striped photo projected onto a 32 x 32 atlas gave uniform gray at the center.
  Reading back the fixed GLB gives alternating 0 and 255 in the 4 x 8 window. The fixture fixes the
  camera and normal weighting. A simulated one-pixel flow reverses the stripes. Further checks cover
  the last column, a one-pixel occluder, the camera plane, nonfinite confidence and 478 outside
  landmarks yielding zero correspondences.
* **B3, B4** The portability and model availability fixtures already passed on CPU. NVIDIA builds
  now ignore HIP and ROCR masks. The tests simulate the builds and visibility.
* **B5** The converter now uses the runtime safetensors reader and stages the full conversion.
  The CLI rejected a final shard truncated by eight bytes before publishing the destination.
  An injected write failure on the last shard restored the previous destination byte for byte,
  including an unrelated file.
* **B6** A 2048 x 1200 image with one alpha-254 pixel retained its 1022 x 1022 crop without a
  remover call. Opaque 1 x 1 and 2 x 2 masks were refused. All 72 example cut-outs and their RGB
  versions matched upstream crops byte for byte with the same number of removal calls.
* **A4 and secondary cases** The normal tie at perpendicular incidence now chooses the positive
  dominant component. Degenerate CPU BVH triangles use their longest segment. Recursive UV splits
  enforce the face limit even for coincident centroids. Native texture provenance was fixed in
  `83dd688`. The current 512 normal and staged exports matched byte for byte. Selecting a different
  cut-out changed the sampler input and GLB without changing shape state. UV layouts can change
  relative to the old splitter.

## C2 geometry

The verifier already counted lost interior coverage and required projection traces. It now uses
the reference bounds for both meshes. The exact 72 to 68 face fixture lost 36 connected pixels.
T2 rejected it even though minimum IoU was 0.999502. The translated cube matched itself.

**The complex asset did not pass the before/after geometry criteria.** A second campaign compared
the visibility and projection functions from main with the updated functions on the same imported
198,891-face GLB, using the same exporter, two-sided remeshing, 512 resolution, 20,000 requested
faces and a 1024 texture. The comparison uses 26 views at 512 pixels. T2 includes both depth
increases and new background. The original thresholds remain in force.

| Simplifier | Projection | Min IoU | Largest T2 region | p99 distance in voxels | Failed criteria |
| --- | ---: | ---: | ---: | ---: | --- |
| CuMesh fallback | 1 | 0.981602 | 80 | 1.489 | T1, T2, T3 |
| meshoptimizer | 1 | 0.993334 | 161 | 1.330 | T1, T2, T3 |
| meshoptimizer | 0 | 0.997155 | 18 | 0.847 | T1, T2 |
| meshoptimizer, identical code control | 1 | 1 | 0 | 0 | none |

Projection at factor 1 ran on both sides. The number of faces outside the orientation and area
bounds fell from 232 to zero before simplification. The control reproduced the input, hidden mask
and GLB exactly. These results do not establish preservation of the final silhouette.

A separate diagnostic measures only pixels inside the input silhouette, excluding its one-pixel
rim, covered by the baseline but lost in the candidate. At factor 0 meshoptimizer lost no such
pixels. At factor 1 its largest new region had four pixels. Both exports at factor 1 had two
regions of at least nine lost pixels when each was compared to the source alone. The CuMesh
fallback at factor 1 introduced two new nine-pixel regions across the views. Counts are per view
and cannot identify the number of distinct physical holes. This diagnostic does not change T2.

A further run used the 19,806-face candidate output at factor 0 as the common low-poly input.
At factor 1 and the same 20,000-face budget, both meshoptimizer exports lost at most three connected
interior source pixels. The two exports still failed the direct T1, T2 and T3 comparison (minimum IoU
0.989519, largest T2 region 71 pixels, p99 distance 1.347 voxels). The T4 and projection bounds passed.
These measurements cover one object and its derivative. The new verifier exposes differences that
the synthetic checks alone cannot rule out.

Run the commands in [the first report](REVIEW_DEC06.md) with the following additional options.
Use the same input hashes to reproduce the measurements. The imported GLB came from the previous
512 run at `83dd688`. Rebuilding it with the new UV splitter can change the input hash.

```bash
run_capped 5.5 tests/memory/oom_recovery_gpu.py "$IMAGE" runs/recovery-all --pipeline 512 --steps 4
python tests/stages/native_equivalence.py "$IMAGE" runs/native --pipeline 512 --check-override
python tests/remesh/hidden_faces_compare.py --out runs/low \
  --before-postprocess "$BEFORE_POST" --postprocess "$AFTER_POST" \
  --before-remeshing "$BEFORE_REMESH" --remeshing "$AFTER_REMESH" \
  --project 1 --resolution 512 --faces 20000 --texture-size 1024 --mesh "$SOURCE" "$IMAGE"
python tests/remesh/source_coverage.py "$SOURCE" "$BEFORE_GLB" "$AFTER_GLB"
```
