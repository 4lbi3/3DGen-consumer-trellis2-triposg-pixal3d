# December 6 review regressions

## Follow-up to the second review

See [follow-up evidence](REVIEW_DEC06_FOLLOWUP.md) for the stricter checks, five recovery runs and
the additional comparison on a complex imported mesh. The original measurements below cover their
listed fixtures only.

## CPU checks

The [CPU workflow](../.github/workflows/review-cpu.yml) runs the three affected fixtures at
`12ea52001e44b858dfc7a0e1d72a665f19c34542` separately from the candidate. Only candidate failures
block the check. The original source is exported into its own directory. Each version uses its own
rasterizer shim and the same pinned upstream TRELLIS.2 Python loader. No weights or GPU are needed.

| Suite | Original, PyTorch 2.6.0 CPU | Updated, same build |
| --- | --- | --- |
| Portability | 3/5 | 5/5 |
| Texture dependencies | 1/5 | 5/5 |
| OOM recovery | failed creating a fake CUDA tensor | passed, including a second failure during cleanup |

The portability fixture declares CPU support only for its fake models. The Gradio harness simulates
a CUDA build with a visible device. Real production checks still reject inference on CPU-only builds.
The recovery suite constructs fake device tensors without a physical transfer. The History suite
calls the registered Gradio callbacks with instrumented models, including a simulated landmark dependency.
It checks both pixel colors and saved references after reopening and overriding a result.
The native cases in `tests/stages/job_check.py` run the real texturer adapters with instrumented
samplers for TRELLIS.2 512, 1024 cascade and Pixal3D. They check the original cut-out, a manual
replacement, a separate post input restored from History and a return to the original cut-out.
All three cases reproduced stale sampler inputs at `a6c8498`.

The repair suite uses sparse files, the real loader with simulated tensor reads and a local HTTP server.
It checks Background, Shape 512, an incomplete 1024, Shape 512 again and expansion after repair.
A weak set checks the one-engine budget. The inventory never attempts a repair. An explicit download
checks newly fetched weights by SHA-256. A size check alone cannot detect same-size corruption of
an already cached weight file.

## What counts as a pass

* `python tests/stages/native_equivalence.py IMAGE OUT_DIR --pipeline 512 --check-override`
  requires byte-identical normal and staged GLBs with the original cut-out. A second texture uses
  a synthetic blue cut-out. The sampler must receive the independently encoded replacement, the GLB
  must change, the recorded source must match and the saved shape state must remain byte-identical.
* `tests/tiling/decode_check.py --verify` requires a completed, identical comparison. Hold latents,
  weights, dtype, device, backend and initial state fixed. Each verified budget must have non-empty
  shape and texture tile traces. Fields, levels, tensor shapes, dtypes and
  bytes must agree. Save a reference in a separate invocation with `--save-ref`. Use `--no-off`
  without a reference only for measurement. Invalid references and conflicting options exit 2.
* `tests/remesh/hidden_faces_compare.py --control` repeats the same functions on the same decoded
  input and requires equal visibility inputs, masks and GLB bytes. In before/after asset tests,
  SHA-256 hashes diagnose changes. Geometry and export costs determine the verdict. The two
  projection sources must differ in a projection comparison. The script records their hashes and
  verifies that both hooks saw the requested factor and that the candidate stayed within bounds.
* T1 uses 26 common views at 512 pixels, scaled using the reference bounds, with minimum IoU 0.999. Matching empty views score 1.
  T2 counts depth increases above two voxels and lost reference coverage beyond a one-pixel rim.
  A fraction above 0.001 or an eight-connected cluster of at least nine pixels fails. T3 limits
  the 99th percentile from candidate to baseline to one voxel. The reverse measurement documents
  removed surfaces, including intentionally dropped inner faces. Each direction uses 200,000 samples.
  T4 allows the larger of 5% or two seconds of extra export time, and 64 MiB more peak allocated
  memory. The hooks use symmetric instrumentation. Detailed occupancy counts are outside this run.
* `tests/reproject/core_check.py` checks perspective and clipping against synthetic geometry,
  the Poisson blend against a dense solve, and landmark identities and refitting against known positions.
  The asset comparison makes no claim of byte equality for changed reprojection or remeshing algorithms.

## GPU run on December 12, 2026

One RTX 3060 12 GB on Linux, PyTorch 2.6.0+cu124, flash-attn 2.7.3, streamed weights, seed 42.
The GPU runs were serialized. Timings are single observations and include warm-up where applicable.
Input PNG SHA-256 `a494a5200875afca1ea5cbbba0414c2d211d66a61b41e324fbd32581fe739bf6`.
The [measurements](review-dec06.json) include per-stage timings and peaks. Allocator caps apply
to the PyTorch pool. Device usage also includes the CUDA context and external allocations.

The 12-step 512 reference took 110.2 s. After an injected texture OOM the activation was released
with the chained exception still held. Live allocations returned to 0.008 GiB and no streamed
tensors remained materialized. An immediate standalone Shape returned vertices and faces on
`cuda:0` in 0.87 s. The following complete job took 51.7 s and reproduced the reference GLB exactly.
The first shape decode included warm-up. The 12-step 1024 direct run took 241.3 s including load,
with a 5.5 GiB allocator cap, 500,000 requested faces and a 2048 texture. Its peak reserved memory
was 3.69 GiB during export.

With a 2.8 GiB allocator cap the four-step 512 run reserved 2.67 GiB during generation. The
reference took 29.4 s. After the same texture fault, standalone Shape returned on the GPU and
the next job took 28.0 s, with byte-identical output. The injected error exercised real GPU tensors.
Other inputs can have different memory requirements.

The independent 512 decoder check passed bit for bit with a budget of 500,000 voxels and eight
tiles per decoder. Both paths returned 2,592,314 faces and 1,271,746 texture voxels.

The GPU mesh comparison used the hidden-face and projection functions from the patches at
`577fb7c` (baseline) and `12ea520` (candidate), applied to the same pinned upstreams.
The rest of the exporter was held fixed. All three fixtures passed T1 through T4. Every minimum
IoU was 1, with no new openings and no out-of-bounds projected faces. Only the cylinder had
identical GLBs. These fixtures do not establish coverage for all assets or devices.

| External mesh | Baseline export (s) | Candidate export (s) | Peak allocated MiB, both | Candidate projected faces |
| --- | ---: | ---: | ---: | ---: |
| Cube translated by (10, 10, 10) | 8.74 | 8.52 | 2048.2 | 6,218,040 |
| Cylinder with narrow triangles | 10.09 | 10.50 | 2016.1 | 2,483,784 |
| Annulus with intentional opening | 11.41 | 11.67 | 2012.9 | 2,492,256 |

For a negative control the CPU comparator removed two central triangles from a plane with a small
offset cube. Minimum IoU was 0.999637, but the largest connected opening was 20 pixels, failing T2.
The maximum reverse distance was 3.90 voxels. All three self-comparisons passed.

### Repeating the checks

Set `IMAGE` to the input PNG. Set `BASE` to a separate directory with TRELLIS.2 and CuMesh patched
at the baseline. Use the same pinned commits as in setup. The current checkout provides the candidate.

```bash
source env.sh
python tests/memory/oom_recovery_gpu.py "$IMAGE" runs/recovery --pipeline 512 --faults texture
python tests/tiling/dump_latents.py "$IMAGE" runs/latents.pt --pipeline 512
python tests/tiling/decode_check.py runs/latents.pt --verify --budgets 5e5 --json runs/decoder.json
python tests/remesh/compare_check.py --fixtures runs/fixtures
python tests/remesh/hidden_faces_compare.py --out runs/mesh \
  --before-postprocess "$BASE/TRELLIS.2/o-voxel/o_voxel/postprocess.py" \
  --postprocess third_party/TRELLIS.2/o-voxel/o_voxel/postprocess.py \
  --before-remeshing "$BASE/CuMesh/cumesh/remeshing.py" --remeshing third_party/CuMesh/cumesh/remeshing.py \
  --project 1 --resolution 512 --faces 200000 --texture-size 1024 \
  --mesh runs/fixtures/translated.glb --mesh runs/fixtures/thin.glb --mesh runs/fixtures/ring.glb \
  "$IMAGE" "$IMAGE" "$IMAGE"
```

To reproduce the two capped runs, set the PyTorch fraction in the same process before invoking
the command. This limits allocator memory on the 12 GB card and does not simulate all properties
of a smaller GPU.

```bash
run_capped() {
    python - "$@" <<'PYTHON'
import runpy, sys, torch
cap = float(sys.argv[1])
total = torch.cuda.get_device_properties(0).total_memory / 2**30
torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
PYTHON
}

run_capped 5.5 generate.py "$IMAGE" runs/near.glb --pipeline 1024 --steps 12 \
  --texture-size 2048 --decimation 500000 --report runs/near.json
run_capped 2.8 tests/memory/oom_recovery_gpu.py "$IMAGE" runs/limited --pipeline 512 --faults texture --steps 4
```
