"""Before/after of a fix to the hidden-face removal or the guarded projection on real images. GPU.

Usage: source env.sh && python tests/remesh/hidden_faces_compare.py --out DIR --postprocess FILE [--remeshing FILE]
           [--pipeline 512|1024] [--faces 500000] [--texture-size 2048] [--project 1.0] IMAGE...
       ... --mesh MESH [--mesh MESH ...] [--resolution 512] [--faces 200000] IMAGE...   (one mesh per image)
For each decoded mesh, export twice (alternating order). The installed exporter calls the before and after
versions of _hidden_faces and, with --project > 0, _guarded_projection. Supply --before-postprocess and
--before-remeshing to use a known baseline instead of the installed functions. With projection enabled,
use different projection sources or run --control for identical functions on both sides. Function hashes
are printed at startup. Both runs have the same instrumentation, without occupancy-grid reductions.

Compare 26 common orthographic views at 512 px, centered and scaled once by the reference bounding box.
Both masks empty means IoU 1. Count new background inside the reference (except its one-pixel rim) and
depth increases over two voxels where both surfaces are visible. Sample both directions for distances.
The reverse distance includes intentionally removed hidden surfaces and is diagnostic.
Thresholds (fixed before the run; "voxel" = 1/512 of the unit box):
  T1 silhouette IoU >= 0.999 in every view
  T2 see-through pixels <= 0.1% of the silhouette in every view, and no see-through cluster of 9 or more connected
     pixels in any view (a new opening visible from outside)
  T3 distance after -> before: p99 <= 1 voxel
  T4 export time: after <= before + max(5%, 2 s); allocated peak: after <= before + 64 MiB
Only --control requires byte-identical GLBs, visibility inputs and masks. Asset comparisons report GLB
hashes for diagnosis. Writes DIR/results.json and exits nonzero on any failed or incomplete case.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shims"))

VOXEL = 1 / 512
IOU_MIN, SEE_THROUGH_MAX, P99_MAX = 0.999, 0.001, 1 * VOXEL
TIME_SLACK, TIME_SLACK_S, PEAK_SLACK = 0.05, 2.0, 64 << 20
VIEWS_RES = 512
STATE = {"mode": None, "rec": None}


def sync():
    torch.cuda.synchronize()


def md5(*tensors):
    h = hashlib.md5()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_hooks(a):
    import inspect
    import o_voxel.postprocess as installed
    import cumesh.remeshing as installed_remesh

    def digest(fn):
        return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()

    # Load a separate module so a deferred pass calls its own implementation,
    # even when the instrumented installed exporter is the baseline.
    baseline = load_module("post_before", a.before_postprocess or installed.__file__)
    candidate = load_module("post_after", a.postprocess)
    posts = {"before": baseline, "after": candidate}
    visibility = {key: mod._hidden_faces for key, mod in posts.items()}
    sources = {}
    for key, mod in posts.items():
        sources[key] = {"hidden_sha256": digest(visibility[key]),
                        "mark_sha256": digest(mod._mark_large_faces) if hasattr(mod, "_mark_large_faces") else None}

    def hidden(vertices, faces, orig_vertices, orig_faces, grid=512, **k):
        rec = STATE["rec"]
        rec["visibility_input_md5"] = md5(vertices, faces, orig_vertices, orig_faces)
        tri = orig_vertices[orig_faces.long()]
        longest = torch.stack([(tri[:, i] - tri[:, (i + 1) % 3]).norm(dim=1) for i in range(3)], 1).amax(1) * grid
        rec["source_faces"] = int(orig_faces.shape[0])
        rec["source_faces_over_2_cells"] = int((longest > 2).sum())
        rec["source_longest_edge_cells"] = round(float(longest.max()), 2)
        del tri, longest
        sync()
        t = time.perf_counter()
        fn = visibility[STATE["mode"]]
        if "defer" in inspect.signature(fn).parameters:
            rec["deferred_visibility"] = True
        else:
            k.pop("defer", None)
        mask = fn(vertices, faces, orig_vertices, orig_faces, grid=grid, **k)
        if k.get("defer") is not None:
            finish, = k["defer"]

            def measured(v, f):
                rec["final_input_md5"] = md5(v, f)
                sync()
                start = time.perf_counter()
                final = finish(v, f)
                sync()
                rec["final_hidden_seconds"] = round(time.perf_counter() - start, 3)
                rec["final_faces_tested"] = len(f)
                rec["final_hidden"] = int(final.sum())
                rec["final_mask_md5"] = md5(final)
                return final

            k["defer"][:] = [measured]
        sync()
        rec["hidden_seconds"] = round(time.perf_counter() - t, 3)
        rec["faces_tested"] = int(faces.shape[0])
        rec["hidden"] = int(mask.sum())
        rec["mask"] = mask.cpu()
        return mask

    if a.project > 0:
        old = load_module("cumesh.before", a.before_remeshing) if a.before_remeshing else installed_remesh
        new = load_module("cumesh.after", a.remeshing) if a.remeshing else installed_remesh
        projections = {"before": old._guarded_projection, "after": new._guarded_projection}
        for key, fn in projections.items():
            sources[key]["projection_sha256"] = digest(fn)

        def projection(v, f, target, factor, **k):
            gp = projections[STATE["mode"]]
            # Older projection sources have no optional collapse-cost output.
            if "collapse_plan" not in inspect.signature(gp).parameters:
                k.pop("collapse_plan", None)
            sync()
            t = time.perf_counter()
            nv, stats = gp(v, f, target, factor, **k)
            sync()
            elapsed = time.perf_counter() - t
            fl = f.long()
            def normal(x):
                return torch.linalg.cross(x[fl[:, 1]] - x[fl[:, 0]], x[fl[:, 2]] - x[fl[:, 0]], dim=-1)
            n0, n1 = normal(v), normal(nv)
            a0 = n0.norm(dim=1)
            out = (~torch.isfinite(n1).all(1) |
                   ((a0 > 0) & (((n0 * n1).sum(1) <= 0) | (n1.norm(dim=1) < 0.1 * a0))))
            STATE["rec"]["projection"] = {**stats, "factor": float(factor), "seconds": round(elapsed, 3),
                                          "faces_out_of_bounds": int(out.sum()), "faces": int(fl.shape[0])}
            return nv, stats

    print(json.dumps({"sources": sources}), flush=True)
    if a.control and sources["before"] != sources["after"]:
        raise ValueError("--control requires the same functions on both sides")
    if not a.control:
        if sources["before"] == sources["after"]:
            raise ValueError("identical sources: provide an independent baseline or use --control")
        if a.project > 0 and sources["before"]["projection_sha256"] == sources["after"]["projection_sha256"]:
            raise ValueError("identical projections: supply distinct --before-remeshing and --remeshing sources")
    installed._hidden_faces = hidden
    if a.project > 0:
        installed_remesh._guarded_projection = projection
    return sources


def mesh_to_cpu(mesh):
    saved = copy.copy(mesh)
    for k, v in vars(mesh).items():
        if torch.is_tensor(v):
            setattr(saved, k, v.detach().cpu().clone())
    return saved


def mesh_to_gpu(saved):
    mesh = copy.copy(saved)
    for k, v in vars(saved).items():
        if torch.is_tensor(v):
            setattr(mesh, k, v.cuda())
    return mesh


# --------------------------------------------------------------------------------------------- metrics

def load_glb(path):
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def boundary_edges(v, f):
    _, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    w = inv.reshape(-1)[f]
    w = w[(w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 0] != w[:, 2])]
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum())


def directions():
    return [np.array(d, float) / np.linalg.norm(d) for d in
            [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]]


def render(ctx, v, f, d):
    """Orthographic mask and depth (distance along the view direction, nearer = smaller) looking along -d."""
    import nvdiffrast.torch as dr
    z = torch.tensor(d, dtype=torch.float32, device=v.device)
    helper = torch.tensor([0.0, 0.0, 1.0] if abs(d[1]) > 0.9 else [0.0, 1.0, 0.0], device=v.device)
    x = torch.nn.functional.normalize(torch.linalg.cross(helper, z, dim=0), dim=0)
    y = torch.linalg.cross(z, x, dim=0)
    depth = -(v @ z)
    clip = torch.cat([v @ torch.stack([x, y], 1) / 0.9, (depth / 2)[:, None], torch.ones_like(v[:, :1])], 1)
    rast, _ = dr.rasterize(ctx, clip[None].contiguous(), f, resolution=[VIEWS_RES, VIEWS_RES])
    mask = rast[0, ..., 3] > 0
    return mask, rast[0, ..., 2] * 2


def view_metrics(mb, db, ma, da):
    """Treat matching empty views as equal. Ignore one contour pixel for coverage loss only."""
    from scipy import ndimage
    union = np.count_nonzero(mb | ma)
    iou = np.count_nonzero(mb & ma) / union if union else 1.0
    lost = ndimage.binary_erosion(mb, structure=np.ones((3, 3))) & ~ma
    through = lost | (mb & ma & (da > db + 2 * VOXEL))
    labels, _ = ndimage.label(through, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    return (iou, through.sum() / max(mb.sum(), 1), int((sizes >= 9).sum()),
            int(lost.sum()), int(sizes.max(initial=0)))


def distances(v, f, reference, faces):
    import igl
    rng = np.random.default_rng(0)
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.isfinite(area.sum()) or area.sum() <= 0:
        raise ValueError("mesh has no finite surface area")
    fid = rng.choice(len(f), size=200_000, p=area / area.sum())
    s, r = np.sqrt(rng.random(len(fid))), rng.random(len(fid))
    pts = (tri[fid] * np.stack([1 - s, s * (1 - r), s * r], 1)[:, :, None]).sum(1)
    tree = igl.AABB()
    reference, faces = np.ascontiguousarray(reference), np.ascontiguousarray(faces)
    tree.init(reference, faces)
    sq, _, _ = tree.squared_distance(reference, faces, np.ascontiguousarray(pts))
    dist = np.sqrt(sq) / VOXEL
    return float(np.percentile(dist, 99)), float(dist.max())


def compare_glbs(before, after, device="cuda"):
    import nvdiffrast.torch as dr
    vb, fb = load_glb(before)
    va, fa = load_glb(after)
    # Anchor both the view and voxel scale to the reference. Candidate outliers cannot shrink a hole.
    lo, hi = vb.min(0), vb.max(0)
    extent = float(np.max(hi - lo))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("invalid common bounding box")
    center = (hi + lo) / 2
    vb, va = (vb - center) / extent, (va - center) / extent
    ctx = dr.RasterizeCudaContext()

    def tensors(v, f):
        return torch.tensor(v, dtype=torch.float32, device=device), torch.tensor(f, dtype=torch.int32, device=device)

    tb, ta = tensors(vb, fb), tensors(va, fa)
    rows = []
    for d in directions():
        b, a = render(ctx, *tb, d), render(ctx, *ta, d)
        rows.append(view_metrics(*(t.cpu().numpy() for t in (*b, *a))))
    ious, see, clusters, lost, largest = zip(*rows)
    p99, maximum = distances(va, fa, vb, fb)
    reverse_p99, reverse_max = distances(vb, fb, va, fa)
    return {"faces_before": len(fb), "faces_after": len(fa), "common_extent": extent,
            "boundary_edges_before": boundary_edges(vb, fb), "boundary_edges_after": boundary_edges(va, fa),
            "iou_min": float(min(ious)), "see_through_max": float(max(see)),
            "see_through_clusters_max": max(clusters), "interior_lost_max": max(lost),
            "largest_opening_pixels": max(largest), "dist_p99_voxels": p99, "dist_max_voxels": maximum,
            "before_to_after_p99_voxels": reverse_p99, "before_to_after_max_voxels": reverse_max}


def geometry_checks(m):
    return {"T1_iou": m["iou_min"] >= IOU_MIN, "T2_see_through": m["see_through_max"] <= SEE_THROUGH_MAX,
            "T2_no_new_openings": m["see_through_clusters_max"] == 0,
            "T3_dist_p99": m["dist_p99_voxels"] * VOXEL <= P99_MAX}


def verdict(case, control):
    b, f = case["runs"]["before"], case["runs"]["after"]
    checks = geometry_checks(case["metrics"])
    checks.update(visibility_ran=all(r.get("faces_tested", 0) > 0 for r in (b, f)),
                  T4_time=f["export_seconds"] <= b["export_seconds"] + max(TIME_SLACK * b["export_seconds"],
                                                                           TIME_SLACK_S),
                  T4_peak=(f["peak_allocated_mib"] - b["peak_allocated_mib"]) * 2**20 <= PEAK_SLACK)
    if any(r.get("deferred_visibility") for r in (b, f)):
        checks["final_visibility_ran"] = all(not r.get("deferred_visibility") or
                                              (r.get("final_faces_tested", 0) > 0 and
                                               bool(r.get("final_input_md5")) and bool(r.get("final_mask_md5")))
                                              for r in (b, f))
    if case["remesh_project"] > 0:
        checks["projection_ran"] = all(r.get("projection", {}).get("factor") == case["remesh_project"]
                                       and r["projection"]["faces"] > 0 for r in (b, f))
        checks["projection_in_bounds"] = checks["projection_ran"] and f["projection"]["faces_out_of_bounds"] == 0
    if control:
        checks["identical_inputs"] = b.get("visibility_input_md5") == f.get("visibility_input_md5")
        checks["identical_masks"] = case.get("newly_hidden") == case.get("no_longer_hidden") == 0
        checks["identical_glb"] = case["glb_equal"]
        if "final_input_md5" in b or "final_input_md5" in f:
            checks["identical_final_inputs"] = b.get("final_input_md5") == f.get("final_input_md5")
            checks["identical_final_masks"] = b.get("final_mask_md5") == f.get("final_mask_md5")
    return checks


# --------------------------------------------------------------------------------------------- run

def mesh_params(a):
    from stages.registry import TextureParams
    return TextureParams(seed=42, texture_size=a.texture_size, faces=a.faces,
                         extra={"resolution": a.resolution, "remesh": True, "remesh_project": a.project})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--postprocess", required=True)
    ap.add_argument("--remeshing")
    ap.add_argument("--before-postprocess")
    ap.add_argument("--before-remeshing")
    ap.add_argument("--control", action="store_true", help="repeat identical code and require identical GLBs")
    ap.add_argument("--pipeline", default="512")
    ap.add_argument("--faces", type=int, default=500_000)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--project", type=float, default=0.0, help="remesh_project (> 0 exercises the guarded projection)")
    ap.add_argument("--mesh", action="append", default=[], help="texture this mesh (one per image) instead of generating")
    ap.add_argument("--resolution", type=int, default=1024, help="with --mesh: the texturer's latent resolution")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import engine as engine_module
    if not 0 <= a.project <= 1:
        ap.error("--project must be in [0, 1]")
    sources = install_hooks(a)
    (out / "sources.json").write_text(json.dumps(sources, indent=2))
    if a.mesh:
        if len(a.mesh) != len(a.images):
            sys.exit("--mesh: one mesh per image")
        from PIL import Image
        from stages.artifacts import Job
        from stages.registry import REGISTRY, Runtime, discover
        reg, runtime = discover(REGISTRY), Runtime()
        export = engine_module.Engine.export_glb      # the texturer's engine: patched on the class
    else:
        engine = engine_module.Engine(pipelines=[a.pipeline], stream=True, profile="low-vram", rembg="birefnet",
                                      rembg_dtype="fp16", chunk_norm=True, session=out / "session")
        export = engine.export_glb
    results = []
    for index, image in enumerate(a.images):
        name = f"mesh{a.resolution}_{Path(a.mesh[index]).stem}" if a.mesh else f"{a.pipeline}_{Path(image).stem}"
        case = {"case": name, "image": Path(image).name, "pipeline": "mesh" if a.mesh else a.pipeline, "faces": a.faces,
                "texture_size": a.texture_size, "remesh_project": a.project, "runs": {}, "sources": sources, "control": a.control}
        order = ("before", "after") if index % 2 == 0 else ("after", "before")

        def twice(*args, **kw):
            self_args, (hold, output) = args[:-2], args[-2:]
            if kw.get("remesh_project", 0.0) != a.project:
                raise RuntimeError("export did not receive the requested projection")
            saved = mesh_to_cpu(hold.pop())
            torch.cuda.empty_cache()
            used = None
            for mode in order:
                STATE["mode"], STATE["rec"] = mode, {}
                sync()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                used = export(*self_args, [mesh_to_gpu(saved)], out / f"{name}_{mode}.glb", **kw)
                sync()
                rec = STATE["rec"]
                rec["export_seconds"] = time.perf_counter() - t
                rec["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                case["runs"][mode] = rec
                torch.cuda.empty_cache()
            shutil.copy(out / f"{name}_after.glb", output)
            return used

        try:
            if a.mesh:
                engine_module.Engine.export_glb = twice
                job = Job.create(out / "jobs", Image.open(image), reg, runtime, name=name)
                bg = job.run_background(reg.default("background").key)
                shape = job.add_mesh(a.mesh[index])
                folder = job.run_texture("trellis2_mesh", mesh_params(a), shape=shape, background=bg)
                case["stages"] = json.loads((folder / "meta.json").read_text())["stages"]
            else:
                engine.export_glb = twice
                report = engine.generate(image, out / f"{name}_engine.glb", pipeline=a.pipeline, seed=42, steps=12,
                                texture_size=a.texture_size, decimation=a.faces, remove_hidden=True,
                                remesh_project=a.project)
                case["stages"] = report["stages"]
                # Timer.phase resets peak counters at remesh entry. Include that phase in each export peak.
                phases = [row for row in report["phases"] if row["phase"] == "remesh"]
                for mode, phase in zip(order, phases, strict=True):
                    rec = case["runs"][mode]
                    rec["remesh"] = phase
                    rec["peak_allocated_mib"] = max(rec["peak_allocated_mib"], phase["peak_alloc_gib"] * 1024)
        except Exception as e:
            for rec in case["runs"].values():
                rec.pop("mask", None)
            case["error"] = repr(e)
            results.append(case)
            print(f"{name}: ERROR {e!r}", flush=True)
            continue
        b, f = case["runs"]["before"], case["runs"]["after"]
        mb, mf = b.pop("mask", None), f.pop("mask", None)
        if mb is not None and mf is not None and b["visibility_input_md5"] == f["visibility_input_md5"]:
            case["newly_hidden"] = int((mf & ~mb).sum())
            case["no_longer_hidden"] = int((mb & ~mf).sum())
        hashes = {mode: hashlib.sha256((out / f"{name}_{mode}.glb").read_bytes()).hexdigest() for mode in order}
        case["glb_sha256"] = hashes
        case["glb_equal"] = hashes["before"] == hashes["after"]
        case["metrics"] = compare_glbs(out / f"{name}_before.glb", out / f"{name}_after.glb")
        checks = verdict(case, a.control)
        case["checks"] = checks
        case["pass"] = all(checks.values())
        results.append(case)
        (out / "results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(case), flush=True)
    ok = all(c.get("pass") for c in results)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
