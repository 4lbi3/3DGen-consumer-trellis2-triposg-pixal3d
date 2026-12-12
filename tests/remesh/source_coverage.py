"""Diagnose a failed before/after comparison against the same source GLB. Does not override the verdict.

python tests/remesh/source_coverage.py SOURCE.glb BEFORE.glb AFTER.glb [--device cpu]

A depth change can flag an opening even with an intact silhouette. Here count only interior source pixels
that became background and record how many of those were still covered by the baseline export.
"""
import argparse
import json

import numpy as np
from scipy import ndimage
import torch

from hidden_faces_compare import directions, load_glb, render


def coverage(source, before, after, device="cuda"):
    import nvdiffrast.torch as dr
    meshes = [load_glb(path) for path in (source, before, after)]
    v = meshes[0][0]
    lo, hi = v.min(0), v.max(0)
    scale = float((hi - lo).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid source extent")
    inputs = [(torch.tensor((v - (lo + hi) / 2) / scale, dtype=torch.float32, device=device),
               torch.tensor(f, dtype=torch.int32, device=device)) for v, f in meshes]
    ctx = dr.RasterizeCudaContext()
    rows = {key: [] for key in ("before", "after", "new_in_after")}
    window = np.ones((3, 3), bool)
    for d in directions():
        src, a, b = [render(ctx, *vf, d)[0].cpu().numpy() for vf in inputs]
        inside = ndimage.binary_erosion(src, structure=window)
        for group, lost in zip(rows.values(), (inside & ~a, inside & ~b, inside & a & ~b)):
            labels, _ = ndimage.label(lost, structure=window)
            sizes = np.bincount(labels.ravel())[1:]
            group.append((int(lost.sum()), int(sizes.max(initial=0)), int((sizes >= 9).sum())))
    return {key: dict(lost_total=sum(lost), lost_max=max(lost), largest_lost_region=max(regions),
                      clusters_9plus=sum(clusters))
            for key, group in rows.items() for lost, regions, clusters in [zip(*group)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "before", "after"):
        parser.add_argument(name)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    print(json.dumps(coverage(args.source, args.before, args.after, args.device), indent=2))
