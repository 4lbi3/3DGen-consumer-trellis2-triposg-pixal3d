"""Run the patched CuMesh CPU functions directly without importing its GPU extensions."""
import ast
import math
import importlib.util
import runpy
from pathlib import Path
from typing import List

import torch

ROOT = Path(__file__).resolve().parents[2]
src = Path(importlib.util.find_spec("cumesh").submodule_search_locations[0])
fn = next(f for f in ast.parse((src / "cumesh.py").read_text()).body if getattr(f, "name", "") == "_split_faces")
exec(compile(ast.Module(body=[fn], type_ignores=[]), "cumesh.py", "exec"))
for vertices in (torch.zeros(99, 3), torch.rand(99, 3, generator=torch.Generator().manual_seed(7))):
    faces = torch.arange(99).reshape(-1, 3)
    parts = _split_faces(vertices, faces, 4)
    print("UV sizes", [len(p) for p in parts])
    assert max(map(len, parts)) <= 4
    combined = torch.cat(parts)
    assert torch.equal(combined[combined[:, 0].argsort()], faces)

for path in (src / "bvh.py", ROOT / "shims" / "permissive_bvh.py"):
    cls = runpy.run_path(str(path))["IglBVH"]
    for end in (0., 0.5, 1.):
        v = torch.tensor([[0., 0., 0.], [1., 0., 0.], [end, 0., 0.]])
        f = torch.tensor([[0, 1, 2]] * 9)
        points = torch.tensor([[0.25, 0.2, 0.], [0.8, 0.1, 0.]])
        d, face, w = cls(v, f).unsigned_distance(points, True)
        reconstructed = (v[f[face]] * w[..., None]).sum(1)
        assert torch.allclose(reconstructed[:, 0], points[:, 0]), reconstructed
        assert torch.allclose(d, points[:, 1]) and torch.allclose(w.sum(1), torch.ones(2))
    print("PASS degenerate", path.name)
