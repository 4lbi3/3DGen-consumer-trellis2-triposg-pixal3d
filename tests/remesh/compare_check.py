"""CPU regressions for hidden_faces_compare. Use --fixtures DIR to also write the GPU campaign meshes."""
import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

import hidden_faces_compare as compare


def plane(hole):
    axis = [-0.45, -0.009, 0.009, 0.45]
    vertices = [(x, y, z) for z in (-0.0002, 0.0002) for y in axis for x in axis]
    faces = []
    for i in range(3):
        for j in range(3):
            if hole and i == j == 1:
                continue
            k = 4 * i + j
            for tri in ((k, k + 1, k + 5), (k, k + 5, k + 4)):
                faces.extend([tri[::-1], tuple(q + 16 for q in tri)])
    rim = [0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4]
    for i, j in zip(rim, rim[1:] + rim[:1]):
        faces.extend([(i, j, j + 16), (i, j + 16, i + 16)])
    cube = trimesh.creation.box(extents=[0.045] * 3).apply_translation([0.48, 0.15, 0.26])
    return trimesh.util.concatenate([trimesh.Trimesh(vertices, faces, process=False), cube])


def fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box().apply_translation([10, 10, 10]).export(directory / "translated.glb")
    trimesh.creation.cylinder(radius=0.25, height=1.0, sections=128).export(directory / "thin.glb")
    trimesh.creation.annulus(r_min=0.20, r_max=0.45, height=0.18, sections=48).export(directory / "ring.glb")


def check(directory):
    fixtures(directory)
    translated = directory / "translated.glb"
    plane(False).export(directory / "full.glb")
    plane(True).export(directory / "hole.glb")
    full, hole = directory / "full.glb", directory / "hole.glb"
    for path in (translated, full, hole):
        m = compare.compare_glbs(path, path, device="cpu")
        assert all(compare.geometry_checks(m).values()), m
        assert m["iou_min"] == 1.0
        print("PASS identical", path.name)
    m = compare.compare_glbs(full, hole, device="cpu")
    print("opening", m)
    assert (m["faces_before"], m["faces_after"]) == (72, 68)
    assert (m["boundary_edges_before"], m["boundary_edges_after"]) == (0, 8)
    assert m["interior_lost_max"] >= 9 and not compare.geometry_checks(m)["T2_no_new_openings"]
    from source_coverage import coverage
    diagnostic = coverage(full, full, hole, device="cpu")
    assert diagnostic["before"]["lost_total"] == 0
    assert diagnostic["after"] == diagnostic["new_in_after"]
    assert diagnostic["after"]["largest_lost_region"] == 36
    assert m["before_to_after_max_voxels"] > 1 and m["dist_max_voxels"] < 1
    empty = np.zeros((16, 16), bool)
    z = np.zeros_like(empty, float)
    assert compare.view_metrics(empty, z, empty, z)[:3] == (1, 0, 0)
    mask = ~empty
    trimmed = mask.copy()
    trimmed[0] = False
    assert compare.view_metrics(mask, z, trimmed, z)[1] == 0
    assert compare.view_metrics(mask, z, empty, z)[0] == 0
    assert compare.view_metrics(mask, z, mask, z + 1)[2] == 1
    args = SimpleNamespace(resolution=512, texture_size=1024, faces=200000, project=1.0)
    assert compare.mesh_params(args).extra["remesh_project"] == 1.0
    run = dict(faces_tested=12, export_seconds=1, peak_allocated_mib=1, visibility_input_md5="same")
    case = dict(metrics=compare.compare_glbs(translated, translated, device="cpu"), remesh_project=1,
                runs={"before": dict(run), "after": dict(run)}, glb_equal=False, newly_hidden=0, no_longer_hidden=0)
    assert not compare.verdict(case, False)["projection_in_bounds"]
    for row in case["runs"].values():
        row["projection"] = dict(factor=1, faces=12, faces_out_of_bounds=0)
    assert all(compare.verdict(case, False).values())
    assert not compare.verdict(case, True)["identical_glb"]
    case["glb_equal"] = True
    assert all(compare.verdict(case, True).values())
    for row in case["runs"].values():
        row["deferred_visibility"] = True
    assert not compare.verdict(case, False)["final_visibility_ran"]
    for row in case["runs"].values():
        row.update(final_faces_tested=10, final_input_md5="input", final_mask_md5="mask")
    assert all(compare.verdict(case, True).values())
    case["runs"]["after"]["final_mask_md5"] = "different"
    assert not compare.verdict(case, True)["identical_final_masks"]
    case["runs"]["after"]["projection"]["faces_out_of_bounds"] = 1
    assert not compare.verdict(case, False)["projection_in_bounds"]
    print("PASS visibility, projection evidence and identical control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
    if args.fixtures:
        fixtures(args.fixtures)
