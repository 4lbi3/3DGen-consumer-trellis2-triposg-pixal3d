"""Check surface transport through native CuMesh and meshoptimizer. Run after setup on a GPU."""
import torch
import trimesh

import cumesh
import meshopt_simplify


def main():
    source = trimesh.creation.icosphere(subdivisions=4)
    v = torch.tensor(source.vertices, dtype=torch.float32, device="cuda")
    f = torch.tensor(source.faces, dtype=torch.int32, device="cuda")
    shift = v.new_tensor([0.03, -0.02, 0.01])
    mesh = cumesh.CuMesh()
    mesh.init(v, f)
    for invalid in (v[:-1], v.cpu(), v.double(), v[:, :2], v.T.contiguous().T):
        try:
            mesh.cu_mesh.simplify_step(0.01, 0.001, 1e-8, False, invalid)
        except RuntimeError as exc:
            assert "payload" in str(exc)
        else:
            raise AssertionError("invalid payload accepted")
    mesh.simplify(1000)
    x, y = mesh.read()
    assert len(y) <= 1000
    payload = v + shift
    mesh = cumesh.CuMesh()
    mesh.init(v, f)
    mesh.simplify(1000, payload=payload)
    a, b = mesh.read()
    assert torch.equal(a, x) and torch.equal(b, y)
    assert torch.allclose(payload[:len(x)], x + shift, atol=2e-7, rtol=0)
    print("PASS CuMesh topology and carried coordinates", len(x), len(y))

    # Duplicated positions exercise welding as well as vertex fetch remapping.
    v = v[f.long()].reshape(-1, 3)
    f = torch.arange(len(v), dtype=torch.int32, device=v.device).reshape(-1, 3)
    x, y = meshopt_simplify.simplify(v, f, 1000)
    a, b = meshopt_simplify.simplify(v, f, 1000, payload=v + shift)
    assert torch.equal(b, y) and torch.equal(a, x + shift)
    print("PASS meshoptimizer topology and carried coordinates", len(x), len(y))


if __name__ == "__main__":
    main()
