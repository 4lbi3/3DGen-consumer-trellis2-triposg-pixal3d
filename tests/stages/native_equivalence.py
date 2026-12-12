"""The staged TRELLIS.2 path (background -> shape -> native texture) must give the normal mode's GLB, byte for byte.

Usage: python tests/stages/native_equivalence.py IMAGE OUT_DIR [--pipeline 512] [--seed 42] [--faces 200000]
           [--texture-size 1024] [--check-override]
Runs engine.generate (the normal mode) and the three stages in one process with one engine, compares the GLBs
(SHA-256) and the processed image, and prints PASS or FAIL.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_override(job, pipe, shape, params, staged):
    """Compare the real sampler input with a separate encoding of a distinct synthetic cut-out."""
    from unittest.mock import patch
    import torch
    from PIL import Image
    from stages.artifacts import read_meta

    before = sha(shape / "state.pt")
    fixture = Image.new("RGBA", (256, 256))
    fixture.paste((0, 0, 255, 255), (48, 32, 208, 224))
    bg = job.run_background("birefnet", image=fixture)
    size = 512 if job.state(shape)["pipeline"] == "512" else 1024
    with torch.no_grad():
        expected = pipe.get_cond([pipe.preprocess_image(job.rgba(bg))], size)["cond"].cpu()
    sampled = []
    sample = pipe.sample_tex_slat

    def observe(cond, *args, **kwargs):
        sampled.append(cond["cond"].cpu())
        return sample(cond, *args, **kwargs)

    with patch.object(pipe, "sample_tex_slat", observe):
        changed = job.run_texture("trellis2", params, shape=shape, background=bg)
    return {"matches_new_cutout": len(sampled) == 1 and torch.equal(sampled[0], expected),
            "different_from_original": not torch.equal(expected, job.state(shape)["tex_cond"]),
            "metadata_matches": job.root / read_meta(changed)["background"] == bg,
            "state_unchanged": before == sha(shape / "state.pt"),
            "glb_changed": sha(changed / "model.glb") != sha(staged)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--pipeline", default="512", choices=["512", "1024", "1024_cascade"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--faces", type=int, default=200_000)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--check-override", action="store_true", help="also test switching the native texture cut-out")
    a = ap.parse_args()
    from PIL import Image
    from engine import Engine, crop_cutout
    from stages.artifacts import Job, read_meta
    from stages.registry import REGISTRY, Runtime, ShapeParams, TextureParams, discover
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = Engine(pipelines=[a.pipeline], verbose=False, session=out / "session")
    image = Image.open(a.image)
    normal = out / "normal.glb"
    rep = engine.generate(image, normal, pipeline=a.pipeline, seed=a.seed, texture_size=a.texture_size,
                          decimation=a.faces)
    runtime = Runtime()
    runtime.set_engine(engine)
    job = Job.create(out, image, discover(REGISTRY), runtime, name="staged")
    bg = job.run_background("birefnet")
    shape = job.run_shape(f"trellis2_{a.pipeline}", ShapeParams(seed=a.seed), background=bg)
    params = TextureParams(seed=a.seed, texture_size=a.texture_size, faces=a.faces)
    tex = job.run_texture("trellis2", params, shape=shape, background=bg)
    staged = tex / "model.glb"
    same_processed = crop_cutout(engine.pipe, Image.open(bg / "rgba.png")).tobytes() == \
        engine.pipe.preprocess_image(Image.open(a.image)).tobytes()
    result = {"pipeline": a.pipeline, "normal": sha(normal), "staged": sha(staged),
              "processed_image_identical": same_processed,
              "normal_device_peak_gib": max(r.get("device_peak_gib", 0) for r in rep["stages"]),
              "staged_device_peak_gib": max(read_meta(m).get("device_peak_gib", 0) for m in (bg, shape, tex))}
    result["pass"] = same_processed and result["normal"] == result["staged"]
    if a.check_override:
        result["override"] = check_override(job, engine.pipe, shape, params, staged)
        result["pass"] &= all(result["override"].values())
    (out / "equivalence.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print("PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
