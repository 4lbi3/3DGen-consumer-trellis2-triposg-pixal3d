"""Smaller TripoSG weight set for laptops: fp16 copies of the three networks our loader uses, without the VAE encoder.

Usage: python make_laptop_weights.py SRC_DIR DST_DIR [--verify]
SRC_DIR: the snapshot of VAST-AI/TripoSG (fp32, 7.5 GB). DST_DIR gets (about 3.9 GB):
  model_index.json, README.md (model card, MIT), feature_extractor_dinov2/preprocessor_config.json,
  image_encoder_dinov2/{config.json, model.safetensors fp16}, transformer/{config.json, diffusion_pytorch_model.safetensors fp16},
  vae/{config.json, diffusion_pytorch_model.safetensors fp16, post_quant.* and decoder.* only}.
Not copied: scheduler/ (our sampler hard-codes the schedule), .gitattributes, the VAE encoder and quant layers.
The pipeline casts every weight to fp16 when it loads, so results are identical (--verify checks it tensor by tensor).
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from stages.triposg.pipeline import read_safetensors

FILES = {"image_encoder_dinov2/model.safetensors": lambda k: True,
         "transformer/diffusion_pytorch_model.safetensors": lambda k: True,
         "vae/diffusion_pytorch_model.safetensors": lambda k: k.startswith(("post_quant.", "decoder."))}
SMALL = ("model_index.json", "README.md", "feature_extractor_dinov2/preprocessor_config.json",
         "image_encoder_dinov2/config.json", "transformer/config.json", "vae/config.json")


def convert(src, dst, verify):
    if src.resolve() == dst.resolve():
        raise ValueError("Choose a destination different from the source snapshot")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "converted"
        for rel in SMALL:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, stage / rel)
        for rel, keep in FILES.items():
            weights = read_safetensors(src / rel, "cpu", torch.float16, keep)
            if not weights:
                raise ValueError(f"{rel}: no usable tensors")
            save_file(weights, str(stage / rel), metadata={"format": "pt", "source": "VAST-AI/TripoSG@2c1c516d, cast to fp16"})
            if verify:
                saved = load_file(str(stage / rel))
                if saved.keys() != weights.keys() or any(saved[k].dtype != torch.float16 or
                                                        not torch.equal(t, saved[k]) for k, t in weights.items()):
                    raise ValueError(f"{rel}: fp16 verification failed")
                del saved
            print(rel, len(weights), "tensors", round((stage / rel).stat().st_size / 2**30, 2), "GiB", flush=True)
            del weights
        if not dst.exists():
            stage.rename(dst)
        else:
            for rel in (*SMALL, *FILES):
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / rel, dst / rel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    convert(args.src, args.dst, args.verify)
