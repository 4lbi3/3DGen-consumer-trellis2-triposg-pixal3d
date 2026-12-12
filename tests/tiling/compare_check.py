"""CPU check of the comparator of tests/tiling/decode_check.py: no GPU, no weights, no Engine.

Usage: python tests/tiling/compare_check.py
Checks: an identical reference passes; each of these must fail: a missing field, a subdivision level removed (or two swapped), a different
shape, float32 -> float64, +0 -> -0, a flipped last byte, a non-contiguous copy that has the same values (passes: bytes are compared in
logical order); with no reference the verdict is "non confrontato", never identical; the CLI refuses an explicit --verify without a
reference before loading anything, while --no-off alone still validates as a measure-only run.
DECODE_CHECK=path points the check at another copy of decode_check.py (to see the old one fail).
"""
import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get("DECODE_CHECK") or ROOT / "tests/tiling/decode_check.py")
M = runpy.run_path(str(SCRIPT))
compare = M["compare"]


def make():
    f = torch.tensor([[0.5, 1.5, -2.0], [3.0, 0.0, 7.0]], dtype=torch.float32)
    i = torch.tensor([[0, 1, 2], [2, 3, 0]], dtype=torch.int32)
    return {"vertices": f.clone(), "faces": i.clone(), "tex_coords": i.clone(), "tex_feats": f.clone(),
            "subs": [f.clone(), f[:1].clone()], "subs_coords": [i.clone(), i[:1].clone()]}


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    return cond


ok = True
ref = make()
ok &= check(compare(ref, make()) == {}, "identical reference passes")

neg = {}
b = make(); del b["tex_feats"]; neg["missing field"] = b
b = make(); b["subs"] = b["subs"][:1]; b["subs_coords"] = b["subs_coords"][:1]; neg["level removed"] = b
b = make(); b["subs"] = b["subs"][::-1]; b["subs_coords"] = b["subs_coords"][::-1]; neg["levels swapped"] = b
b = make(); b["subs"] = b["subs"][:1]; neg["subs/coords length mismatch"] = b
b = make(); b["vertices"] = b["vertices"][:1]; neg["shape"] = b
b = make(); b["vertices"] = b["vertices"].double(); neg["float32 -> float64"] = b
b = make(); b["faces"] = b["faces"].to(torch.int64); neg["int32 -> int64"] = b
b = make(); b["vertices"][1, 1] = -0.0; neg["+0 -> -0"] = b
b = make(); b["subs"][1] = b["subs"][1].view(torch.int32).clone(); b["subs"][1][0, 2] ^= 1; b["subs"][1] = b["subs"][1].view(torch.float32); neg["last byte flipped in a level"] = b
b = make(); b["tex_feats"][0, 0] = float("nan"); neg["NaN"] = b
neg["no second output"] = None
for name, bad in neg.items():
    d = compare(ref, bad)
    ok &= check(bool(d), f"must fail: {name} -> {d}")
    ok &= check(bool(compare(bad, ref)) if bad is not None else True, f"must fail (swapped): {name}")

nc = make(); nc["tex_feats"] = torch.empty(3, 2).t(); nc["tex_feats"].copy_(ref["tex_feats"])
ok &= check(not nc["tex_feats"].is_contiguous() and compare(ref, nc) == {}, "non-contiguous with the same values passes")

if "judge" in M:
    j, s, args = M["judge"], M["summary"], M["check_args"]
    NC = M["NOT_COMPARED"]
    ok &= check(NC == "non confrontato", "label is 'non confrontato'")
    ok &= check(j(make(), None, None) == (NC, None), "no reference -> non confrontato (diffs None, not {})")
    ok &= check(j(make(), ref, None) == ("identical", {}), "whole-object reference, identical")
    ok &= check(j(neg["+0 -> -0"], ref, None)[0] == "differs", "whole-object reference, -0 differs")
    ok &= check(j(make(), None, ref)[0] == "identical" and j(neg["level removed"], None, ref)[0] == "differs", "--against reference")
    ok &= check(j(neg["shape"], ref, ref)[1].keys() >= {"vertices", "vertices (vs ref)"}, "both references report")
    ok &= check(s([]) == NC and s([NC]) == NC and s(["identical", NC]) == NC and s(["identical", "identical"]) == "identical"
                and s(["identical", "differs", NC]) == "differs", "summary: identical only if every run was compared")

    def ns(**kw):
        d = dict(latents="x", budgets="2e6", no_off=False, against=None, verify=False, save_ref=None)
        return argparse.Namespace(**{**d, **kw})
    ok &= check(not args(ns()) and not args(ns(no_off=True)) and not args(ns(no_off=True, verify=False)), "default and measure-only are valid")
    ok &= check(any("reference" in e for e in args(ns(no_off=True, verify=True))), "--verify --no-off without --against refused")
    ok &= check(not args(ns(no_off=True, verify=True, against=str(SCRIPT))), "--verify --no-off --against FILE valid")
    ok &= check(any("--against" in e for e in args(ns(against="/nonexistent/ref.pt"))), "--against missing file refused")
    ok &= check(any("--save-ref" in e for e in args(ns(no_off=True, save_ref="r.pt"))), "--save-ref with --no-off refused")
    ok &= check(any("budgets" in e for e in args(ns(verify=True, budgets=""))), "--verify with nothing to compare refused")

    r = subprocess.run([sys.executable, str(SCRIPT), "/nonexistent/lat.pt", "--no-off", "--verify"], capture_output=True, text=True)
    ok &= check(r.returncode == 2 and "--verify" in r.stderr and "Traceback" not in r.stderr, f"CLI exits 2 before loading anything: rc={r.returncode}")

    td = runpy.run_path(str(ROOT / "shims/tiled_decoder.py"))
    decoder = SimpleNamespace(blocks=[[0, 1], [0, 1], [0]])
    for start in ("1:99", "99:0", "-4:0", "1:-1", "2:up"):
        with patch.dict(os.environ, TRELLIS_DECODE_TILES="force", TRELLIS_DECODE_TILE_FROM=start):
            try:
                td["tile_start"](decoder)
                ok &= check(False, f"invalid tile start accepted: {start}")
            except ValueError:
                pass
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ref.pt"
        cmd = [sys.executable, str(SCRIPT), str(Path(tmp) / "missing.pt"), "--verify"]
        r = subprocess.run(cmd + ["--save-ref", str(path)], capture_output=True, text=True)
        ok &= check(r.returncode == 2 and "--save-ref" in r.stderr and not path.exists()
                    and "Traceback" not in r.stderr, "--verify --save-ref exits 2 without writing")
        torch.save(neg["shape"], path)
        out = Path(tmp) / "out.pt"
        r = subprocess.run(cmd + ["--against", str(path), "--save-ref", str(out), "--json", str(out.with_suffix(".json"))],
                           capture_output=True, text=True)
        ok &= check(r.returncode == 2 and "--save-ref" in r.stderr and not out.exists(), "save cannot mask comparison")
        for invalid in (None, neg["missing field"]):
            torch.save(invalid, path)
            r = subprocess.run(cmd + ["--no-off", "--against", str(path)], capture_output=True, text=True)
            ok &= check(r.returncode == 2 and "--against" in r.stderr and "Traceback" not in r.stderr,
                        "invalid serialized reference exits 2 before latents or engine load")

        # Run main with a stub decoder and real PyTorch serialization. A successful measure-only
        # run is legitimate, but the same verdict with --verify is always an error.
        def invoke(options, output, force_uncompared=False, decoders=("shape", "texture")):
            report = Path(tmp) / "report.json"
            lat = Path(tmp) / "lat.pt"
            torch.save({"pipeline": "512"}, lat)
            fake = SimpleNamespace(Engine=lambda **kw: SimpleNamespace(pipe=None), STATS=[], PROFILE_MARKS=[])
            mods = dict.fromkeys(("engine", "lean_decoder", "tiled_decoder"), fake)
            def decode(*args):
                fake.STATS.extend(dict(decoder=d, tiles=1, kept_last_level=8) for d in decoders)
                return output, {}
            overrides = {"run": decode}
            if force_uncompared:
                overrides["judge"] = lambda *args: (NC, None)
            argv = [str(SCRIPT), str(lat), "--no-off", "--budgets", "100", "--json", str(report), *options]
            with patch.dict(sys.modules, mods), patch.dict(M["main"].__globals__, overrides), \
                    patch.object(torch.cuda, "get_device_name", return_value="cpu"), patch.object(sys, "argv", argv), \
                    patch.dict(os.environ):
                try:
                    M["main"]()
                except SystemExit as exc:
                    return exc.code, json.loads(report.read_text())["verdict"]
                raise AssertionError("CLI skipped verdict")

        torch.save(ref, path)
        verify = ["--verify", "--against", str(path)]
        ok &= check(bool(args(ns(verify=True, budgets="", against=str(path)))), "whole-only is not a tiled verification")
        ok &= check(invoke([], make()) == (0, NC), "--no-off alone measures")
        ok &= check(invoke(verify, make()) == (0, "identical"), "verified identity exits 0")
        ok &= check(invoke(verify, neg["+0 -> -0"]) == (1, "differs"), "verified mismatch exits 1")
        for decoders in ((), ("shape",), ("texture",), ("shape", "shape")):
            ok &= check(invoke(verify, make(), decoders=decoders) == (1, NC),
                        f"incomplete tiled execution rejected: {decoders}")
        ok &= check(invoke(verify, make(), True) == (1, NC), "uncompared verification exits 1")
else:
    ok = False
    print("missing judge/check_args")
sys.exit(0 if ok else 1)
