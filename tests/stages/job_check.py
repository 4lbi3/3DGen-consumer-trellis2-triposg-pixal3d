"""CPU check of what a job keeps (review B2): every result that can be the parent of another has its own folder, the
results made from it keep pointing at it, and jobs written before still open.

The models are instrumented: they record what they receive and write small files. Callbacks are the web UI's
registered ones (start_background, run_background, run_shape, run_texture, finish_texture, open_result).

Usage: python tests/stages/job_check.py      (CHECK_TRACEBACK=1 for the tracebacks)
"""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ui_harness import UI, Checks, artifact, select, value, write_glb

import gradio as gr
import numpy as np
import torch
from PIL import Image

from stages.artifacts import Job, read_meta
from stages.registry import ShapeParams, ShapeResult, Status, TextureParams, TextureResult
from stages import trellis2 as t2
from stages import pixal3d as p3d

with patch("stages.reproject.core.landmarks_python", return_value=None):
    ui = UI()
check = Checks("job_check")
RED, BLUE = (255, 0, 0, 255), (0, 0, 255, 255)


# ----------------------------------------------------------------------------- instrumented models

class Remover:
    colors = []

    def __init__(self, runtime):
        pass

    def remove(self, image, ctx):
        mask = Image.new("RGBA", (8, 8), Remover.colors.pop(0))
        mask.putpixel((7, 7), (0, 0, 0, 0))
        return mask

    def unload(self):
        pass


class Shape:
    seen = []

    def __init__(self, runtime, fmt=t2.STATE_FORMAT):
        self.fmt = fmt

    def generate(self, rgba, params, ctx):
        import trimesh
        Shape.seen.append(rgba.convert("RGBA").getpixel((0, 0)))
        return ShapeResult(mesh=trimesh.creation.box(), state={"format": self.fmt, "pipeline": "512"},
                           info={"seed": params.seed, "pipeline": "512"})

    def unload(self):
        pass


class Texturer:
    calls = []

    def __init__(self, runtime):
        pass

    def texture(self, mesh, rgba, params, output, ctx, state=None):
        Texturer.calls.append((params, rgba.convert("RGBA").getpixel((0, 0))))
        write_glb(output)
        return TextureResult(glb=output, info={"seed": params.seed})

    def unload(self):
        pass


class Post:
    calls = []

    def __init__(self, runtime):
        pass

    def apply(self, glb, rgba, output, ctx, **options):
        Post.calls.append((options, rgba.convert("RGBA").getpixel((0, 0))))
        shutil.copyfile(glb, output)
        return {"applied": True, "reason": f"min_iou {options.get('min_iou')}"}

    def unload(self):
        pass


def instrument(stage, key, factory):
    spec = ui.registry.get(stage, key)
    spec.factory, spec.needs = factory, (lambda extra=None: ())
    spec.status, spec.check = (lambda extra=None: Status("ready")), (lambda: (True, ""))
    ui.registry._instances.pop((stage, key), None)


for key in ui.registry.specs["background"]:
    instrument("background", key, Remover)
instrument("shape", "trellis2_512", Shape)
instrument("shape", "trellis2_1024_cascade", Shape)
instrument("shape", "triposg", Shape)
instrument("shape", "pixal3d", lambda runtime: Shape(runtime, p3d.STATE_FORMAT))
for key in ("trellis2", "trellis2_mesh", "pixal3d"):
    instrument("texture", key, Texturer)
instrument("post", "reproject", Post)

RUN_SHAPE, RUN_TEX = ui.fn("run_shape"), ui.fn("run_texture")
TX_FILE = ui.fn("finish_texture").outputs[3]


def defaults(fn, first):
    return [getattr(c, "value", None) for c in fn.inputs[first:]]


def request(path, source=None):
    return json.dumps([path, source])


def new_job(color, view=ui):
    Remover.colors.append(color)
    req = view.fn("start_background").fn(None, Image.new("RGB", (8, 8), (200, 200, 200)))[0]
    return json.loads(req)[0], view.fn("run_background").fn(req, "birefnet")["folder"]


def background(path, color, view=ui):
    Remover.colors.append(color)
    return view.fn("run_background").fn(request(path), "birefnet")["folder"]


def shape(path, bg):
    return RUN_SHAPE.fn(request(path, bg), "trellis2_512", 42, False, 12, *defaults(RUN_SHAPE, 5))["folder"]


def texture(path, sh, reproject=False):
    args = defaults(RUN_TEX, 1)
    names = ["key", "seed", "steps", "size", "faces", "simpl", "normal", "hidden", "alpha", "reproj", "lm"]
    args[:len(names)] = ["trellis2", 42, 12, 1024, 200000, "auto", True, True, False, reproject, False]
    return RUN_TEX.fn(request(path, sh), *args)


def rgba(folder):
    return Image.open(Path(folder) / "rgba.png").convert("RGBA").getpixel((0, 0))


# ----------------------------------------------------------------------------- overwriting

@check
def second_background_keeps_the_first():
    """Two cut-outs with the same model: two folders; the shape made from the first keeps the red one."""
    path, red = new_job(RED)
    sh = shape(path, red)
    blue = background(path, BLUE)
    assert blue != red, f"both in {red}"
    assert rgba(red) == RED, f"the first cut-out is now {rgba(red)}"
    assert rgba(blue) == BLUE
    assert Path(path, read_meta(sh)["parent"]) == Path(red)
    texture(path, sh)
    assert Texturer.calls[-1][1] == RED, "the texture of the first shape did not use its cut-out"


@check
def two_reprojections_both_kept():
    """Two runs of the post-process with different options: two results, each with its own settings."""
    path, bg = new_job(RED)
    tex = texture(path, shape(path, bg))["folder"]
    job = Job(path, ui.registry)
    a = job.run_post("reproject", texture=tex, min_iou=0.88)
    b = job.run_post("reproject", texture=tex, min_iou=0.70)
    assert a != b, f"both in {a}"
    assert read_meta(a)["params"]["min_iou"] == 0.88 and read_meta(b)["params"]["min_iou"] == 0.70
    assert (Path(a) / "model.glb").exists() and (Path(b) / "model.glb").exists()


@check
def staged_reprojection_shows_its_own_result():
    """The texture phase with reprojection twice on the same texture is not possible, but a run shows its own post."""
    path, bg = new_job(RED)
    result = texture(path, shape(path, bg), reproject=True)
    page = ui.call("finish_texture", path, result)
    assert "/post/" in str(page[TX_FILE]), f"shows {page[TX_FILE]}"


@check
def existing_job_still_opens():
    """A job written with the old layout (background/<model>, post/<model>): opens, and new runs do not overwrite it."""
    job = ui.staged / "20261201-090000"
    job.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(job / "input.png")
    artifact(job / "background" / "birefnet", {"stage": "background", "model": "birefnet", "params": {}},
             [lambda f: Image.new("RGBA", (8, 8), RED).save(f / "rgba.png")])
    artifact(job / "shape" / "trellis2_512-s42", {"stage": "shape", "model": "trellis2_512", "params": {"seed": 42},
                                                  "parent": "background/birefnet", "state_format": t2.STATE_FORMAT},
             [lambda f: write_glb(f / "mesh.glb"), lambda f: write_glb(f / "preview.glb")])
    tex = artifact(job / "texture" / "trellis2", {"stage": "texture", "model": "trellis2", "params": {"seed": 42},
                                                  "parent": "shape/trellis2_512-s42",
                                                  "background": "background/birefnet"},
                   [lambda f: write_glb(f / "model.glb")])
    artifact(tex / "post" / "reproject", {"stage": "post", "model": "reproject", "params": {"landmarks": False},
                                          "parent": "texture/trellis2", "info": {"applied": True}},
             [lambda f: write_glb(f / "model.glb", 2.0)])
    for target in (tex, tex / "model.glb", tex / "post" / "reproject" / "model.glb"):
        page = ui.call("open_result", str(target))
        assert page[TX_FILE], f"nothing opened for {target}"
    new = background(str(job), BLUE)
    assert rgba(job / "background" / "birefnet") == RED and Path(new) != job / "background" / "birefnet"


# ----------------------------------------------------------------------------- History -> new texture

def inputs(block, page):
    """Values sent by the current page, including Gradio States and updates of individual controls."""
    return [value(page[c]) if c in page else c.value for c in block.inputs]


def history(view, glb):
    listed = view.fn("scan").fn("texture", None)[1]
    i = next(i for i, row in enumerate(listed["rows"]) if row[0] == str(glb))
    pick = view.fn("select")
    chosen = pick.fn(listed, select(i, listed["rows"][i][2]))[6]
    page = view.call("open_result", chosen)
    assert set(page).issubset(view.fn("open_result").outputs)
    return page


def rerun(view, page):
    start, run = view.fn("start_texture"), view.fn("run_texture")
    req = start.fn(*inputs(start, page))[0]
    return run.fn(req, *inputs(run, page)[1:])


def upload(view=ui):
    path, red = new_job(RED, view)
    mesh = write_glb(Path(path) / "external.glb")
    req = view.fn("start_upload").fn(path, None, str(mesh))[0]
    result = view.fn("upload_mesh").fn(req, str(mesh))
    page = view.call("finish_background", path, {"job": path, "folder": red})
    page.update(view.call("finish_shape", path, result))
    page[view.fn("start_texture").inputs[0]] = path
    original = rerun(view, page)
    assert Texturer.calls[-1][1] == RED
    assert read_meta(original["folder"])["model"] == "trellis2_mesh"
    blue = background(path, BLUE, view)
    assert Job(path, view.registry).latest("background") == Path(blue)
    return path, red, blue, original


@check
def uploaded_texture_keeps_selected_cutout():
    path, red, blue, original = upload()
    page = history(ui, original["file"])
    assert Path(page[ui.component("Input: cut-out")]) == Path(red, "rgba.png")
    result = rerun(ui, page)
    params, pixel = Texturer.calls[-1]
    assert pixel == RED
    assert params.seed == read_meta(original["folder"])["params"]["seed"]
    assert Path(path, read_meta(result["folder"])["background"]) == Path(red)
    # A subsequent explicit choice of B takes precedence over A.
    page.update(ui.call("use_background", path, blue))
    changed = rerun(ui, page)
    assert Texturer.calls[-1][1] == BLUE
    assert Path(path, read_meta(changed["folder"])["background"]) == Path(blue)


@check
def post_keeps_its_own_cutout_and_settings():
    with patch("stages.reproject.core.landmarks_python", return_value="python"), \
            patch("stages.reproject.core.landmarks_model", return_value="model"):
        ready = UI()
    path, red, blue, original = upload(ready)
    # Open a CLI result with landmarks available.
    saved = {"min_iou": 0.70, "min_ncc": -0.1234, "flow": False, "landmarks": True}
    post = Job(path, ready.registry).run_post("reproject", texture=original["folder"], background=blue, **saved)
    page = history(ready, post / "model.glb")
    result = rerun(ready, page)
    assert Texturer.calls[-1][1] == RED and Post.calls[-1] == (saved, BLUE)
    assert read_meta(result["folder"])["background"] == read_meta(original["folder"])["background"]
    meta = read_meta(Path(result["file"]).parent)
    assert meta["params"] == saved and meta["background"] == read_meta(post)["background"]
    # Typed changes win, including False/True and zero.
    page[ready.component("Minimum silhouette IoU")] = 0.0
    page[ready.component("Optical-flow registration")] = True
    rerun(ready, page)
    assert Post.calls[-1] == ({**saved, "min_iou": 0.0, "flow": True}, BLUE)
    # Choosing the texture alone releases the post's input and its settings.
    page = history(ready, original["file"])
    page[ready.component("Project the photo onto the front")] = True
    rerun(ready, page)
    assert Post.calls[-1] == ({"landmarks": False, "min_iou": 0.88, "min_ncc": 0.12, "flow": True}, RED)


@check
def missing_landmarks_can_be_unchecked_before_rerun():
    path, red, blue, original = upload()
    post = Job(path, ui.registry).run_post("reproject", texture=original["folder"], background=blue,
                                            min_iou=0.70, flow=False, landmarks=True)
    page = history(ui, post / "model.glb")
    lm = ui.component("Align faces with landmarks (MediaPipe, Apache-2.0)")
    assert not lm.interactive and value(page[lm]) and page[lm]["interactive"]
    guard = next(f for f in ui.fns("check") if lm in f.inputs)
    count = len(Texturer.calls)
    for action in (lambda: guard.fn(*inputs(guard, page)), lambda: rerun(ui, page)):
        try:
            action()
            raise AssertionError("missing landmarks were accepted")
        except gr.Error as e:
            assert "MediaPipe" in str(e)
    assert len(Texturer.calls) == count
    page[lm] = False
    assert guard.fn(*inputs(guard, page))[1]
    result = rerun(ui, page)
    expected = {"min_iou": 0.70, "min_ncc": 0.12, "flow": False, "landmarks": False}
    assert Post.calls[-1] == (expected, BLUE)
    assert read_meta(Path(result["file"]).parent)["params"] == expected


@check
def inputs_stay_inside_the_job():
    _, _, _, original = upload()
    _, other_bg = new_job(BLUE)
    page = history(ui, original["file"])
    page[ui.component("Project the photo onto the front")] = True
    start = ui.fn("start_texture")
    count = len(Texturer.calls)
    for index in (2, 3):
        data = json.loads(start.fn(*inputs(start, page))[0])
        data[index] = other_bg
        try:
            RUN_TEX.fn(json.dumps(data), *inputs(RUN_TEX, page)[1:])
            raise AssertionError("accepted a cut-out from another job")
        except gr.Error as e:
            assert "cut-out" in str(e)
    assert len(Texturer.calls) == count


class NativePipe:
    """Observe the inputs to both native samplers. A pixel stands in for an image embedding."""
    device, low_vram, moge = "cpu", False, None
    models = {"tex_slat_flow_model_512": None, "tex_slat_flow_model_1024": None}
    image_cond_model = rembg_model = SimpleNamespace(model=None)

    def __init__(self):
        self.samples, self.preprocessed, self.resolutions = [], [], []

    def preprocess_image(self, image):
        self.preprocessed.append(image.getpixel((0, 0)))
        return image

    def get_cond(self, images, resolution):
        self.resolutions.append(resolution)
        return {"cond": torch.tensor([images[0].getpixel((0, 0))])}

    def sample_tex_slat(self, cond, model, slat, sampler):
        self.samples.append(tuple(cond["cond"][0].tolist()))
        return "tex"

    def run_texture(self, slat, grid, image, camera, sampler):
        assert (grid, camera) == (32, {"fov": 1})
        self.samples.append(image.getpixel((0, 0)))
        return "tex"

    def decode_latent(self, *args):
        return ["out"]

    def export_glb(self, out, output, **kwargs):
        write_glb(output)
        return True, True, False, "gpu", "gpu", "cumesh", False


def native_selection(pipeline, resolution):
    path, red = new_job(RED)
    job = Job(path, ui.registry)
    pixal = pipeline == "pixal3d"
    key = "pixal3d" if pixal else "trellis2"
    shape_key = key if pixal else f"trellis2_{pipeline}"
    sh = job.run_shape(shape_key, ShapeParams(), background=red)
    saved = sh / "state.pt"
    torch.save({**job.state(sh), "pipeline": pipeline, "resolution": resolution, "steps": 12, "seed": 42,
                "feats": torch.zeros(1, 8), "coords": torch.zeros(1, 4, dtype=torch.int32),
                "rng_state": torch.get_rng_state(), "tex_cond": torch.tensor([RED]), "grid": 32,
                "views": [{"image": np.array(Image.new("RGBA", (8, 8), RED)), "camera": {"fov": 1}}]}, saved)
    before = saved.read_bytes()
    blue = background(path, BLUE)
    pipe = NativePipe()
    eng = SimpleNamespace(pipe=pipe, export_glb=pipe.export_glb)
    runtime = SimpleNamespace(engine=lambda pipelines: eng, current_engine=lambda: eng, cache={"pixal3d": eng})
    model = p3d.Pixal3DTexturer if pixal else t2.Trellis2NativeTexturer
    instrument("texture", key, lambda _: model(runtime))
    try:
        # A newer background alone must not replace the shape's own cut-out.
        tex = job.run_texture(key, TextureParams(), shape=sh)
        assert pipe.samples == [RED] and not pipe.preprocessed
        page = history(ui, tex / "model.glb")
        page.update(ui.call("use_background", path, blue))
        page[ui.component("Project the photo onto the front")] = True
        changed = rerun(ui, page)
        assert pipe.samples[-1] == BLUE, (pipeline, pipe.samples)
        assert Post.calls[-1][1] == BLUE
        for folder in (changed["folder"], Path(changed["file"]).parent):
            assert Path(path, read_meta(folder)["background"]) == Path(blue)
        # Reopen an independent post override. Only the post should receive red.
        post = job.run_post("reproject", texture=changed["folder"], background=red, landmarks=False)
        page = history(ui, post / "model.glb")
        restored = rerun(ui, page)
        assert pipe.samples[-1] == BLUE and Post.calls[-1][1] == RED
        assert Path(path, read_meta(restored["folder"])["background"]) == Path(blue)
        assert Path(path, read_meta(Path(restored["file"]).parent)["background"]) == Path(red)
        page.update(ui.call("use_background", path, red))
        rerun(ui, page)
        assert pipe.samples == [RED, BLUE, BLUE, RED]
        assert pipe.preprocessed == [BLUE, BLUE]
        assert pipe.resolutions == ([] if pixal else [512 if pipeline == "512" else 1024] * 2)
        assert saved.read_bytes() == before
    finally:
        instrument("texture", key, Texturer)


@check
def native_trellis_cutout():
    native_selection("512", 512)


@check
def native_cascade_cutout():
    # The encoder still uses 1024 when the cascade lowered the shape resolution.
    native_selection("1024_cascade", 896)


@check
def native_pixal_cutout():
    native_selection("pixal3d", 1024)


check.done()
