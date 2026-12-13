# 3DGen-consumer-trellis2-triposg-pixal3d

**Turn one image into a textured 3D model on your own GPU.** Run TRELLIS.2, TripoSG and Pixal3D
from a local web interface. Generate a GLB in one pass, compare several shapes before texturing,
or apply a new texture to a mesh you already have.

[What's new in 0.2.0](#whats-new-in-020) · [Install](#installation) · [Start again](#start-again) · [User guide](#user-guide) · [Upgrade](#upgrading) · [Technical reference](docs/REFERENCE.md)

![Generate shows the crown image, the cut-out, pipeline choices and the rendered GLB beside the download link.](docs/images/generate.jpg)

## What's new in 0.2.0

This release updates the project previously called **trellis2-consumer**.

- **Windows launcher.** Double-click `run_windows.bat` to start locally. Missing weights are offered for download with your confirmation. Use `--private` for a separate offline session.
- **Model downloads and recovery.** An incomplete cache no longer prevents startup. The app can repair damaged files while keeping working pipelines available. TripoSG rejects truncated weights.
- **Staged editing.** Each new cut-out and photo reprojection gets its own folder. History reopens the selected version with its settings, including CPU or GPU export. Changing the cut-out updates the image used for native TRELLIS.2 and Pixal3D texturing.
- **Mesh and texture fixes.** Projection checks for flipped and collapsed faces, simplification carries the corrected surface through edge collapses, and hidden-face detection handles large triangles. Normal maps and photo reprojection also received fixes.
- **Clearer failures.** The app rejects unsuitable transparent inputs before inference and releases GPU resources after failed runs. Model availability follows the current platform and visible GPU.

**Upgrading an existing installation?** [Rebuild the native extensions](#upgrading) before using this release.

## Installation

### Choose your platform

| System | GPU and runtime | TRELLIS.2 | TripoSG and Pixal3D | Instructions |
|---|---|---|---|---|
| Windows 11, native | NVIDIA CUDA | Yes | Yes | [PowerShell](#windows-with-nvidia) |
| Linux | NVIDIA CUDA | Yes | Yes | [Bash](#linux-with-nvidia) |
| WSL2 on Windows | NVIDIA CUDA | Yes | Disabled in the registry | [Ubuntu on WSL2](#wsl2-with-nvidia) |
| Linux | AMD ROCm | Yes | Yes | [Bash](#linux-with-amd) |

The project has run on a **6 GB RTX 3060 Laptop GPU** and a **Radeon 780M** with 32 GB of shared RAM.
Weight streaming loads model layers as needed. Large meshes can still exceed available memory.
AMD on native Windows and CPU-only generation are unsupported. The CPU export option still needs a GPU for inference.

### Before you start

1. Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
   Setup creates a Python 3.12 environment and builds native extensions.
2. Request access to [DINOv3 on Hugging Face](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
   Once approved, use a [read token](https://huggingface.co/settings/tokens) from that account at the interactive
   `hf auth login` prompt below. Skip login if already authenticated. Keep tokens out of commands and files in the repository.
3. Allow roughly **6–11 GB** for the environment and **11.5 GB** for the first TRELLIS.2 `512` download.
   More pipelines, build files and saved jobs need extra space. The [model guide](#choosing-a-model) lists optional downloads.

Choose **one** path below. The commands assume a new installation. Keep the terminal open while the app runs.

### Windows with NVIDIA

Install an NVIDIA driver, CUDA Toolkit **12.4** with `nvcc` and the development headers, and Visual Studio
Build Tools **2019 or 2022** with **Desktop development with C++**. Use a short writable path for the build.
In PowerShell, from a folder where you want to create `3dgen`, run

```powershell
git clone https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d.git 3dgen
Set-Location .\3dgen
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\setup.ps1
.\.venv\Scripts\hf.exe auth login
.\run_windows.bat
```

The launcher opens [127.0.0.1:7862](http://127.0.0.1:7862) automatically. PyTorch SDPA is the tested
Windows attention backend. Flash Attention is optional.

### Linux with NVIDIA

Install an NVIDIA driver, GCC/G++ and CUDA Toolkit **12.x** with `nvcc`. CUDA 12.4 matches the pinned
PyTorch build. If the toolkit lives elsewhere, set `CUDA_HOME` to its installation directory first.

```bash
git clone https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d.git 3dgen
cd 3dgen
BACKEND=cuda ./setup.sh
source env.sh
hf auth login
python app.py
```

Open [127.0.0.1:7860](http://127.0.0.1:7860). The installer tries a pinned Flash Attention wheel.
Use `FLASH_ATTN=0 BACKEND=cuda ./setup.sh` to select the SDPA installation path.

### WSL2 with NVIDIA

Install the NVIDIA driver on Windows and the Linux CUDA toolkit with `nvcc` inside WSL2.
Use a Linux terminal with Git, uv and GCC/G++ installed. Check that `nvidia-smi` works there.
Keep the checkout and model cache in the Linux filesystem for faster streaming.
The tested combination is Ubuntu 24.04 with CUDA 12.4.

```bash
cd ~
git clone https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d.git 3dgen
cd 3dgen
BACKEND=cuda MAX_JOBS=4 ./setup.sh
source env.sh
hf auth login
python app.py
```

Open [127.0.0.1:7860](http://127.0.0.1:7860) in your Windows browser. WSL2 supports all three
TRELLIS.2 pipelines. Use native Windows or Linux for the optional models.

### Linux with AMD

Install GCC/G++ and check access to `/dev/kfd` and `/dev/dri`. The setup script installs ROCm 10.2
and PyTorch in the project environment. Set `GPU_ARCH` to a target supported by the ROCm wheels.
The example uses **gfx1103** for the Radeon 780M. For a different GPU, replace that value.

```bash
git clone https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d.git 3dgen
cd 3dgen
export GPU_ARCH=gfx1103
BACKEND=rocm ./setup.sh
source env.sh
hf auth login
python app.py
```

Open [127.0.0.1:7860](http://127.0.0.1:7860). For another architecture, set `GPU_ARCH` before sourcing
`env.sh` in each new shell. If a 780M or 760M resets under load with a MES timeout, read the
[firmware notes and rollback instructions](firmware-gc11.0.1/README.md) before changing your system.

## Start again

Run these commands from the project folder. Use **Ctrl+C** in the terminal to stop the server.

| Environment | Start | Local address |
|---|---|---|
| Windows | Double-click `run_windows.bat` | [Port 7862](http://127.0.0.1:7862) |
| Windows, offline | `.\run_windows.bat --private` in PowerShell | [Port 7862](http://127.0.0.1:7862) |
| Linux or WSL2 | `source env.sh && python app.py` | [Port 7860](http://127.0.0.1:7860) |

Both Windows modes bind to loopback and disable Gradio sharing and analytics. Standard mode uses
`outputs/app` and `outputs/staged`. Private mode omits login tokens, disables model downloads and
keeps separate results in `outputs/private`. It still saves files locally. Close one mode before starting the other.

## User guide

### Generate

1. Drop a PNG, JPEG or WebP of one object in **Input image**. Keep the whole subject in frame.
   If your PNG already has transparency, check that the subject is visible.
2. Start with **512** and seed **42**. Keep the recommended settings for the first run.
   Changing the pipeline resets its recommended values while preserving your image and seed.
3. Click **Generate**. When weights are missing, review the size, free space and licenses, then
   click **Download and generate**. Interrupted downloads can resume.
4. Rotate the result in the viewer and click **Download GLB**. For a lighter mesh, lower **Target faces**
   and leave **Bake normal map** on. At 50,000 faces or fewer, Auto uses meshoptimizer when available.

### Choosing a model

| Choice | When to use it | Approximate download |
|---|---|---|
| TRELLIS.2 `512` | First pass or quick comparison | 11.5 GB from an empty cache |
| TRELLIS.2 `1024` | A detailed shape in one pass | 11.5 GB from an empty cache |
| TRELLIS.2 `1024_cascade` | Start at 512, then refine at 1024 | 14 GB from an empty cache |
| TripoSG | Try an alternative shape for a character or portrait, then texture it with TRELLIS.2 | 7.95 GB extra for TripoSG |
| Pixal3D | Generate shape and native texture from the same reference | 23.3 GB extra, about 12.4 GB retained after conversion |

Pipelines share weights. The app calculates what is missing. Texturing an external mesh or a TripoSG shape
also requires the TRELLIS.2 shape encoder (about 0.7 GB) and the selected texture model.
Pixal3D conversion needs about 16.7 GB of extra space at its peak.

### Staged

Use **Staged** when you want to keep a good shape and try different textures or face budgets.

1. **Background** — upload the reference and select **Remove background**. Inspect the cut-out, then
   choose **Continue to Shape**.
2. **Shape** — pick a model and click **Generate shape**. Try another seed if needed. Select a result
   and click **Use for Texture**.
3. **Texture and export** — set the texture resolution and target faces, then click **Texture and export**.
   To texture an existing asset, choose **Use an external mesh** in this phase and supply a GLB, OBJ or PLY.
   Optional photo reprojection blends the reference into the visible side of the texture.

![Staged shows the three saved phases, an imported crown mesh on the left and its newly textured result on the right.](docs/images/staged.jpg)

### History

Filter **History** by **Textured models**, **Shapes** or **Cut-outs**. Select a thumbnail to inspect or
download it. **Open in the Staged tab** restores a saved job and its settings. A one-pass TRELLIS.2 job
needs its shape regenerated before you can try another texture. Staged jobs retain the intermediate state.

![History shows two crown variants, the selected 20,000-face target and the button to reopen it in Staged.](docs/images/history.jpg)

The screenshots use the [crown example from Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/assets/example_image/0a34fae7ba57cb8870df5325b9c30ea474def1b0913c19c596655b85a79fdee4.webp)
and saved outputs from the project's geometry tests.

## Upgrading

Stop the app first. Back up any changes you made under `third_party/`. Setup resets those source trees
and reapplies the patches. **0.2.0 requires rebuilding CuMesh and o-voxel.** Keep your model cache and saved jobs.

If your clone still uses the old public URL, update it once with
`git remote set-url origin https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d.git`.
On a clean checkout of `main`, run `git pull --ff-only` and repeat the setup command for your platform.
Then [start the app](#start-again).

## Troubleshooting and further reading

- **Gated download fails.** Check [DINOv3 access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
  and run `hf auth whoami` in the environment. On Windows use `.\.venv\Scripts\hf.exe auth whoami`.
- **Missing model or unsupported device.** Run `python -m stages.registry` after `source env.sh`,
  or `.\.venv\Scripts\python.exe -m stages.registry` on Windows.
- **Out of memory.** Start with `512`, keep streaming enabled and reduce texture size. Very dense
  meshes can still run out of memory during export.
- **Export time.** Some low-poly exports on the 780M and WSL2 took longer than the previous build.
  See [release measurements](docs/REFERENCE.md#release-020) for the tested cases.
- [CLI and advanced settings](docs/REFERENCE.md#usage) · [Staged workflows](docs/REFERENCE.md#staged-mode) · [Memory and benchmarks](docs/REFERENCE.md#weight-streaming) · [Geometry tests](docs/REVIEW_DEC06_GEOMETRY.md) · [Adding a model](docs/MODEL_REGISTRY.md)

Only load saved jobs and weights from trusted sources. Jobs can include serialized model state.
This community project uses the [MIT license](LICENSE). Model weights are downloaded separately and
have their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [dependency inventory](LICENSES_INVENTORY.md).
The project is independent of Microsoft, AMD and NVIDIA.
