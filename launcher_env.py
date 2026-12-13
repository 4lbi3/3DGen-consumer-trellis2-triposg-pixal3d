"""Only stdlib here. The Windows launcher runs with -I -S before loading any site packages."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
# Retain OS, loader and model-cache settings. Never copy the whole login environment.
COMMON = set("""
    PATH PATHEXT SYSTEMROOT WINDIR SYSTEMDRIVE COMSPEC PROGRAMDATA PROGRAMFILES PROGRAMFILES(X86)
    PROGRAMW6432 APPDATA LOCALAPPDATA HOMEDRIVE HOMEPATH USERPROFILE TEMP TMP TMPDIR
    PROCESSOR_ARCHITECTURE NUMBER_OF_PROCESSORS HOME LANG LC_ALL LC_CTYPE LD_LIBRARY_PATH
    VIRTUAL_ENV CUDA_HOME CUDA_PATH CUDA_PATH_V12_4 CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
    ROCR_VISIBLE_DEVICES ROCM_PATH HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE XDG_CACHE_HOME
""".split())
DOWNLOAD = set("""
    HF_TOKEN HF_TOKEN_PATH HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN HF_ENDPOINT
    HF_HUB_ETAG_TIMEOUT HF_HUB_DOWNLOAD_TIMEOUT HF_HUB_DISABLE_SYMLINKS_WARNING
    HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY REQUESTS_CA_BUNDLE CURL_CA_BUNDLE SSL_CERT_FILE SSL_CERT_DIR
""".split())


def selected(names):
    return {k: v for k, v in os.environ.items() if k.upper() in names}


def download_environment():
    env = selected(COMMON | DOWNLOAD)
    env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0", HF_HUB_DISABLE_PROGRESS_BARS="1",
               HF_HUB_DISABLE_XET="1",    # plain HTTP, so file sizes track progress and partial files resume
               HF_HUB_VERBOSITY="error",  # warnings may print signed URLs
               HF_HUB_ENABLE_HF_TRANSFER="0", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1",
               PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    return env


def launcher_environment(*, private=False):
    # The UI stays offline. Only the download worker goes online after confirmation.
    env = selected(COMMON if private else COMMON | DOWNLOAD)
    scripts = Path(sys.executable).parent
    cuda = env.get("CUDA_HOME") or env.get("CUDA_PATH_V12_4") or r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
    trellis = ROOT / "third_party" / "TRELLIS.2"
    paths = [ROOT, ROOT / "shims", trellis]
    # In-place extensions take precedence in a checkout sharing a venv. Normal setup installs wheels.
    for source, package in ((trellis / "o-voxel", "o_voxel"), (ROOT / "third_party" / "CuMesh", "cumesh")):
        if any((source / package).glob("_C*.pyd")):
            paths.append(source)
    cache = ROOT / "cache" / ("private" if private else "launcher")
    if private:
        env.update(HF_TOKEN_PATH=str(cache / "no-auth" / "token"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    # Gradio checks its own loopback URL. Keep any user-defined proxy exclusions too.
    bypass = env.pop("no_proxy", "") or env.get("NO_PROXY", "")
    env.update(VIRTUAL_ENV=str(scripts.parent), CUDA_HOME=cuda, BACKEND="cuda", TRELLIS_ROCM_ROOT=str(ROOT),
               PATH=os.pathsep.join([str(scripts), str(Path(cuda) / "bin"), env.get("PATH", "")]),
               PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUTF8="1", PYTHONNOUSERSITE="1",
               SPARSE_CONV_BACKEND="flex_gemm", TRELLIS_SDPA_CHUNK_ELEMS="1099511627776",
               PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:256",
               TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
               TRITON_CACHE_DIR=str(ROOT / "cache" / "triton"),
               TRELLIS_LAUNCHER="1", TRELLIS_PRIVATE="1" if private else "0",
               GRADIO_TEMP_DIR=str(cache / "gradio"), GRADIO_ANALYTICS_ENABLED="False", GRADIO_SHARE="False",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               NO_PROXY="localhost,127.0.0.1" + ("," + bypass if bypass else ""))
    if os.environ.get("TRELLIS_NO_BROWSER") == "1":
        env["TRELLIS_NO_BROWSER"] = "1"
    return env


def console_line(line):
    """Shorten the two expected upstream banners only. Keep unexpected import failures visible."""
    if line.rstrip() == ("[ATTENTION] Using backend: sdpa (auto: flash_attn not importable "
                         "(ModuleNotFoundError: No module named 'flash_attn'))"):
        return "Attention    PyTorch SDPA\n"
    if line.rstrip() == "[SPARSE] Conv backend: flex_gemm; Attention backend: sdpa":
        return "Sparse       FlexGEMM / SDPA\n"
    return line


def main():
    private = sys.argv[1:] == ["--private"]
    sys.stdout.reconfigure(errors="backslashreplace")
    print("TRELLIS.2 Consumer", flush=True)
    print("Starting local interface...", flush=True)
    command = [sys.executable, "-s", "-B", "-u", str(ROOT / "app.py")]
    # Leave stderr attached to the console for warnings and tracebacks.
    with subprocess.Popen(command, env=launcher_environment(private=private), cwd=ROOT,
                          stdout=subprocess.PIPE, encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            print(console_line(line), end="", flush=True)
        return child.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
