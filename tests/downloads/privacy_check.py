"""Regression checks for both Windows launcher modes and the online download worker. No real credentials or GPU."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from launcher_env import console_line, download_environment, launcher_environment

with tempfile.TemporaryDirectory() as tmp:
    mock = dict(HF_HOME=tmp, HF_TOKEN_PATH=str(Path(tmp) / "token"), HF_TOKEN="fixture",
                HUGGING_FACE_HUB_TOKEN="fixture", HF_ENDPOINT="http://127.0.0.1:9",
                HTTPS_PROXY="http://127.0.0.1:9", GRADIO_SHARE="True", GRADIO_SERVER_NAME="0.0.0.0",
                PYTHONPATH="untrusted-folder", UNRELATED_API_KEY="fixture", CLOUD_PASSWORD="fixture",
                SSH_AUTH_SOCK="fixture", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with patch.dict(os.environ, mock, clear=True):
        offline = launcher_environment(private=True)
        standard = launcher_environment()
    with patch.dict(os.environ, standard, clear=True):
        online = download_environment()
    assert standard["TRELLIS_PRIVATE"] == "0" and offline["TRELLIS_PRIVATE"] == "1"
    assert standard["HF_HUB_OFFLINE"] == standard["TRANSFORMERS_OFFLINE"] == "1"
    assert standard["GRADIO_SHARE"] == standard["GRADIO_ANALYTICS_ENABLED"] == "False"
    for env in (offline, standard, online):
        assert not {"UNRELATED_API_KEY", "CLOUD_PASSWORD", "SSH_AUTH_SOCK", "GRADIO_SERVER_NAME"} & env.keys()
        assert "untrusted-folder" not in env.get("PYTHONPATH", "")
        assert env["HF_HOME"] == tmp
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "HTTPS_PROXY"):
        assert name not in offline and standard[name] == online[name] == mock[name]
    assert offline["HF_TOKEN_PATH"] != mock["HF_TOKEN_PATH"] == online["HF_TOKEN_PATH"]
    assert offline["GRADIO_SHARE"] == offline["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert offline["HF_HUB_OFFLINE"] == offline["TRANSFORMERS_OFFLINE"] == offline["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert online["HF_HUB_OFFLINE"] == online["TRANSFORMERS_OFFLINE"] == "0"

    unexpected = "[ATTENTION] Using backend: sdpa (auto: flash_attn not importable (OSError: DLL missing))"
    assert console_line(unexpected) == unexpected
    assert "PyTorch SDPA" in console_line("[ATTENTION] Using backend: sdpa (auto: flash_attn not importable "
                                         "(ModuleNotFoundError: No module named 'flash_attn'))")

    with patch.dict(os.environ, offline):
        import model_weights as mw
        with patch.object(mw, "plan_items", return_value=SimpleNamespace(missing=[object()])), \
                patch.object(mw.subprocess, "Popen") as start:
            try:
                list(mw.fetch(["missing"]))
            except mw.DownloadError as e:
                assert e.kind == "offline"
            else:
                raise AssertionError("Private mode accepted a download")
            start.assert_not_called()
        assert not list(mw.fetch([]))

        import app
        import stages.registry as registry
        import downloads_ui
        import gradio as gr

        # A missing model must neither open a confirmation panel nor start a transfer.
        window = MagicMock()
        window.models.unavailable.return_value = None
        window.models.plan.return_value = SimpleNamespace(download_bytes=1000)
        button = MagicMock()
        downloads_ui.DownloadWindow.guard(window, button, lambda: (["missing"], None), [], MagicMock())
        try:
            button.click.call_args.args[0]()
        except gr.Error as e:
            assert "download_models.py" in str(e)
        else:
            raise AssertionError("Private mode offered a download")
        window.ask.assert_not_called()

        # Standard mode shows the plan, without fetching until the user confirms.
        with patch.dict(os.environ, standard):
            window.models.plan.return_value = mw.Plan([mw.ITEMS["trellis2_config"]])
            window.ask.side_effect = lambda plan: downloads_ui.DownloadWindow.ask(window, plan)
            pending, ready, text, _, confirm = button.click.call_args.args[0]()
            assert pending["needs"] == ["missing"] and not ready and "Download needed" in text
            assert confirm["value"] == "Download and generate" and confirm["interactive"]
            window.models.fetch.assert_not_called()

        root = Path(tmp)
        with patch.object(app, "ROOT", root), patch.object(app, "available_pipelines", return_value=[]), \
                patch.object(registry, "gpu_visible", return_value=(False, "test")), \
                patch.object(app, "build_ui") as ui, \
                patch.object(sys, "argv", ["app.py", "--host", "0.0.0.0", "--gallery", str(root)]):
            ui.return_value.local_url = "http://127.0.0.1:7862/"
            os.environ.pop("TRELLIS_NO_BROWSER", None)
            app.main()
            opts = ui.return_value.launch.call_args.kwargs
            assert opts["server_name"] == "127.0.0.1" and opts["server_port"] == 7862
            assert opts["share"] is False and opts["inbrowser"] is True
            from starlette.applications import Starlette
            from starlette.responses import Response
            from starlette.testclient import TestClient
            server = Starlette(**opts["app_kwargs"])
            server.add_route("/", lambda request: Response("ok"))
            with TestClient(server) as client:
                headers = client.get("/").headers
                policy = headers["content-security-policy"]
                assert "default-src 'self'" in policy and "https:" not in policy
                assert "connect-src 'self'" in policy and headers["referrer-policy"] == "no-referrer"
            folders = root / "outputs" / "private"
            assert set(opts["allowed_paths"]) == {str(folders / "app"), str(folders / "staged"),
                                                   str(ROOT / "cache" / "private" / "thumbnails")}
            with patch.dict(os.environ, standard), patch.object(app, "PRIVATE", False), \
                    patch.object(app, "THUMBS", root / "cache" / "thumbnails"):
                app.main()
                opts = ui.return_value.launch.call_args.kwargs
                assert opts["server_name"] == "127.0.0.1" and opts["server_port"] == 7862
                assert opts["share"] is False and opts["quiet"] is True
                assert set(opts["allowed_paths"]) == {str(root / "outputs" / "app"),
                                                      str(root / "outputs" / "staged"), str(app.THUMBS)}
print("privacy_check: ok")
