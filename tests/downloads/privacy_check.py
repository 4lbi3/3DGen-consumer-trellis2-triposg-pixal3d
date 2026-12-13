"""Regression checks for the private launcher and the ordinary online downloader. No real credentials or GPU."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from launcher_env import download_environment, private_environment

with tempfile.TemporaryDirectory() as tmp:
    mock = dict(HF_HOME=tmp, HF_TOKEN_PATH=str(Path(tmp) / "token"), HF_TOKEN="fixture",
                HUGGING_FACE_HUB_TOKEN="fixture", HF_ENDPOINT="http://127.0.0.1:9",
                HTTPS_PROXY="http://127.0.0.1:9", GRADIO_SHARE="True", GRADIO_SERVER_NAME="0.0.0.0",
                PYTHONPATH="untrusted-folder", UNRELATED_API_KEY="fixture", CLOUD_PASSWORD="fixture",
                SSH_AUTH_SOCK="fixture", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with patch.dict(os.environ, mock, clear=True):
        offline, online = private_environment(), download_environment()
    for env in (offline, online):
        assert not {"UNRELATED_API_KEY", "CLOUD_PASSWORD", "SSH_AUTH_SOCK", "GRADIO_SERVER_NAME"} & env.keys()
        assert "untrusted-folder" not in env.get("PYTHONPATH", "")
        assert env["HF_HOME"] == tmp
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "HTTPS_PROXY"):
        assert name not in offline and online[name] == mock[name]
    assert offline["HF_TOKEN_PATH"] != mock["HF_TOKEN_PATH"] == online["HF_TOKEN_PATH"]
    assert offline["GRADIO_SHARE"] == offline["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert offline["HF_HUB_OFFLINE"] == offline["TRANSFORMERS_OFFLINE"] == offline["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert online["HF_HUB_OFFLINE"] == online["TRANSFORMERS_OFFLINE"] == "0"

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

        root = Path(tmp)
        with patch.object(app, "ROOT", root), patch.object(app, "available_pipelines", return_value=[]), \
                patch.object(registry, "gpu_visible", return_value=(False, "test")), \
                patch.object(app, "build_ui") as ui, \
                patch.object(sys, "argv", ["app.py", "--host", "0.0.0.0", "--gallery", str(root)]):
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
print("privacy_check: ok")
