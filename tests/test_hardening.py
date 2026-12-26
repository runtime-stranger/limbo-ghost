"""Security tests for the public API surface and the published static site."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from limbo_ghost.backend import create_app
from limbo_ghost.utils import Settings

ROOT = Path(__file__).resolve().parents[1]
CSV = b"1,2\n" * 5000


def make_client(**kw: object) -> TestClient:
    """Return a client for an app with its own settings."""
    return TestClient(create_app(Settings(model_path=None, **kw)))


def test_rate_limit_is_enforced_per_app() -> None:
    client = make_client(rate_limit_per_minute=3)
    codes = [client.get("/api/demo/nope").status_code for _ in range(5)]
    assert codes == [404, 404, 404, 429, 429]
    assert make_client().get("/api/health").status_code == 200


def test_safe_headers() -> None:
    headers = make_client().get("/api/health").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["content-security-policy"]


@pytest.mark.parametrize("size", [str(11 * 1024**3), "-1", "abc"])
def test_oversized_body_is_refused_before_reading(size: str) -> None:
    r = make_client().post("/api/analyze-upload", content=b"x", headers={"content-length": size})
    assert r.status_code == 413


def test_upload_needs_the_key() -> None:
    client = make_client(api_key="k" * 16)
    files = {"file": ("a.csv", CSV)}
    assert client.post("/api/analyze-upload", files=files).status_code == 401
    assert client.get("/api/demo/dream", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/demo/dream", headers={"X-API-Key": "k" * 16}).status_code == 200


@pytest.mark.parametrize("name", ["../../etc/passwd.csv", "..\\..\\boot.csv", "/abs/x.csv"])
def test_paths_in_file_names_are_dropped(name: str) -> None:
    r = make_client().post("/api/analyze-upload", files={"file": (name, CSV)})
    if r.status_code == 200:
        assert not re.search(r"[/\\]", r.json()["filename"])
    else:
        assert r.status_code == 400


def test_static_files_stay_inside_the_frontend() -> None:
    client = make_client()
    for path in ("/static/../pyproject.toml", "/static/%2e%2e/pyproject.toml"):
        assert "[project]" not in client.get(path).text


def test_static_site_runs_without_server_packages(tmp_path: Path) -> None:
    """The zip sent to browsers must import only numpy, scipy and pywavelets."""
    builder = str(ROOT / "scripts" / "build_site.py")
    subprocess.run([sys.executable, builder, "--out", str(tmp_path)], check=True)  # noqa: S603
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'data-engine="browser"' in page
    assert "Content-Security-Policy" in page
    with zipfile.ZipFile(tmp_path / "engine.zip") as z:
        z.extractall(tmp_path / "engine")
    code = (
        "import sys\n"
        "from limbo_ghost.backend.report import analyse_sample\n"
        "heavy = {'torch', 'fastapi', 'mne', 'pylsl', 'onnxruntime', 'pydantic'}\n"
        "print(analyse_sample('dream')['category']['key'], sorted(heavy & set(sys.modules)))\n"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=tmp_path / "engine", capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path / "engine")}, check=False,
    )
    assert done.stdout.strip() == "dream []", done.stderr
