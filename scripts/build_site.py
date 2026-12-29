"""Build the server-free site: the page plus the analysis code as a zip.

Usage:
    python scripts/build_site.py [--out site]

The result can be hosted by any static web server (GitHub Pages is used).
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "backend/intake.py", "backend/report.py", "backend/journeys.py", "backend/findings.py",
    "backend/narratives.py",
    "backend/portrait.py", "backend/situations.py",
    "data/documents.py", "data/formats.py", "data/pictures.py", "data/recording.py",
    "data/scenario_samples.py",
    "models/scenario.py", "processing/__init__.py", "processing/bandpower.py",
    "processing/coherence.py", "processing/complexity.py", "processing/entropy.py",
    "processing/filters.py", "processing/pipeline.py",
)
# The real package initialisers import FastAPI and PyTorch, which a browser lacks.
EMPTY = ("__init__.py", "backend/__init__.py", "data/__init__.py", "models/__init__.py")
POLICY = "; ".join((
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' https://cdn.jsdelivr.net",
    "worker-src 'self' blob:",
    "connect-src 'self' https: http://localhost:* http://127.0.0.1:*",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src https://fonts.gstatic.com",
    "img-src 'self' data: blob:",
    "media-src blob:",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
))


def build(out: Path) -> Path:
    """Write the site into ``out`` and return it."""
    out.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    marker = 'data-engine="server"'
    if marker not in page:
        raise SystemExit("frontend/index.html has no data-engine marker.")
    page = page.replace(marker, 'data-engine="browser"', 1).replace(
        '<meta charset="UTF-8" />',
        '<meta charset="UTF-8" />\n'
        f'<meta http-equiv="Content-Security-Policy" content="{POLICY}" />',
        1,
    )
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")
    for name in ("engine.js", "soru.html"):
        shutil.copyfile(ROOT / "frontend" / name, out / name)
    shutil.copyfile(ROOT / "docs" / "sunum.pdf", out / "sunum.pdf")
    (out / ".nojekyll").touch()
    with zipfile.ZipFile(out / "engine.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in EMPTY:
            z.writestr(f"limbo_ghost/{name}", "")
        for name in MODULES:
            z.write(ROOT / "src" / "limbo_ghost" / name, f"limbo_ghost/{name}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "site")
    print(f"Site written to {build(parser.parse_args().out)}")
