/* Runs the project's own Python analysis inside the browser (Pyodide), so the
   published site needs no server and a recording never leaves the computer.
   engine.zip is produced by scripts/build_site.py from src/limbo_ghost. */
"use strict";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

// Fetched only when a file needs them, and checked against these hashes.
const EXTRA = {
  mne: { packages: ["decorator", "jinja2", "lazy-loader", "matplotlib", "packaging", "tqdm", "h5py"], wheels: [
    ["https://files.pythonhosted.org/packages/6c/da/a3280dbd8f0024b287b625ef97f8ef79ae853ed852e7732641d0ec3c2160/mne-1.12.1-py3-none-any.whl",
     "sha256-eCO9J21XDpvtLmPo2G/b501e54F7bQGo5NyVEO+eOpE="],
    ["https://files.pythonhosted.org/packages/cf/7e/3fadfe6b6ef3f71bf171bca80f8663d0a566133c0e9b8b2434e66945fd5b/pymatreader-1.3.2-py3-none-any.whl",
     "sha256-+mSZzxLyajntwt7wVnLZW9egU+XXwSKW/RbkttkD4mo="],
    ["https://files.pythonhosted.org/packages/47/9d/7ebe9cb05267a65a8217f724aea0e50071a084402e6e0f76f51434d94c2e/xmltodict-1.1.1-py3-none-any.whl",
     "sha256-a/XX94fD+qPWklQhFivEA7yLyClKkVy/cQsj87e+7ZY="],
    ["https://files.pythonhosted.org/packages/07/6c/aa3f2f849e01cb6a001cd8554a88d4c77c5c1a31c95bdf1cf9301e6d9ef4/defusedxml-0.7.1-py2.py3-none-any.whl",
     "sha256-o1Ln5Ch3AobMiZ4lQrbNrtsrSVP/JpohAQPsWPYZimE="],
  ] },
  picture: { packages: ["pillow"], wheels: [] },
  pdf: { packages: ["pillow"], wheels: [
    ["https://files.pythonhosted.org/packages/22/9e/d1dfa9f3fe72390050fff365c34137aab93f9d46771046fdd33ba0281ada/pypdf-7.4.2-py3-none-any.whl",
     "sha256-UMBX0pKLM3dXlEr/UNnaT3JmY4H5+U82hPSQ8TgL0/c="],
  ] },
  ppt: { packages: ["pillow"], wheels: [
    ["https://files.pythonhosted.org/packages/17/d3/b64c356a907242d719fc668b71befd73324e47ab46c8ebbbede252c154b2/olefile-0.47-py2.py3-none-any.whl",
     "sha256-VDx9oqetrfISFJOLt5yD6hK0c6S27krUv4VOdxXhPR8="],
  ] },
};
const needs = (names) => {
  const has = (re) => names.some((n) => re.test(n));
  if (has(/\.(vhdr|ahdr|set|gdf|fif|fif\.gz|cnt|raw|eeg)$|\.mff\//i)) return "mne";
  if (has(/\.pdf$/i)) return "pdf";
  if (has(/\.ppt$/i)) return "ppt";
  return has(/\.(png|jpe?g|webp|gif|pptx)$/i) ? "picture" : null;
};

const PYTHON = `
import json
from limbo_ghost.backend.intake import analyse_files
from limbo_ghost.backend.report import analyse_sample
from limbo_ghost.data.recording import RecordingError

def run_sample(scenario, category, seed):
    return json.dumps(analyse_sample(scenario, category, seed))

def run_files(names, fs, category):
    try:
        return json.dumps(analyse_files("/upload", json.loads(names), fs, "", category))
    except RecordingError as exc:
        return json.dumps({"failed": str(exc)})
    except (ValueError, ArithmeticError, MemoryError):
        return json.dumps({"failed": "Sinyal işlenemedi; dosya bozuk ya da alışılmadık olabilir."})
`;

let ready = null;
async function boot() {
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: PYODIDE });
  const code = await fetch("engine.zip");
  if (!code.ok) throw new Error("engine.zip " + code.status);
  await py.loadPackage(["numpy", "scipy", "pywavelets"]);
  py.unpackArchive(await code.arrayBuffer(), "zip", { extractDir: "/engine" });
  py.FS.mkdirTree("/upload");
  py.runPython('import sys; sys.path[:0] = ["/engine", "/wheels"]');
  py.runPython(PYTHON);
  return py;
}

const loaded = new Map();
function extra(py, key) {
  if (!loaded.has(key)) {
    const work = (async () => {
      const { packages, wheels } = EXTRA[key];
      const [files] = await Promise.all([
        Promise.all(wheels.map(async ([url, integrity]) => {
          const r = await fetch(url, { integrity });
          if (!r.ok) throw new Error("reader " + r.status);
          return r.arrayBuffer();
        })),
        py.loadPackage(packages),
      ]);
      files.forEach((f) => py.unpackArchive(f, "wheel", { extractDir: "/wheels" }));
      py.runPython("import importlib; importlib.invalidate_caches()");
    })();
    loaded.set(key, work);
    work.catch(() => loaded.delete(key));
  }
  return loaded.get(key);
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(() => handle(data));
};

async function handle(d) {
  let mounted = false, py;
  try {
    if (!ready) {
      postMessage({ id: d.id, stage: "engine" });
      ready = boot();
      ready.catch(() => { ready = null; });
    }
    py = await ready;
    const names = (d.files || []).map((f) => f.name);
    const key = needs(names);
    if (key) {
      if (!loaded.has(key)) postMessage({ id: d.id, stage: "readers" });
      await extra(py, key);
    }
    postMessage({ id: d.id, stage: "scan" });
    let json;
    if (d.type === "sample") {
      json = py.globals.get("run_sample")(d.scenario, d.category || "auto", d.seed ?? 7);
    } else {
      // Files are mounted, not copied: blocks are read only when needed.
      py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: d.files.map((f) => ({ name: f.name, data: f.file })) }, "/upload");
      mounted = true;
      json = py.globals.get("run_files")(JSON.stringify(names), d.fs, d.category);
    }
    const failed = JSON.parse(json).failed;
    postMessage(failed ? { id: d.id, error: failed } : { id: d.id, json });
  } catch (e) {
    postMessage({ id: d.id, error: String(e.message || e).trim().split("\n").pop().slice(0, 200) });
  } finally {
    if (mounted) py.FS.unmount("/upload");
  }
}
