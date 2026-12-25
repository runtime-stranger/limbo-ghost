/* Runs the project's own Python analysis inside the browser (Pyodide), so the
   published site needs no server and a recording never leaves the computer.
   engine.zip is produced by scripts/build_site.py from src/limbo_ghost. */
"use strict";
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const PYTHON = `
import json
from limbo_ghost.backend.report import analyse_recording, analyse_sample
from limbo_ghost.data.recording import RecordingError, open_recording

def run_sample(scenario):
    return json.dumps(analyse_sample(scenario))

def run_file(name, fs, category):
    try:
        with open("/upload/data", "rb") as f:
            return json.dumps(analyse_recording(open_recording(f, name, fs), name, "", category))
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
  py.runPython('import sys; sys.path.insert(0, "/engine")');
  py.runPython(PYTHON);
  return py;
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
    postMessage({ id: d.id, stage: "scan" });
    let json;
    if (d.type === "sample") {
      json = py.globals.get("run_sample")(d.scenario);
    } else {
      // The file is mounted, not copied: blocks are read only when needed.
      py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: [{ name: "data", data: d.file }] }, "/upload");
      mounted = true;
      json = py.globals.get("run_file")(d.name, d.fs, d.category);
    }
    const failed = JSON.parse(json).failed;
    postMessage(failed ? { id: d.id, error: failed } : { id: d.id, json });
  } catch (e) {
    postMessage({ id: d.id, error: String(e.message || e).trim().split("\n").pop().slice(0, 200) });
  } finally {
    if (mounted) py.FS.unmount("/upload");
  }
}
