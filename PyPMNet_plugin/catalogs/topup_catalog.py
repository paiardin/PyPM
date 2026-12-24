"""Top every molecule of a catalogue up to N conformers, with a per-molecule timeout.

    python3.10 catalogs/topup_catalog.py SRC_DIR OUT_DIR [--conformers 50] [--timeout 240]

Same call the GUI makes (`prepare_database_3d`, keep-and-top-up mode: the supplier's
conformer stays first, the missing ones are ETKDGv3+MMFF with the fixed seed), one file
at a time in sorted order, so the output names are the ones a single batch run would give.
A worker process does the embedding; when a molecule gives no answer within `--timeout`
seconds the worker is killed and the molecule is written in keep mode (its supplier
conformer only). ETKDG never returns on some macrocycles (e-Drug3D: ivermectin, rifampin),
which froze a plain batch run for an hour. Restartable: files already in OUT_DIR are
skipped. A report goes to OUT_DIR + "_report.json".

The result is a prepared library; `catalogs.py build --per-file` turns it into a
catalogue folder (see catalogs/README.md).
"""
import sys, os, json, time, glob, subprocess, threading, queue, shutil, argparse

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

WORKER = r'''
import sys, json
sys.path.insert(0, %r)
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
from pmnet.scoring.prepare_ligands import prepare_database_3d
out, n = sys.argv[1], int(sys.argv[2])
for line in sys.stdin:
    mode, path = line.rstrip("\n").split("\t", 1)
    try:
        r = prepare_database_3d(path, out, num_conformers=n, regenerate_all=False,
                                uniform_conformers=(mode == "TOPUP"))
        print("##", json.dumps({"path": path, "mode": mode, "converted": r[1], "failed": r[2],
                                "notes": r.notes, "stereo_expanded": r.stereo_expanded}), flush=True)
    except Exception as e:
        print("##", json.dumps({"path": path, "mode": mode, "error": repr(e)}), flush=True)
''' % (os.path.join(PLUGIN, "src"),)


class Worker:
    def __init__(self, out, n):
        self.p = subprocess.Popen([PY, "-I", "-c", WORKER, out, str(n)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            if line.startswith("## "):
                self.q.put(json.loads(line[3:]))
        self.q.put(None)

    def run(self, mode, path, timeout):
        self.p.stdin.write(f"{mode}\t{path}\n")
        self.p.stdin.flush()
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return "TIMEOUT"

    def kill(self):
        self.p.kill()
        self.p.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--conformers", type=int, default=50)
    ap.add_argument("--timeout", type=float, default=240)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    def clean_parts():
        for f in glob.glob(os.path.join(out, "*.part")):
            os.remove(f)

    done = {os.path.basename(f) for f in glob.glob(os.path.join(out, "*.sdf"))}
    files = sorted(glob.glob(os.path.join(a.src, "*.sdf")))
    todo = [f for f in files if os.path.basename(f) not in done]
    print(f"{len(done)} already prepared, {len(todo)} to go", flush=True)
    report = {"timed_out": [], "errors": [], "failed": [], "notes": [], "stereo_expanded": 0, "converted": 0}
    t0 = time.perf_counter()
    w = Worker(out, a.conformers)
    for i, f in enumerate(todo, 1):
        name = os.path.basename(f)
        r = w.run("TOPUP", f, a.timeout)
        if r == "TIMEOUT" or r is None:
            print(f"[{time.perf_counter()-t0:6.0f} s] TIMEOUT on {name}: keeping the supplier conformer only", flush=True)
            w.kill(); clean_parts(); w = Worker(out, a.conformers)
            r2 = w.run("KEEP", f, 60)
            if r2 == "TIMEOUT" or r2 is None or "error" in r2:
                w.kill(); clean_parts(); w = Worker(out, a.conformers)
                shutil.copy(f, os.path.join(out, name))
                report["timed_out"].append([name, "copied verbatim"])
            else:
                report["timed_out"].append([name, "kept as supplied (keep mode)"])
                report["converted"] += r2["converted"]
            continue
        if "error" in r:
            report["errors"].append([name, r["error"]])
            continue
        report["converted"] += r["converted"]
        report["failed"] += r["failed"]
        report["stereo_expanded"] += r["stereo_expanded"]
        report["notes"] += [n for n in r["notes"] if "topped up from" not in n]
        if i % 50 == 0 or i == len(todo):
            print(f"[{time.perf_counter()-t0:6.0f} s] {i}/{len(todo)}", flush=True)
    w.kill()
    with open(out + "_report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print("DONE in %.0f s; timed out: %d, errors: %d, failed: %d" % (
        time.perf_counter() - t0, len(report["timed_out"]), len(report["errors"]), len(report["failed"])), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
