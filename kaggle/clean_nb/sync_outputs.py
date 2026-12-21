r"""Keep one local folder with the output of every finished REPRO-01 / ABL-01 Kaggle notebook (27/11).

    python kaggle/clean_nb/sync_outputs.py            # download outputs of COMPLETE runs not yet saved, then rewrite INDEX
    python kaggle/clean_nb/sync_outputs.py --dry      # only list status

Store: E:/FLAG2027_r01_outputs/<owner>__<slug>/ (one folder per notebook, `.done` when the download finished; relay.py
uses the same folders as its download cache, so nothing is downloaded twice). Runs are read from kaggle/kapi_runs.jsonl
(every push of a `flag-2027-r01-*` kernel, smoke runs included: their logs show the smoke passed). INDEX.csv / INDEX.md:
kernel, kind (real / smoke), status, files, size, downloaded at. Runs that ERROR are listed with status only.
"""
import json, re, shutil, subprocess, sys, time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle"))
import kapi                      # noqa: E402  (cli / owner: kaggle CLI as the notebook's owner, token never printed)
STORE = Path("E:/FLAG2027_r01_outputs")
KAPI = ROOT / "kaggle" / "kapi.py"


def status(kernel):
    r = subprocess.run([sys.executable, str(KAPI), "status", kernel], capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = [l for l in (r.stdout + r.stderr).splitlines() if "status" in l]
    return line[-1].split("KernelWorkerStatus.")[-1].strip(' "').lower() if line else "đã xoá (slug cũ)"


MARKER = re.compile(r'print\(\s*f?"(\[cell\][^"]*)"')
NOISE = ("[NbConvertApp]", "Debugger warning", "frozen_modules", "PYDEVD_DISABLE_FILE_VALIDATION", "Debugging will proceed", "_validate(nbdict", "nbconvert/filters", "re.sub(r'_'", "MissingIDFieldWarning", "mistune.py", "validator.py")


def executed_notebook(folder, kernel):
    """Source of the run (`kernels pull`) + its log split at the `[cell] ...` line every code cell prints first
    -> <slug>.ipynb with the stdout / stderr of each cell, readable like the notebook on Kaggle (figures stay as files)."""
    slug = kernel.split("/")[1]
    target = folder / f"{slug}.ipynb"
    log_path = folder / f"{slug}.log"
    if target.exists() or not log_path.exists():
        return target.exists()
    src_dir = folder / ".source"
    rc, _ = kapi.cli(kapi.owner(kernel), ["kernels", "pull", kernel, "-p", str(src_dir)], timeout=240)
    sources = list(src_dir.glob("*.ipynb"))
    if rc != 0 or not sources:
        return False
    nb = json.load(open(sources[0], encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    markers = [(MARKER.search("".join(c["source"])) or [None, None])[1] for c in code]
    for c in code:
        c["outputs"], c["execution_count"] = [], None
    current, nxt = 0, 0
    for entry in json.load(open(log_path, encoding="utf-8")):
        for line in entry["data"].splitlines(keepends=True):
            if any(n in line for n in NOISE):
                continue
            for j in range(nxt, len(code)):          # the next cell whose marker starts this line
                if markers[j] and line.startswith(markers[j]):
                    current, nxt = j, j + 1
                    break
            outs = code[current]["outputs"]
            if outs and outs[-1]["name"] == entry["stream_name"]:
                outs[-1]["text"].append(line)
            else:
                outs.append({"output_type": "stream", "name": entry["stream_name"], "text": [line]})
    for i, c in enumerate(code[:nxt], 1):
        c["execution_count"] = i
    json.dump(nb, open(target, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.rmtree(src_dir, ignore_errors=True)
    return True


def main():
    STORE.mkdir(parents=True, exist_ok=True)
    log = [json.loads(l) for l in open(ROOT / "kaggle/kapi_runs.jsonl", encoding="utf-8") if "flag-2027-r01-" in l or "flag-2027-idearepro-" in l]
    kernels = {}
    for e in log:
        if e.get("ok"):
            kernels[e["kernel"]] = {"kind": "smoke" if (e.get("smoke") or e["kernel"].endswith("-smoke")) else "real",
                                    "pushed": e["time"], "source": e["source"]}
    rows = []
    for k, info in sorted(kernels.items()):
        d = STORE / k.replace("/", "__")
        st = "complete" if (d / ".done").exists() else status(k)
        if st == "complete" and not (d / ".done").exists() and "--dry" not in sys.argv:
            print(f"tải {k}", flush=True)
            r = subprocess.run([sys.executable, str(KAPI), "output", k, "--dest", str(d)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            if r.returncode == 0:
                (d / ".done").write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
            else:
                st = "download failed"
        has_nb = executed_notebook(d, k) if (d / ".done").exists() and "--dry" not in sys.argv else (d / f"{k.split('/')[1]}.ipynb").exists()
        files = [f for f in d.rglob("*") if f.is_file() and f.name != ".done"] if d.exists() else []
        rows.append({"kernel": k, "kind": info["kind"], "source": Path(info["source"]).name, "pushed": info["pushed"], "status": st,
                     "notebook": f"{k.split('/')[1]}.ipynb" if has_nb else "",
                     "files": len(files), "MB": round(sum(f.stat().st_size for f in files) / 1e6, 1),
                     "downloaded": (d / ".done").read_text(encoding="utf-8") if (d / ".done").exists() else ""})
    index = pd.DataFrame(rows)
    index.to_csv(STORE / "INDEX.csv", index=False)
    (STORE / "INDEX.md").write_text(index.to_markdown(index=False), encoding="utf-8")
    print(index.groupby(["kind", "status"]).size().to_string())
    print(f"đã lưu: {int((index['downloaded'] != '').sum())} notebook, {index['MB'].sum() / 1e3:.2f} GB -> {STORE}")


if __name__ == "__main__":
    main()
