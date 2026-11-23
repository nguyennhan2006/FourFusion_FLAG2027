"""Mode (c) for the second system, U′ (CodaBench submission 1048977, Evaluation 18.50): rebuild its zip byte for byte, member by
member, from the two stored per-pair score files. CPU, a few seconds, no network.

    python assembly/assemble_uprime.py                         # inputs from $FF_DATA/05_scores (each FF_DATA entry), else assembly/inputs/
    python assembly/assemble_uprime.py --inputs /path/to/05_scores --out /tmp/ff_uprime

  --inputs  folder holding f1s_eval.zip and rfs_eval.zip (default: <each FF_DATA entry>/05_scores, then assembly/inputs)
  --out     working folder (default: a new temporary folder); the rebuilt zip is <out>/submission_U_eval.zip
  --no-check-inputs  do not compare the two inputs with their recorded sha256

The two inputs (sha256 in configs/expected_sha256.json, keys f1s_eval and rfs_eval):
  f1s_eval.zip  stage e112f1sx (50_eval): F1s′ scores of the four Evaluation files, identity-classification family
                (the same file that the 13.54 chain reads)
  rfs_eval.zip  stage e163i_rfs (90_uprime): RFS scores of the four Evaluation files, pair-contrastive family

The step runs the scripts that ran on 12/11/2026 01:03 (byte copies in stages/90_uprime/a_uprime/tree/) in a copy of the original
layout: make_eval_zip.sh -> check_eval_zip.py (both inputs) -> XTEAM-03/run.py (sum of the two -logit scores, 1 : 1) ->
check_eval_zip.py (output). Then each member of the rebuilt zip is compared with the submitted zip (configs/expected_sha256.json,
key uprime_1048977). Exit code 0 and the line "OK: ..." when all four members match. The zip file itself is not byte-identical:
its entries hold the build time. This is the same step as stage a_uprime of the runner (FF_TARGET=a_uprime, FF_MODE=assemble)."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TREE_SRC = REPO / "stages/90_uprime/a_uprime/tree"
EXP = json.loads((REPO / "configs/expected_sha256.json").read_text(encoding="utf-8"))
INPUTS = {"f1s_eval.zip": EXP["f1s_eval"]["zip"], "rfs_eval.zip": EXP["rfs_eval"]["zip"]}
TARGET = EXP["uprime_1048977"]
CNT = ("no_gender/sub_score_v4_English_heard.txt=392,no_gender/sub_score_v4_Bangla_unheard.txt=802,"
       "gender/sub_score_v4_English_heard.txt=416,gender/sub_score_v4_Bangla_unheard.txt=716")      # kaggle/evalrun_chain.sh line 16
EO = "Experiment/EVALPATH-U/eval_out"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_bash():
    """FF_BASH, else (Windows) Git Bash, else 'bash'. On Windows the 'bash' on PATH is often the WSL launcher, which cannot run
    the script in this folder."""
    if os.environ.get("FF_BASH"):
        return os.environ["FF_BASH"]
    if os.name == "nt":
        git = shutil.which("git")                                               # <Git>/cmd/git.exe or <Git>/mingw64/bin/git.exe
        cands = ([q / "bin/bash.exe" for q in Path(git).resolve().parents] if git else []) + [Path(r"C:/Program Files/Git/bin/bash.exe")]
        hit = next((c for c in cands if c.is_file()), None)
        if hit:
            return str(hit)
    return "bash"


def find_inputs(arg):
    roots = [Path(arg)] if arg else [Path(r) / "05_scores" for r in os.environ.get("FF_DATA", "").split(os.pathsep) if r] + [HERE / "inputs"]
    found = {}
    for flat in INPUTS:
        hit = next((r / flat for r in roots if (r / flat).is_file()), None)
        if hit is None:
            sys.exit(f"{flat}: not found in {[str(r) for r in roots]}")
        found[flat] = hit
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-check-inputs", action="store_true")
    a = ap.parse_args()
    src = find_inputs(a.inputs)
    rep = {"target": "CodaBench submission 1048977 (U′ = F1s′ + RFS, Evaluation 18.50)", "inputs": {}}
    for flat, p in src.items():
        h = sha256(p)
        rep["inputs"][flat] = {"path": str(p), "sha256": h, "recorded": h == INPUTS[flat]}
        print(f"  {flat:14s} {h[:16]} {'= recorded' if h == INPUTS[flat] else 'DIFFERS from the recorded sha256'}  <- {p}", flush=True)
        if not a.no_check_inputs and h != INPUTS[flat]:
            sys.exit(f"{flat}: sha256 {h} != recorded {INPUTS[flat]} (use --no-check-inputs to go on)")
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="ff_uprime_"))
    tree = out / "tree"
    shutil.rmtree(tree, ignore_errors=True)
    shutil.copytree(TREE_SRC, tree)
    for k, v in json.loads((REPO / "stages/90_uprime/a_uprime/stage.json").read_text(encoding="utf-8"))["tree_sha256"].items():
        assert sha256(tree / k.removeprefix("tree/")) == v, f"{k}: not the byte copy recorded in stage.json"
    (tree / EO).mkdir(parents=True, exist_ok=True)
    for flat, p in src.items():
        shutil.copyfile(p, tree / EO / flat)
    env = {k: v for k, v in os.environ.items() if k != "XT_W"}                 # 1 : 1 sum, as on 12/11
    env.update(PATH=os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", ""), PYTHONIOENCODING="utf-8")
    cmd = [find_bash(), "Experiment/EVALPATH-U/make_eval_zip.sh", f"{EO}/f1s_eval.zip", f"{EO}/rfs_eval.zip", f"{EO}/submission_U_eval.zip", "eval", "--counts", CNT]
    print("  $", " ".join(cmd), flush=True)
    log = out / "make_eval_zip.log"          # a real file, not a pipe: the script runs `tee /dev/stderr`, which Git Bash on Windows
    with open(log, "wb") as f:               # cannot open when stderr is a pipe of a non-MSYS parent
        r = subprocess.run(cmd, cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT)
    print("\n".join("    " + l for l in log.read_text(encoding="utf-8", errors="replace").splitlines()), flush=True)
    if r.returncode != 0:
        sys.exit(f"make_eval_zip.sh failed with code {r.returncode}")
    z = tree / EO / "submission_U_eval.zip"
    shutil.copy2(z, out / "submission_U_eval.zip")
    with zipfile.ZipFile(z) as zz:
        got = {n: hashlib.sha256(zz.read(n)).hexdigest() for n in zz.namelist()}
    same = {n: got.get(n) == h for n, h in TARGET["members"].items()}
    rep.update(out=str(out / "submission_U_eval.zip"), zip_sha256=sha256(z), members_equal=same,
               member_order_equal=list(got) == TARGET["member_order"])
    (out / "assembly_uprime_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for n, ok in same.items():
        print(f"  {n:44s} {'equal' if ok else 'DIFFERENT'}", flush=True)
    if all(same.values()) and sorted(got) == sorted(TARGET["members"]):
        print(f"OK: the four members of {out / 'submission_U_eval.zip'} equal submission 1048977 (U′, Evaluation 18.50)", flush=True)
        return 0
    print("FAIL: members differ from submission 1048977", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
