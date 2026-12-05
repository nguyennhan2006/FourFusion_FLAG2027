r"""Push the level-B arms of ABL-01 (Experiment/ABL-01/arms.tsv) as Kaggle notebooks, one notebook per arm (27/11).

Each arm reruns notebook 20, 21 or 22 with env ABL=<json> (overrides constants of its config block) and ABL_TAG=<tag>
(outputs go to abl_<tag>/). Python + subprocess with list arguments, so the JSON never passes through a shell.

    python kaggle/clean_nb/push_abl.py --tags X00,X20 --accounts thanhthaoph,nammo0 [--smoke] [--dry]
    python kaggle/clean_nb/push_abl.py --prefix I --accounts a,b,c,...      # every I arm, 2 arms per account
Slugs: flag-2027-r01-abl-<tag> (smoke: -smoke, Kaggle CPU, SMOKE=1). Datasets: traindev + feats + hindi + hindifeats,
plus the adapt relay for arms that need it (column `needs`).
"""
import argparse, subprocess, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REL = "ngnnguynchn/flag2027-r01"
BASE = ["ngnnguynchn/flag2027-1354-traindev-p", f"{REL}-feats-p", f"{REL}-hindi-p", f"{REL}-hindifeats-p"]
PER_ACCOUNT = 2          # Kaggle: two GPU sessions per account


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", default="")
    p.add_argument("--prefix", default="")
    p.add_argument("--accounts", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--skip-adapt", action="store_true")   # no adapt dataset at all (only arms that do not read clipc5s / imagebind_c1)
    p.add_argument("--adapt-ds", default=f"{REL}-adapt-p")   # smoke before 04 is done: {REL}-adapt-smoke-p (raw CLIP stands in for clipc5s)
    p.add_argument("--arms", default=str(ROOT / "Experiment/ABL-01/arms.tsv"))   # another arm table, e.g. Experiment/ANINFO-01/arms.tsv
    p.add_argument("--slug-prefix", default="flag-2027-r01-abl-")
    p.add_argument("--urdufeats-ds", default=f"{REL}-urdufeats-p")   # smoke trước khi trích xong: một relay smoke
    p.add_argument("--suffix", default="")   # slug suffix for a re-push (failed runs are deleted, never reused)
    p.add_argument("--cpu", action="store_true")   # real run on Kaggle CPU (no --gpu); use when the GPU queue is stuck
    p.add_argument("--accelerator", default="")   # GPU machine shape passed to kapi push (default T4 x2); e.g. NvidiaTeslaP100 when the T4 queue is long
    p.add_argument("--extra-ds", default="")   # comma list of extra test-only datasets, e.g. EXTSF-01: sf-p,sffeats-p (appended to every arm)
    a = p.parse_args()
    arms = pd.read_csv(a.arms, sep="\t", dtype=str, keep_default_na=False)
    if a.tags:
        arms = arms[arms["tag"].isin(a.tags.split(","))]
    if a.prefix:
        arms = arms[arms["tag"].str.startswith(a.prefix)]
    accounts = [x for x in a.accounts.split(",") if x]
    slots = [acc for acc in accounts for _ in range(1 if a.smoke else PER_ACCOUNT)]
    if not a.smoke and len(arms) > len(slots):
        sys.exit(f"{len(arms)} arms, only {len(slots)} GPU slots ({PER_ACCOUNT} per account): give more accounts")
    for i, arm in enumerate(arms.itertuples(index=False)):
        acc = slots[i % len(slots)]
        datasets = BASE + ([a.adapt_ds] if "adapt" in arm.needs and not a.skip_adapt else [])
        if "urdu" in arm.needs.split(","):      # ISPA-FACTOR-01: giọng Urdu của người MAV v1 train + đặc trưng của chúng
            datasets += [f"{REL}-urdu-p", a.urdufeats_ds]
        datasets += [x for x in a.extra_ds.split(",") if x]
        slug = f"{a.slug_prefix}{arm.tag.lower()}{a.suffix}" + ("-smoke" if a.smoke else "")
        env = f"RUN=1;ABL={arm.abl};ABL_TAG={arm.tag}"
        assert ";" not in arm.abl
        cmd = [sys.executable, str(ROOT / "kaggle/kapi.py"), "push", str(ROOT / "kaggle/clean_nb" / arm.notebook),
               "--account", acc, "--slug", slug, "--datasets", ",".join(datasets), "--secret", "HF_TOKEN", "--env", env]
        cmd += ["--smoke", "SMOKE=1"] if a.smoke else (["--internet"] if a.cpu else ["--gpu", "--internet"])
        if a.accelerator and not a.smoke:
            cmd += ["--accelerator", a.accelerator]
        print(f"== {arm.tag} -> {acc}/{slug}  {arm.abl}", flush=True)
        if a.dry:
            continue
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "outdated" not in l]
        print("   ", lines[-1] if lines else f"(no output, code {r.returncode})", flush=True)


if __name__ == "__main__":
    main()
