r"""Relay the outputs of REPRO-01 notebooks that ran on several Kaggle accounts into ONE private dataset shared with the
group, so the next notebooks (on any group account) can read them (26/11).

Why: a private notebook's output is not visible to other accounts, and the kernel API cannot share notebooks with a group.
So the feature notebooks (one per encoder, spread over the group accounts) are gathered here:
    1. download each notebook's output      (kapi.py output, as the notebook's owner)
    2. merge: folders holding `*_index.csv` + one `.npy` that come in several parts (SHARD / NSHARD) are concatenated
       row-wise (duplicate relpath dropped); other files are copied once (same name + different content -> error)
    3. zip the merged folder (stored, zip64; Kaggle unpacks archives)
    4. create the dataset (or a new version) on ngnnguynchn, private, then share it with group chonnhan-acc as reader

usage:
    python kaggle/clean_nb/relay.py STAGE --kernels owner/slug [owner/slug ...] (--create SLUG | --version SLUG)
                                    [--work E:/FLAG2027_r01_relay] [--dry]
Downloads are kept under E:/FLAG2027_r01_outputs/<owner>__<slug>/ (--outputs; shared with sync_outputs.py; a finished download is not repeated). Work dir on E: (NTFS: hard links; D: is
exFAT). Temporary files of kapi.py also go there, not to C:.
"""
import argparse, filecmp, os, shutil, subprocess, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KAPI = ROOT / "kaggle" / "kapi.py"
SHARE = ROOT / "kaggle" / "kapi_group_share.py"
OWNER, GROUP = "ngnnguynchn", "chonnhan-acc"
SKIP_SUFFIX = {".log", ".ipynb"}
SKIP_DIRS = {"cache", ".cache", "__pycache__", "hf", "huggingface", "torch", "checkpoints_tmp"}


def run(cmd, env=None):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], env=env, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {cmd[:3]}")


def download(kernels, raw, env):
    dirs = []
    for ref in kernels:
        d = raw / ref.replace("/", "__")
        if not (d / ".done").exists():
            shutil.rmtree(d, ignore_errors=True)
            run([sys.executable, KAPI, "output", ref, "--dest", d], env)
            (d / ".done").write_text("ok", encoding="utf-8")
        dirs.append(d)
    return dirs


def wanted(path, top):
    rel = path.relative_to(top)
    return path.suffix not in SKIP_SUFFIX and not any(p in SKIP_DIRS for p in rel.parts[:-1]) and path.name != ".done"


def merge(dirs, out):
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    groups = {}                                  # folder name -> [folder in each download]
    for d in dirs:
        for f in sorted(p for p in d.rglob("*") if p.is_file() and wanted(p, d)):
            if f.name.endswith("_index.csv"):
                groups.setdefault(f.parent.name, []).append(f.parent)
    in_groups = {p for folders in groups.values() for p in folders}
    report = []
    for name, folders in sorted(groups.items()):
        target = out / name
        target.mkdir()
        if len(folders) == 1:
            for f in folders[0].iterdir():
                if f.is_file():
                    os.link(f, target / f.name)
            report.append((name, 1))
            continue
        index_name = next(folders[0].glob("*_index.csv")).name
        npys = [list(f.glob("*.npy")) for f in folders]
        assert all(len(n) == 1 and n[0].name == npys[0][0].name for n in npys), f"{name}: parts differ"
        index = pd.concat([pd.read_csv(f / index_name) for f in folders], ignore_index=True)
        matrix = np.concatenate([np.load(n[0]) for n in npys])
        keep = ~index["relpath"].duplicated().to_numpy()
        index[keep].to_csv(target / index_name, index=False)
        np.save(target / npys[0][0].name, matrix[keep])
        report.append((name, len(folders)))
    for d in dirs:                               # loose files (trials, scores, streams, weights, manifests)
        for f in sorted(p for p in d.rglob("*") if p.is_file() and wanted(p, d) and p.parent not in in_groups):
            dst = out / f.relative_to(d)
            if dst.exists():
                if filecmp.cmp(f, dst, shallow=False):
                    continue
                if f.name.startswith("manifest_"):
                    dst = dst.with_name(f"{dst.stem}__{d.name}{dst.suffix}")
                else:
                    sys.exit(f"conflict: {f.relative_to(d)} differs between downloads")
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(f, dst)
    for name, parts in report:
        folder = out / name
        index = pd.read_csv(next(folder.glob("*_index.csv")))
        npy = list(folder.glob("*.npy"))
        shape = np.load(npy[0], mmap_mode="r").shape if npy else None
        print(f"  {name}: {parts} part(s), {len(index)} rows, matrix {shape}")
    print("  loose files:", sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.parent == out))


def make_zip(src, zip_path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in sorted(p for p in src.rglob("*") if p.is_file()):
            z.write(f, Path(src.name) / f.relative_to(src))
    print(f"  zip {zip_path} {zip_path.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage")
    p.add_argument("--kernels", nargs="+", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--create")
    g.add_argument("--version")
    p.add_argument("--work", default="E:/FLAG2027_r01_relay")
    p.add_argument("--outputs", default="E:/FLAG2027_r01_outputs")   # nơi tải output notebook (dùng chung với sync_outputs.py)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    work = Path(a.work) / a.stage
    tmp = Path(a.work) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp), PYTHONIOENCODING="utf-8")
    dirs = download(a.kernels, Path(a.outputs), env)      # kho chung: E:/FLAG2027_r01_outputs/<owner>__<slug>/ (sync_outputs.py)
    merge(dirs, work / "merged" / a.stage)
    zip_path = work / "upload" / f"{a.stage}.zip"
    make_zip(work / "merged" / a.stage, zip_path)
    if a.dry:
        sys.exit(0)
    slug = a.create or a.version
    if a.create:
        run([sys.executable, KAPI, "dscreate", zip_path, "--account", OWNER, "--slug", slug, "--title", slug, "--timeout", "14400"], env)
    else:
        run([sys.executable, KAPI, "dsversion", zip_path, "--account", OWNER, "--slug", slug, "--message", f"relay {a.stage}"], env)
    run([sys.executable, SHARE, f"{OWNER}/{slug}", GROUP, "--apply"], env)
