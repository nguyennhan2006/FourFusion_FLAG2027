"""FUSERCTL-01: đóng gói luồng của 62 lượt công thức (đọc output r01 trên E:) cho bộ trộn đối chứng trên Kaggle.

    python Experiment/FUSERCTL-01/pack_arms.py [tag,tag,...]

Mỗi lượt: dựng bảng OOF / held-out như scripts/r01/dev_all_arms.py (notebook 32, `merged`), giữ các cột khác bảng gốc
(luồng của đầu được đổi), lưu float64 vào D:/FLAG2027_p2fuserctl_pack/arms_{oof,dev}.parquet với tên cột "<tag>|<cột>".
Kiểm K3 (README §5): H7s dựng lại từ bảng gói trùng cột `<tag>|H7s` của docs/he_thong/r01_dev tới 1e-9.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PACK = Path("D:/FLAG2027_p2fuserctl_pack")
RO = ROOT / "docs/he_thong/r01_dev"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    PACK.mkdir(exist_ok=True)
    A = load("dev_all_arms", ROOT / "scripts/r01/dev_all_arms.py")
    S = load("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
    S.ensure_root()
    ns = S.load_nb32()
    system, merged, base_folders = ns["system"], ns["merged"], ns["base_folders"]
    oof, dev, ALL, GROUPS = ns["oof"], ns["dev"], ns["ALL_STREAMS"], ns["GROUPS"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    print(f"notebook 32 xong ({time.time() - t0:.0f} s)", flush=True)
    RO_O = pd.read_parquet(RO / "oof_scores.parquet")
    RO_D = pd.read_parquet(RO / "dev_scores.parquet")
    # chỉ các lượt có trong r01_dev (62: 59 lượt của bài + ba gốc); IF4cU không thuộc bài
    tags = sys.argv[1].split(",") if len(sys.argv) > 1 else [t for t in A.ARMS if f"{t}|H7s" in RO_O.columns]
    fo_o, fo_d = PACK / "arms_oof.parquet", PACK / "arms_dev.parquet"
    O = pd.read_parquet(fo_o) if fo_o.exists() else pd.DataFrame({"key": oof["key"].to_numpy()})
    D = pd.read_parquet(fo_d) if fo_d.exists() else pd.DataFrame({"key": dev["key"].to_numpy()})
    meta = json.loads((PACK / "arms_meta.json").read_text(encoding="utf-8")) if (PACK / "arms_meta.json").exists() else {}
    num = [c for c in oof.columns if pd.api.types.is_numeric_dtype(oof[c]) and c not in ("label", "fold")]
    for tag in tags:
        if tag in meta:
            continue
        _, nb, ref, desc = A.ARMS[tag]
        head = A.HEAD[nb]
        # Một số lượt có hai output (bản ABL-01 và bản chạy lại kèm SpeakingFaces); r01_dev dựng trước khi có bản SF,
        # nên thử mọi thư mục (mới nhất trước) và lấy bản dựng lại đúng cột `<tag>|H7s` của r01_dev.
        if tag in ("I00", "L00", "X00"):
            cands = [base_folders[head]]
        else:
            cands = [h.parent for h in sorted(A.OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_dev.csv"), reverse=True)
                     if "smoke" not in h.parent.parent.name and (h.parent / f"streams_{head}_oof.csv").exists()]
        assert cands, tag
        for folder in cands:
            fo = dict(base_folders)
            fo[head] = folder
            o, d = merged(fo, "oof"), merged(fo, "dev")
            assert (o["key"].to_numpy() == oof["key"].to_numpy()).all() and (d["key"].to_numpy() == dev["key"].to_numpy()).all()
            r = system(o, d, H7S)["H7"]
            k3 = max(float(np.abs(r[0] - RO_O[f"{tag}|H7s"].to_numpy(float)).max()),
                     float(np.abs(r[1] - RO_D[f"{tag}|H7s"].to_numpy(float)).max()))
            if k3 <= 1e-9:
                break
            print(f"  {tag}: {folder.parent.name} lệch r01_dev {k3:.1e}, thử bản khác", flush=True)
        assert k3 <= 1e-9, (tag, k3)
        changed = [c for c in num if c in o.columns
                   and not np.array_equal(o[c].to_numpy(float), oof[c].to_numpy(float), equal_nan=True)]
        # dựng lại từ bảng gốc + cột đổi phải cho đúng H7s (cột không đổi lấy từ bảng gốc trên Kaggle)
        o2, d2 = oof.copy(), dev.copy()
        for c in changed:
            o2[c], d2[c] = o[c].to_numpy(float), d[c].to_numpy(float)
        r2 = system(o2, d2, H7S)["H7"]
        k3b = max(float(np.abs(r2[0] - r[0]).max()), float(np.abs(r2[1] - r[1]).max()))
        assert k3b <= 1e-9, (tag, k3b, changed)
        for c in changed:
            O[f"{tag}|{c}"], D[f"{tag}|{c}"] = o[c].to_numpy(float), d[c].to_numpy(float)
        meta[tag] = {"nb": nb, "head": head, "ref": ref, "desc": desc, "folder": str(folder), "changed": changed,
                     "k3": k3, "k3_rebuild": k3b}
        O.to_parquet(fo_o, index=False)
        D.to_parquet(fo_d, index=False)
        (PACK / "arms_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {tag} ({head}): {len(changed)} cột đổi {changed}; K3 {k3:.1e} / {k3b:.1e} ({time.time() - t0:.0f} s)",
              flush=True)
    print(f"xong {len(meta)} lượt ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
