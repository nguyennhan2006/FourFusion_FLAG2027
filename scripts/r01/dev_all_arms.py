"""Bảng điểm dev REPRO (28 người giữ ra: 14 v4, 14 MAV v1 nói cả English và Urdu) của mọi nhánh r01 ở mức hệ H7s.

    python scripts/r01/dev_all_arms.py        # máy, khoảng 10 phút lần đầu; chạy lại chỉ chấm nhánh mới

Viết 29/11 theo yêu cầu người dùng "bản so sánh điểm trên tập dev của toàn bộ mọi phương án". Đây là bảng MÔ TẢ:
luật của các thí nghiệm (ABL-01, ANINFO-01, CLOOB-01, ISPA-FACTOR-01) đọc trên ô OOF, không trên dev; dev chỉ 28 người.

Cách dựng: như ISPA-FACTOR-01/score.py (cell 1–2 notebook 32). Gốc là đối chứng ABL-01 (relay abl: I00, L00, X00);
mỗi nhánh thay đúng bảng luồng của đầu học đó (21 → `ca`, 20 → `rfx`, 22 → `f1`), rồi dựng H7s (H7 bỏ nhóm ImageBind).
Bootstrap theo người mặt của dev (1000 lần, cùng bộ rút cho mọi nhánh) cho hiệu nhánh − tham chiếu.
Ra docs/he_thong/r01_dev/: dev_all.csv, dev_all.json, dev_scores.parquet (điểm từng cặp, làm bộ đệm).
"""
import importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "docs/he_thong/r01_dev"
OUTPUTS = Path("E:/FLAG2027_r01_outputs")
SUMMARY40 = OUTPUTS / "<account>__flag-2027-r01-40-bang/summary_table.csv"
HEAD = {"21": "ca", "20": "rfx", "22": "f1"}

# tag: (dòng thí nghiệm, notebook, tham chiếu, mô tả)
ARMS = {
    "I00": ("ABL-01 · CA", "21", None, "đối chứng CA, seed 0–4"),
    "I01": ("ABL-01 · CA", "21", "I00", "đối chứng, seed 5–9 (sàn seed)"),
    "I10": ("ABL-01 · CA", "21", "I00", "W_CON = 0 (bỏ tương phản chéo phía)"),
    "I11": ("ABL-01 · CA", "21", "I00", "W_PROTO = 0 (bỏ kéo trung bình mặt về giọng)"),
    "I12": ("ABL-01 · CA", "21", "I00", "W_SAME_GENDER = 0 (bỏ tương phản trong giới)"),
    "I13": ("ABL-01 · CA", "21", "I00", "lô ngẫu nhiên, không cân giới"),
    "I14": ("ABL-01 · CA", "21", "I00", "nhiệt độ cố định 0.1"),
    "I15": ("ABL-01 · CA", "21", "I00", "biên AAM = 0"),
    "I16": ("ABL-01 · CA", "21", "I00", "bỏ nguyên mẫu danh tính (W_AAM 0, W_CON 1)"),
    "I20": ("ABL-01 · CA", "21", "I00", "không người phụ"),
    "I21": ("ABL-01 · CA", "21", "I00", "người phụ chỉ VoxCeleb2"),
    "I22": ("ABL-01 · CA", "21", "I00", "người phụ chỉ VoxBlink"),
    "I23": ("ABL-01 · CA", "21", "I00", "32 danh tính phụ mỗi bước (thay 128)"),
    "I30": ("ABL-01 · CA", "21", "I00", "bỏ khối mặt farl16"),
    "I31": ("ABL-01 · CA", "21", "I00", "clipc5s thay bằng clip gốc"),
    "I32": ("ABL-01 · CA", "21", "I00", "bỏ sam100p + sam100f"),
    "I33": ("ABL-01 · CA", "21", "I00", "bỏ rn293 + ecapa1024"),
    "I40": ("ABL-01 · CA", "21", "I00", "bỏ giới hạn hàng mỗi người MAV"),
    "I41": ("ABL-01 · CA", "21", "I00", "dropout 0"),
    "L00": ("ABL-01 · RFX", "20", None, "đối chứng RFX, seed 1–3"),
    "L01": ("ABL-01 · RFX", "20", "L00", "đối chứng, seed 4–6 (sàn seed)"),
    "L10": ("ABL-01 · RFX", "20", "L00", "bỏ khối mặt clip"),
    "L11": ("ABL-01 · RFX", "20", "L00", "bỏ khối mặt imagebind"),
    "L12": ("ABL-01 · RFX", "20", "L00", "bỏ khối mặt clipc5s"),
    "L20": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng sam"),
    "L21": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng r221"),
    "L22": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng ecapa_btc"),
    "L23": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng whisper"),
    "L24": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng rn293"),
    "L25": ("ABL-01 · RFX", "20", "L00", "bỏ khối giọng ecapa1024"),
    "L26": ("ABL-01 · RFX", "20", "L00", "bỏ rn293 + ecapa1024"),
    "L27": ("ABL-01 · RFX", "20", "L00", "về công thức RFS (bỏ clipc5s, rn293, ecapa1024)"),
    "L30": ("ABL-01 · RFX", "20", "L00", "không người phụ (196 người có nhãn)"),
    "L31": ("ABL-01 · RFX", "20", "L00", "người phụ chỉ VoxCeleb2"),
    "L32": ("ABL-01 · RFX", "20", "L00", "người phụ chỉ VoxBlink"),
    "L33": ("ABL-01 · RFX", "20", "L00", "10 % người phụ"),
    "L34": ("ABL-01 · RFX", "20", "L00", "30 % người phụ"),
    "L40": ("ABL-01 · RFX", "20", "L00", "bỏ số hạng cùng giới v4"),
    "L41": ("ABL-01 · RFX", "20", "L00", "128 người mỗi bước (thay 512)"),
    "L42": ("ABL-01 · RFX", "20", "L00", "dropout mặt 0.5 (thay 0.8)"),
    "L43": ("ABL-01 · RFX", "20", "L00", "τ 0.1 (thay 0.05)"),
    "X00": ("ABL-01 · T3", "22", None, "đối chứng XALL / T3"),
    "X20": ("ABL-01 · T3", "22", "X00", "T3 không VoxCeleb2"),
    "X21": ("ABL-01 · T3", "22", "X00", "T3 mặt chỉ FaRL"),
    "X22": ("ABL-01 · T3", "22", "X00", "T3 mặt chỉ CLIP-L"),
    "X23": ("ABL-01 · T3", "22", "X00", "T3 giọng chỉ sam100p"),
    "A10": ("ANINFO-01", "20", "L00", "AnInfoNCE, λ trung bình 1, seed 1–3"),
    "A11": ("ANINFO-01", "20", "L00", "AnInfoNCE, λ tự do"),
    "A12": ("ANINFO-01", "20", "L01", "như A10, seed 4–6 (bản lặp)"),
    "C10": ("CLOOB-01", "20", "L00", "InfoLOOB"),
    "C11": ("CLOOB-01", "20", "L00", "CLOOB"),
    "C12": ("CLOOB-01", "20", "L00", "NCE + CLOOB"),
    "IF0f": ("ISPA-FACTOR-01", "21", "I00", "kiểm nối dây 21 (5 seed, như I00)"),
    "IF0": ("ISPA-FACTOR-01", "21", "IF0f", "bỏ người phụ trùng người có nhãn (gốc của Q1, Q2, Q4)"),
    "IF2": ("ISPA-FACTOR-01", "21", "IF0", "Q1: hạ tỉ trọng người có nhãn trong lô"),
    "IF1": ("ISPA-FACTOR-01", "21", "IF0", "Q2: đổi khối encoder sang khối của LPCA"),
    "IF4a": ("ISPA-FACTOR-01", "21", "IF0", "Q4: thêm giọng Urdu của người train v1"),
    "IF4cU": ("ISPA-FACTOR-01", "21", "IF0", "Q4 đối chứng: lặp tiếng Anh v1"),
    "IF4b": ("ISPA-FACTOR-01", "21", "IF0", "Q4': thêm giọng Hindi của người train v2"),
    "IF4cH": ("ISPA-FACTOR-01", "21", "IF0", "Q4' đối chứng: lặp tiếng Anh v2"),
    "L0f": ("ISPA-FACTOR-01", "20", "L00", "kiểm nối dây 20"),
    "L0x": ("ISPA-FACTOR-01", "20", "L00", "bỏ người phụ trùng (20, gốc của Q3)"),
    "IF3": ("ISPA-FACTOR-01", "20", "L0x", "Q3: LPCA có lô người có nhãn"),
}
COLS = ["ng/En", "g/En", "ng/Ur", "g/Ur", "VAL4", "ng/En-MAV", "g/En-MAV"]
MAV4 = [("en_ext", "ng"), ("en_ext", "g"), ("hi_ext", "ng"), ("hi_ext", "g")]
OOF4 = [("v4_en", "ng"), ("v4_en", "g"), ("en_ext", "ng"), ("en_ext", "g")]


def load_score_module():
    spec = importlib.util.spec_from_file_location("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_folder(tag, head):
    hits = [h.parent for h in sorted(OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_dev.csv"))
            if "smoke" not in h.parent.parent.name and "-r01-sf-" not in h.parent.parent.name   # 13/12: bỏ lượt chạy lại SF
            and (h.parent / f"streams_{head}_oof.csv").exists()]
    if len(hits) > 1:
        print(f"  {tag}: nhiều output {[h.parent.name for h in hits]}, lấy bản cuối", flush=True)
    return hits[-1] if hits else None


def main():
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    S = load_score_module()
    S.ensure_root()
    ns = S.load_nb32()
    system, merged, base_folders = ns["system"], ns["merged"], ns["base_folders"]
    ALL, GROUPS, dev, oof = ns["ALL_STREAMS"], ns["GROUPS"], ns["dev"], ns["oof"]
    dev_table, eer, boot = ns["dev_table"], ns["compute_eer"], ns["boot_dev"]
    H7S = [s for s in ALL if s not in GROUPS["ImageBind"]]
    print(f"notebook 32 cell 1–2 xong ({time.time() - t0:.0f} s); dev {len(dev)} cặp, "
          f"{dev['face_person'].nunique()} người mặt; H7s = {H7S}", flush=True)

    cache = OUTDIR / "dev_scores.parquet"
    D = pd.read_parquet(cache) if cache.exists() else dev[["key", "cell", "protocol", "label", "face_person"]].copy()
    assert (D["key"].to_numpy() == dev["key"].to_numpy()).all()
    ocache = OUTDIR / "oof_scores.parquet"
    O = pd.read_parquet(ocache) if ocache.exists() else oof[["key", "cell", "protocol", "label"]].copy()

    folders = {}
    for tag, (_, nb, _, _) in ARMS.items():
        head = HEAD[nb]
        folder = base_folders[head] if tag in ("I00", "L00", "X00") else arm_folder(tag, head)
        if folder is None:
            print(f"  {tag}: chưa có output", flush=True)
            continue
        folders[tag] = str(folder)
        if f"{tag}|H7s" in D.columns:
            continue
        fo = dict(base_folders)
        fo[head] = folder
        o, d = merged(fo, "oof"), merged(fo, "dev")
        assert (d["key"].to_numpy() == dev["key"].to_numpy()).all(), f"{tag}: thứ tự cặp dev khác gốc"
        assert (o["key"].to_numpy() == oof["key"].to_numpy()).all(), f"{tag}: thứ tự cặp OOF khác gốc"
        r = system(o, d, H7S)["H7"]
        O[f"{tag}|H7s"], D[f"{tag}|H7s"] = r[0], r[1]
        if head in ("ca", "rfx"):
            D[f"{tag}|alone"] = d["ca" if head == "ca" else "lpca"].to_numpy()
        if tag == "I00":    # mốc nối với bảng tổng hợp notebook 40 (H7 đủ luồng, có ImageBind)
            D["I00|H7"] = system(o, d, ALL)["H7"][1]
        D.to_parquet(cache, index=False)
        O.to_parquet(ocache, index=False)
        print(f"  {tag}: xong ({time.time() - t0:.0f} s)", flush=True)

    def oof_measure(col, cells):
        return float(np.mean([eer(O.loc[(O["cell"] == c) & (O["protocol"] == p), col].to_numpy(),
                                  O.loc[(O["cell"] == c) & (O["protocol"] == p), "label"].to_numpy()) for c, p in cells]))

    groups = {name: ((D["protocol"] == p) & D["cell"].isin(cells)).to_numpy() for name, (p, cells) in ns["DEV_COLUMNS"].items()}
    lab = D["label"].to_numpy(float)

    def cum_table(score):
        # EER cùng cách tính với bootstrap (Boot.eers, score.py eer_w): xếp theo điểm, cumsum, điểm |FNR − FPR| nhỏ nhất.
        # roc_curve (dev_table của notebook 32) gộp điểm bằng nhau nên lệch tới 0.9 ở ô Urdu 560 cặp; dùng một cách cho cả
        # ước lượng điểm lẫn CI để Δ nằm trong CI của chính nó.
        row = {}
        for name, m in groups.items():
            y = lab[m][np.argsort(-score[m], kind="mergesort")]
            tp, fp = np.cumsum(y) / y.sum(), np.cumsum(1 - y) / (1 - y).sum()
            k = np.argmin(np.abs((1 - tp) - fp))
            row[name] = 100 * ((1 - tp[k]) + fp[k]) / 2
        row["VAL4"] = np.mean([row[c] for c in ("ng/En", "g/En", "ng/Ur", "g/Ur")])
        return row

    bs = {tag: boot.eers(D[f"{tag}|H7s"].to_numpy(float)) for tag in folders}
    for b in bs.values():
        b["En"] = b[["ng/En", "g/En"]].mean(axis=1)
        b["Ur"] = b[["ng/Ur", "g/Ur"]].mean(axis=1)
    rows = []
    for tag, folder in folders.items():
        line, nb, ref, desc = ARMS[tag]
        t = cum_table(D[f"{tag}|H7s"].to_numpy(float))
        row = {"tag": tag, "line": line, "notebook": nb, "ref": ref, "desc": desc, "folder": folder,
               **{c: float(t[c]) for c in COLS},
               "En": float(np.mean([t["ng/En"], t["g/En"]])), "Ur": float(np.mean([t["ng/Ur"], t["g/Ur"]])),
               "VAL4_ci95": np.nanpercentile(bs[tag]["VAL4"], [2.5, 97.5]).round(2).tolist(),
               "OOF_M_MAV": oof_measure(f"{tag}|H7s", MAV4), "OOF_M_OOF4": oof_measure(f"{tag}|H7s", OOF4)}
        if f"{tag}|alone" in D.columns:
            row["alone_VAL4"] = float(cum_table(D[f"{tag}|alone"].to_numpy(float))["VAL4"])
        if ref in folders:
            tr = cum_table(D[f"{ref}|H7s"].to_numpy(float))
            for k, kk in (("VAL4", "VAL4"), ("En", "En"), ("Ur", "Ur")):
                a = row[k]
                b = float(tr[kk]) if kk == "VAL4" else float(np.mean([tr[f"ng/{kk}"], tr[f"g/{kk}"]]))
                diff = (bs[tag][kk] - bs[ref][kk]).to_numpy()
                row[f"d_{k}"] = a - b
                row[f"d_{k}_ci95"] = np.nanpercentile(diff, [2.5, 97.5]).round(2).tolist()
            row["d_OOF_M_MAV"] = row["OOF_M_MAV"] - oof_measure(f"{ref}|H7s", MAV4)
            row["d_OOF_M_OOF4"] = row["OOF_M_OOF4"] - oof_measure(f"{ref}|H7s", OOF4)
        rows.append(row)
    anchor = dev_table(D, D["I00|H7"].to_numpy(float)) if "I00|H7" in D.columns else None
    anchor_s = dev_table(D, D["I00|H7s"].to_numpy(float))
    s40 = pd.read_csv(SUMMARY40) if SUMMARY40.exists() else None
    res = {"eer_method": "cumsum (như bootstrap); mốc anchor dùng roc_curve như notebook 40", "n_dev_pairs": int(len(dev)), "n_dev_face_persons": int(dev["face_person"].nunique()),
           "anchor_I00_H7": {c: float(anchor[c]) for c in COLS} if anchor is not None else None,
           "anchor_I00_H7s_roc": {c: float(anchor_s[c]) for c in COLS},
           "summary40": s40.to_dict(orient="records") if s40 is not None else None, "arms": rows}
    json.dump(res, open(OUTDIR / "dev_all.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    flat = pd.DataFrame([{k: (", ".join(f"{x:+.2f}" for x in v) if isinstance(v, list) else v) for k, v in r.items()
                          if k != "folder"} for r in rows])
    flat.to_csv(OUTDIR / "dev_all.csv", index=False, float_format="%.3f")
    if anchor is not None:
        print("mốc I00 H7 (đủ luồng):", {c: round(float(anchor[c]), 2) for c in COLS}, flush=True)
    print(flat[["tag", "ref", "VAL4", "d_VAL4", "d_VAL4_ci95", "d_Ur", "OOF_M_MAV", "d_OOF_M_MAV"]].to_string(index=False),
          flush=True)
    print(f"xong {time.time() - t0:.0f} s; {len(rows)} nhánh", flush=True)


if __name__ == "__main__":
    main()
