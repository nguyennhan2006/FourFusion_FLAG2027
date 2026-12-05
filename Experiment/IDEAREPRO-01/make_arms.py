"""IDEAREPRO-01: dựng lists/ và arms.tsv (luật: README.md, ghi 05/12 trước khi chạy).

    python Experiment/IDEAREPRO-01/make_arms.py

B4 cần bảng hàng phụ r01 (rows_aux.csv của relay feats), nhóm ngôn ngữ VoxCeleb2 của DSEL-01 và meta giới VoxCeleb2.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROWS_AUX = Path("E:/FLAG2027_r01_relay/feats/merged/feats/rows_aux.csv")

# B1: công thức t3r.SUB21A (Experiment/T3RECIPE-01/t3r.py) viết bằng khoá của notebook 21; bảng đối chiếu ở README §2 B1
SUB21A = {"N_SEEDS": 5, "FACE_DROPOUT": 0.70, "VOICE_DROPOUT": 0.40, "MARGIN": 0.1, "SCALE": 30.0, "W_CON": 0.5,
          "TEMP_START": 0.2, "TEMP_END": 0.2, "W_PROTO": 0.6, "W_SAME_GENDER": 0.5, "EPOCHS": 40,
          "IDS_PER_BATCH": 32, "AUX_IDS": 32, "AUX_WEIGHT": 1.0}


def b4_lists():
    groups = {f"voxceleb2|{k}": v[0] for k, v in json.loads((ROOT / "Experiment/DSEL-01/vox2_groups.json").read_text()).items()}
    meta = pd.read_csv(ROOT / "Experiment/SCALE-CC-01/vox2_meta.csv", encoding="utf-8-sig")
    meta.columns = [c.strip() for c in meta.columns]
    gender = {f"voxceleb2|{i.strip()}": g.strip().upper() for i, g in zip(meta["VoxCeleb2 ID"], meta["Gender"])}
    ids = sorted(set(pd.read_csv(ROWS_AUX, usecols=["id"])["id"]))
    vox = [i for i in ids if i.startswith("voxceleb2|") and i in gender]
    sa = [i for i in vox if groups.get(i, "OTH") == "SA"]
    rest = np.array([i for i in vox if groups.get(i, "OTH") != "SA"])
    rng = np.random.default_rng(4100)
    ctrl = []
    for g in ("F", "M"):   # đối chứng cân giới đúng như nhóm SA
        pool = rest[[gender[i] == g for i in rest]]
        ctrl += rng.choice(pool, sum(gender[i] == g for i in sa), replace=False).tolist()
    out = {"b4_sa": {i: gender[i] for i in sa}, "b4_ctrl": {i: gender[i] for i in sorted(ctrl)}}
    (HERE / "lists").mkdir(exist_ok=True)
    for k, v in out.items():
        (HERE / "lists" / f"{k}.json").write_text(json.dumps(v, sort_keys=True))
        print(k, len(v), pd.Series(v).value_counts().to_dict())
    print("VoxCeleb2 trong kho phụ r01:", len(vox), "| nhóm SA:", len(sa))
    return out


def main():
    lists = b4_lists()
    arms = [("R1a", "21_ca_ispa.ipynb", "adapt", dict(SUB21A, FACE_BLOCKS=["farl16", "clip"], VOICE_BLOCKS=["sam100p", "sam100f"])),
            ("R1b", "21_ca_ispa.ipynb", "adapt", dict(SUB21A, FACE_BLOCKS=["farl16", "clipc5s"])),
            ("R4a", "21_ca_ispa.ipynb", "adapt", {"N_SEEDS": 5, "AUX_PROMOTE": lists["b4_sa"]}),
            ("R4c", "21_ca_ispa.ipynb", "adapt", {"N_SEEDS": 5, "AUX_PROMOTE": lists["b4_ctrl"]}),
            ("R8a", "20_rfx_lpca.ipynb", "adapt,hindi_c1", {"HARD_NEG": 0.5, "HARD_K": 2048}),
            ("R8b", "20_rfx_lpca.ipynb", "adapt,hindi_c1", {"HARD_NEG": 0.5, "HARD_K": 2048, "SEEDS": [4, 5, 6]}),
            ("R9a", "21_ca_ispa.ipynb", "adapt", {"N_SEEDS": 5, "UTT_W": 0.3}),
            ("R9b", "21_ca_ispa.ipynb", "adapt", {"N_SEEDS": 5, "SEED_OFFSET": 5, "UTT_W": 0.3})]
    with open(HERE / "arms.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("tag\tnotebook\tneeds\tabl\n")
        for tag, nb, needs, abl in arms:
            f.write(f"{tag}\t{nb}\t{needs}\t{json.dumps(abl)}\n")
    print("arms:", [a[0] for a in arms])


if __name__ == "__main__":
    main()
