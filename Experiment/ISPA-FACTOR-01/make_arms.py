"""ISPA-FACTOR-01: dựng arms.tsv (bảng nhánh cho kaggle/clean_nb/push_abl.py) từ out/aux_exclude.json. Luật: README §3.

    python Experiment/ISPA-FACTOR-01/make_arms.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXCL = json.load(open(HERE / "out" / "aux_exclude.json", encoding="utf-8"))["aux_exclude"]
assert len(EXCL) == 74, len(EXCL)
X = {"AUX_EXCLUDE": EXCL}
I = {"N_SEEDS": 5}                       # như I00: 5 seed, SEED_OFFSET 0
LPCA_BLOCKS = {"FACE_BLOCKS": ["clip", "imagebind", "clipc5s"],
               "VOICE_BLOCKS": ["sam", "r221", "ecapa_btc", "whisper", "rn293", "ecapa1024"]}
ARMS = [
    ("IF0f", "21_ca_ispa.ipynb", "adapt", {**I}),
    ("IF0", "21_ca_ispa.ipynb", "adapt", {**I, **X, "DIAG": True}),
    ("IF1", "21_ca_ispa.ipynb", "adapt", {**I, **X, **LPCA_BLOCKS}),
    ("IF2", "21_ca_ispa.ipynb", "adapt", {**I, **X, "DIAG": True, "MAIN_WEIGHT": 0.033}),
    ("IF4a", "21_ca_ispa.ipynb", "adapt,urdu", {**I, **X, "SWAP_SOURCE": "mavceleb_v1", "SWAP_MODE": "bonus"}),
    ("IF4cU", "21_ca_ispa.ipynb", "adapt,urdu", {**I, **X, "SWAP_SOURCE": "mavceleb_v1", "SWAP_MODE": "english_dup"}),
    ("IF4b", "21_ca_ispa.ipynb", "adapt", {**I, **X, "SWAP_SOURCE": "mavceleb_v2", "SWAP_MODE": "bonus"}),
    ("IF4cH", "21_ca_ispa.ipynb", "adapt", {**I, **X, "SWAP_SOURCE": "mavceleb_v2", "SWAP_MODE": "english_dup"}),
    ("L0f", "20_rfx_lpca.ipynb", "adapt", {}),
    ("L0x", "20_rfx_lpca.ipynb", "adapt", {**X, "DIAG": True}),
    ("IF3", "20_rfx_lpca.ipynb", "adapt", {**X, "DIAG": True, "LAB_PERSONS": 128, "LAB_WEIGHT": 1.0}),
]
lines = ["tag\tnotebook\tneeds\tabl"]
for tag, nb, needs, abl in ARMS:
    s = json.dumps(abl, separators=(",", ":"))
    assert ";" not in s and "\t" not in s
    lines.append(f"{tag}\t{nb}\t{needs}\t{s}")
(HERE / "arms.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(ARMS)} nhánh -> {HERE / 'arms.tsv'}")
