"""EXTV3-01: dựng bộ chấm cho notebook 57 (Kaggle CPU), vì máy quá tải (chạy trên Kaggle).

    python Experiment/EXTV3-01/make_kit.py      # → E:/FLAG2027_r01_v3/kit, rồi kapi.py dscreate/dsversion flag2027-r01-v3score-p

Bộ chấm gồm mã (đúng bố cục repo), các file kết quả cũ mà mã đọc theo ROOT, thư mục output nhánh gốc mà IS.arm_folder()
chọn ở máy (cho K1), và đầu vào SF của EXTSF-01 (kiểm nối dây). Relay (feats, streams, abl, hindi, sffeats, v3feats) và
output nhánh v3 gắn thẳng vào notebook.
"""
import importlib.util, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT = Path("E:/FLAG2027_r01_v3/kit")
FILES = ["Experiment/EXTV3-01/score.py", "Experiment/EXTV3-01/game.py", "Experiment/EXTSF-01/score.py",
         "Experiment/NLREG-01/score.py", "Experiment/ISPA-FACTOR-01/score.py", "Experiment/SUBSET-01/run.py",
         "paper/p2_analysis/estim.py", "kaggle/clean_nb/src/32_aninfo.py",
         "Experiment/ISPA-FACTOR-01/out/aux_exclude.json", "Experiment/SOLO-01/out/score_systems.parquet",
         "Experiment/EXTSF-01/out/score_systems.parquet", "Experiment/EERPIN-01/out/extsf_official/score.json",
         "Experiment/SFSUB-01/out/report.json", "Experiment/NESTSUB-01/out/report.json"]

spec = importlib.util.spec_from_file_location("ispa_score", ROOT / "Experiment/ISPA-FACTOR-01/score.py")
IS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(IS)
if KIT.exists():
    shutil.rmtree(KIT)
for f in FILES:
    (KIT / "repo" / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / f, KIT / "repo" / f)
for tag, head in [("L01", "rfx"), ("L0x", "rfx"), ("IF3", "rfx"), ("I01", "ca"), ("IF0", "ca"), ("IF2", "ca")]:
    # Như IS.arm_folder() lúc EERPIN-01 chạy (01/12): từ 05/12 output nhánh SF cũng nằm trong E:/FLAG2027_r01_outputs và
    # được arm_folder() chọn cho L01 / IF2, nên phải bỏ thư mục -sf- / -v3- để lấy đúng nhánh gốc.
    hits = sorted(h.parent for h in IS.OUTPUTS.glob(f"*/abl_{tag}/streams_{head}_oof.csv")
                  if (h.parent / f"streams_{head}_dev.csv").exists() and not any(s in h.parent.parent.name for s in ("smoke", "-sf-", "-v3-")))
    src = hits[-1]
    dst = KIT / "outputs" / src.parent.name / src.name
    shutil.copytree(src, dst)
    print(tag, "←", src)
shutil.copytree("E:/FLAG2027_r01_sf/outputs", KIT / "sf_outputs", ignore=shutil.ignore_patterns("*.log"))
(KIT / "sf").mkdir()
shutil.copy2("E:/FLAG2027_r01_sf/oof_trials_sf.csv", KIT / "sf/oof_trials_sf.csv")
print("xong:", sum(f.stat().st_size for f in KIT.rglob("*") if f.is_file()) / 1e6, "MB")
