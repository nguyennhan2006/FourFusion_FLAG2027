"""EXTV3-01: chép nguyên 9 dòng nhánh từ ABL-01 và ISPA-FACTOR-01 sang arms.tsv (cùng cấu hình, chỉ thêm dữ liệu v3 để chấm; như EXTSF-01)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
abl = pd.read_csv(ROOT / "Experiment/ABL-01/arms.tsv", sep="\t", dtype=str, keep_default_na=False)
ifac = pd.read_csv(ROOT / "Experiment/ISPA-FACTOR-01/arms.tsv", sep="\t", dtype=str, keep_default_na=False)
rows = pd.concat([abl[abl["tag"].isin(["L00", "L01", "I00", "I01", "X00"])],
                  ifac[ifac["tag"].isin(["L0x", "IF3", "IF0", "IF2"])]], ignore_index=True)
assert len(rows) == 9, rows["tag"].tolist()
rows.to_csv(Path(__file__).with_name("arms.tsv"), sep="\t", index=False)
print(rows[["tag", "notebook", "needs"]].to_string(index=False))
