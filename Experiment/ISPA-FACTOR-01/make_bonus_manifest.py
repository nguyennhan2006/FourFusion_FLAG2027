r"""ISPA-FACTOR-01: sổ dữ liệu bonus (README §3): mọi giọng Urdu của người MAV v1 và mọi giọng Hindi của người MAV v2, kể cả
file bị loại, kèm lý do. Không sửa dataset r01 nào.

    python Experiment/ISPA-FACTOR-01/make_bonus_manifest.py      # máy, đọc zip MAV-Celeb v1 / v2 gốc (khoảng 5–10 phút)

Cột: sample_id, person_id, identity_group, source, language, video_id, relpath, sha256, duration, fold,
allowed_for_training, exclusion_reason. relpath là đường dẫn trong dataset bonus (urdu/… hoặc hindi/…) với file được dùng,
đường dẫn trong zip MAV gốc (v1/… hoặc v2/…) với file bị loại. allowed_for_training = có trong dataset bonus; mỗi nhánh IF4
chỉ học một phần các file này (s_p mỗi người, ghi ở swap_rows.csv của nhánh), và chỉ ở mô hình của fold khác fold của người.
Lý do loại (theo thứ tự xét): validation_person, not_r01_train_person, lid_bengali_vote, cap_150_per_person.
"""
import hashlib, io, sys, zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPRO = ROOT / "Experiment/REPRO-01"
sys.path.insert(0, str(REPRO))
import make_split as MS          # noqa: E402  (chỉ đọc bộ nạp MAV)

ROWS = Path("E:/FLAG2027_r01_outputs/<account>__flag-2027-r01-09-fold/rows_labelled.csv")
FOLDS = Path("E:/FLAG2027_r01_relay/feats/merged/feats/folds.csv")
BONUS = {"v1": ("urdu", "mavceleb_v1", Path("E:/FLAG2027_r01_urdu/MANIFEST_ur.csv")),
         "v2": ("hindi", "mavceleb_v2", Path("E:/FLAG2027_r01_hindi/MANIFEST_hi.csv"))}


def main():
    mav, _ = MS.load_mav()
    train = set(pd.read_csv(ROWS)["person"])
    folds = pd.read_csv(FOLDS)
    fold_of, group_of = dict(zip(folds["person"], folds["fold"])), dict(zip(folds["person"], folds["group"]))
    val = pd.read_csv(REPRO / "data/val/manifest.csv")
    val_persons = set(val["person"])
    out = []
    for v, (lang, source, man_path) in BONUS.items():
        _, vm, _ = mav[v]
        man = pd.read_csv(man_path)
        allowed = dict(zip(man["relpath"].str.split("/", n=2).str[2], man["relpath"]))   # path trong zip MAV -> relpath bonus
        cand = vm[vm["lang"] == lang].assign(person=f"mav_{v}|" + vm["spk"].astype(str)).sort_values("path")
        with zipfile.ZipFile(MS.Z_MAV[v]) as z:
            for r in cand.itertuples(index=False):
                if r.person in val_persons:
                    why = "validation_person"
                elif r.person not in train:
                    why = "not_r01_train_person"
                elif r.lid_drop:
                    why = "lid_bengali_vote"
                elif r.path not in allowed:
                    why = "cap_150_per_person"
                else:
                    why = ""
                b = z.read(f"{v}/{r.path}")
                try:
                    dur = round(sf.info(io.BytesIO(b)).duration, 3)
                except Exception:
                    dur = float("nan")
                out.append(dict(sample_id=f"{source}|{r.path}", person_id=r.person,
                                identity_group=group_of.get(r.person, "G" + r.person.replace("|", "_")),
                                source=source, language=lang, video_id=r.path.split("/")[-2],
                                relpath=allowed.get(r.path, f"{v}/{r.path}") if not why else f"{v}/{r.path}",
                                sha256=hashlib.sha256(b).hexdigest(), duration=dur,
                                fold=fold_of.get(r.person, "val" if r.person in val_persons else ""),
                                allowed_for_training=not why, exclusion_reason=why))
        print(f"{lang}: {len(cand)} file, {cand['person'].nunique()} người", flush=True)
    T = pd.DataFrame(out)
    for lang, man_path in ((l, p) for l, _, p in BONUS.values()):
        man = pd.read_csv(man_path)
        ok = T[(T.language == lang) & T.allowed_for_training]
        assert len(ok) == len(man) and set(ok["relpath"]) == set(man["relpath"]), f"{lang}: lệch dataset bonus"
        assert (ok.set_index("relpath").loc[man["relpath"], "sha256"].to_numpy() == man["sha256"].to_numpy()).all()
    T.to_csv(HERE / "bonus_manifest.csv", index=False)
    s = T.groupby(["language", "exclusion_reason"]).agg(files=("sample_id", "size"), persons=("person_id", "nunique"),
                                                       hours=("duration", lambda x: round(x.sum() / 3600, 2)))
    print(s.to_string())
    (HERE / "out" / "bonus_manifest_summary.txt").write_text(s.to_string() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
