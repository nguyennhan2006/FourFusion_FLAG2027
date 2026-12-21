"""Dựng ô Hindi (hi_ext): ngôn ngữ không có trong tập học, chỉ dùng để chấm. Không bắt buộc; thiếu nó thì h7s.py bỏ thước đo M_MAV.

    python tools/make_hindi.py --mav-v2-zip mavceleb_v2.zip --manifest <r01>/MANIFEST.csv --folds out_09/folds.csv \\
                               --drop lid_drop.json --out <r01>/hindi_set

Người train của MAV-Celeb v2 còn có file nói tiếng Hindi, không file nào nằm trong tập học. Mỗi giọng Hindi của người thuộc fold k
được ghép với ảnh mặt trong tập train và chấm bằng mô hình chưa thấy fold k. Cách rút cặp thử giống notebook 09.

--drop  JSON có khoá "mav_files": danh sách file MAV-Celeb bị loại vì bộ nhận dạng ngôn ngữ nghi có tiếng Bengali, dạng
        "v2/voices/id0001/Hindi/<video>/00000.wav". Không có thì giữ mọi file (cặp thử sẽ khác bản trong bài).

Ghi vào --out: hindi/ (file wav, hindi/split_tables/), MANIFEST_hi.csv, oof_trials_hi.csv. Sau đó chạy notebook 02 và 03 với
MANIFEST_NAME=MANIFEST_hi.csv để có đặc trưng giọng của các file này.
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TRIAL_SEED = 2030
TRIALS_PER_CELL = 1500         # mỗi fold, mỗi giao thức: 1 500 cặp đúng + 1 500 cặp sai


def hindi_voices(zip_names, persons, drop):
    names = sorted(n for n in zip_names if n.startswith("v2/voices/") and "/Hindi/" in n and n.endswith(".wav") and n not in drop)
    table = pd.DataFrame({"zip_member": names})
    table["person"] = ["mav_v2|" + n.split("/")[2] for n in names]
    table = table[table["person"].isin(persons)].reset_index(drop=True)
    table["relpath"] = ["hindi/mavceleb_v2/" + n[len("v2/"):] for n in table["zip_member"]]
    return table.assign(split="hindi", source="mavceleb_v2", kind="voice")


def make_trials(voices, faces, folds):
    video = lambda relpath: relpath.split("/")[5]
    voices_of = voices.groupby("person")["relpath"].apply(list).to_dict()
    faces_of = faces.groupby("person")["relpath"].apply(list).to_dict()
    fold_of, gender_of, group_of = (dict(zip(folds["person"], folds[c])) for c in ("fold", "gender", "group"))
    rng = np.random.default_rng(TRIAL_SEED)
    pick = lambda items: items[rng.integers(len(items))]
    rows = []
    for fold in sorted(set(fold_of.values())):
        people = sorted(p for p in voices_of if fold_of.get(p) == fold and p in faces_of)
        for protocol in ("ng", "g"):
            for label in (1, 0):
                for _ in range(TRIALS_PER_CELL):
                    a = pick(people)
                    voice = pick(voices_of[a])
                    if label == 1:
                        b = a
                        pool = [f for f in faces_of[a] if video(f) != video(voice)] or faces_of[a]
                    else:
                        b = pick([p for p in people if group_of[p] != group_of[a] and (protocol == "ng" or gender_of[p] == gender_of[a])])
                        pool = faces_of[b]
                    rows.append(dict(fold=fold, cell="hi_ext", protocol=protocol, label=label, face=pick(pool), voice=voice,
                                     face_person=b, voice_person=a, same_gender=int(gender_of[a] == gender_of[b])))
    trials = pd.DataFrame(rows)
    trials.insert(0, "key", [f"hi{i:06d}" for i in range(len(trials))])
    return trials


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("--mav-v2-zip", "--manifest", "--folds", "--out"):
        ap.add_argument(name, required=True)
    ap.add_argument("--drop")
    args = ap.parse_args()
    folds, manifest = pd.read_csv(args.folds), pd.read_csv(args.manifest)
    drop = set(json.loads(Path(args.drop).read_text(encoding="utf-8"))["mav_files"]) if args.drop else set()
    faces = manifest[(manifest["split"] == "train") & (manifest["source"] == "mavceleb_v2") & (manifest["kind"] == "face")]
    out = Path(args.out)
    (out / "hindi/split_tables").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.mav_v2_zip) as z:
        voices = hindi_voices(z.namelist(), set(folds["person"]), drop)
        trials = make_trials(voices, faces, folds)
        for r in voices.itertuples(index=False):
            target = out / r.relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(r.zip_member))
    table = voices[["split", "source", "kind", "relpath", "person"]]
    table.to_csv(out / "MANIFEST_hi.csv", index=False)
    table.to_csv(out / "hindi/split_tables/manifest.csv", index=False)      # notebook 02 / 03 tìm thư mục hindi/ qua split_tables
    trials.to_csv(out / "oof_trials_hi.csv", index=False)
    print(f"{len(voices)} file giọng Hindi của {voices['person'].nunique()} người, {len(trials)} cặp thử -> {out}")


if __name__ == "__main__":
    main()
