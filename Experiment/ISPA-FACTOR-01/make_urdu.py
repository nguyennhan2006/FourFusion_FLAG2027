r"""ISPA-FACTOR-01 bonus data: Urdu voices of the MAV-Celeb v1 TRAIN persons (training rows of arm IF4a only).

    python Experiment/ISPA-FACTOR-01/make_urdu.py [OUT]      # default OUT = E:/FLAG2027_r01_urdu

Same recipe as Experiment/ABL-01/make_hindi.py (Hindi of the v2 train persons), but for v1 Urdu and with a cap of
150 files per person (seed 4100), because notebook 21 caps every bonus source at 150 rows per person anyway.
Filter F1 (MAV files with a Whisper Bengali vote, lid_strict.json -> `lid_drop`) is applied. Persons = the MAV v1
persons of the r01 labelled rows (notebook 09), which exclude the 14 validation persons (asserted below).

Writes (one private Kaggle dataset, flag2027-r01-urdu-p):
  urdu.zip         urdu/mavceleb_v1/voices/<spk>/Urdu/<video>/<n>.wav  (bytes as in the MAV-Celeb v1 zip)
                   urdu/split_tables/manifest.csv
  MANIFEST_ur.csv  split=urdu, source, kind, relpath, person, bytes, sha256  (same columns as MANIFEST_hi.csv)
"""
import hashlib, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "Experiment/REPRO-01"
sys.path.insert(0, str(REPRO))
import make_split as MS          # noqa: E402  (read-only use of its MAV loader)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("E:/FLAG2027_r01_urdu")
ROWS = Path("E:/FLAG2027_r01_outputs/<account>__flag-2027-r01-09-fold/rows_labelled.csv")
CAP, CAP_SEED = 150, 4100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mav, _ = MS.load_mav()
    _, vm, _ = mav["v1"]
    rows = pd.read_csv(ROWS)
    train_v1 = set(rows.loc[rows["source"] == "mavceleb_v1", "person"])
    val = pd.read_csv(REPRO / "data/val/manifest.csv")
    val_persons = set(val["person"]) if "person" in val.columns else set()
    assert not (train_v1 & val_persons), "người validation lọt vào tập Urdu"
    vm = vm.assign(person="mav_v1|" + vm["spk"].astype(str))
    urdu = vm[(vm["lang"] == "urdu") & ~vm["lid_drop"] & vm["person"].isin(train_v1)].sort_values("path")
    print(f"Urdu voices of train v1 persons: {len(urdu)} files, {urdu['person'].nunique()} persons "
          f"(F1 drops among Urdu: {int(((vm['lang'] == 'urdu') & vm['lid_drop']).sum())})", flush=True)
    rng = np.random.RandomState(CAP_SEED)
    keep = []
    for _, d in urdu.groupby("person", sort=True):
        keep.append(d.iloc[np.sort(rng.choice(len(d), CAP, replace=False))] if len(d) > CAP else d)
    urdu = pd.concat(keep).sort_values("path")
    print(f"after cap {CAP}/person: {len(urdu)} files", flush=True)

    out_rows = []
    with zipfile.ZipFile(MS.Z_MAV["v1"]) as zin, zipfile.ZipFile(OUT / "urdu.zip", "w", zipfile.ZIP_STORED) as zout:
        for r in urdu.itertuples(index=False):
            b = zin.read(f"v1/{r.path}")
            rel = f"urdu/mavceleb_v1/{r.path}"
            zout.writestr(rel, b)
            out_rows.append(dict(split="urdu", source="mavceleb_v1", kind="voice", relpath=rel, person=r.person,
                                 bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
        man = pd.DataFrame(out_rows)
        zout.writestr("urdu/split_tables/manifest.csv", man.to_csv(index=False))
    man.to_csv(OUT / "MANIFEST_ur.csv", index=False)
    print(f"zip {OUT / 'urdu.zip'}: {(OUT / 'urdu.zip').stat().st_size / 1e9:.2f} GB, {len(man)} files, "
          f"{man['person'].nunique()} persons", flush=True)


if __name__ == "__main__":
    main()
