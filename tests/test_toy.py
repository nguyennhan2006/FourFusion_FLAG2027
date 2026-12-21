"""Chạy thử cả đường H7s trên dữ liệu giả, chỉ CPU, khoảng một phút, không cần dữ liệu thật hay mạng.

    python tests/test_toy.py                  dùng thư mục tạm
    python tests/test_toy.py --work <dir>     giữ lại dữ liệu giả và output để xem

Dữ liệu giả có đúng tên cột, đúng cây thư mục của bộ r01 và của output notebook 01–04, nên cũng là ví dụ về định dạng. Mỗi người là
một vector ẩn; mặt và giọng là hai phép chiếu có nhiễu của nó. Kiểm:
  1. EER trùng cách tính của script chấm (roc_curve + interp1d + brentq), kể cả khi có điểm trùng và khi có trọng số;
  2. 09 → 20, 21, 22 (SMOKE) → h7s.py chạy hết, có cả đặc trưng chia phần, file hỏng và ô Hindi; điểm hữu hạn, đúng chiều;
  3. bộ trộn ghi trong h7s.json tái tạo điểm dev;
  4. trọng số trong rfx_final.pt, ca_final.pt, f1_final.pt đủ để tính lại các luồng dev từ đặc trưng.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
sys.dont_write_bytecode = True
import h7s
import make_hindi

SOURCE = {"v4": "btc_v4", "mav_v1": "mavceleb_v1", "mav_v2": "mavceleb_v2"}
FACE_DIMS = {"vggface": 300, "imagebind": 24, "clip": 160, "farl16": 160, "clipc5s": 24}      # VGG và [farl16 | clip] phải ≥ 256 chiều
VOICE_DIMS = {"ecapa_btc": 24, "whisper": 24, "sam": 24, "r221": 24, "rn293": 24, "ecapa1024": 24, "sam100p": 24, "sam100f": 24}
LATENT = 10


# ---------------------------------------------------------------- dữ liệu giả
def make_people():
    rows = []
    for split, src, n in (("train", "v4", 60), ("train", "mav_v1", 30), ("train", "mav_v2", 50), ("dev", "v4", 16), ("dev", "mav_v1", 16)):
        for i in range(n):
            spk = f"id{i + (500 if split == 'dev' else 0):04d}"
            rows.append(dict(person=f"{src}|{spk}", src=src, spk=spk, gender="MF"[i % 2], group=f"{src}|{spk}", split=split))
    return pd.DataFrame(rows)


def make_files(people):
    """Đường dẫn như trong bảng split (v4/faces/…) của người có nhãn và như trong MANIFEST.csv của người phụ."""
    labelled, aux = [], []
    for p in people.itertuples():
        for lang in (["English", "Urdu"] if p.split == "dev" and p.src == "mav_v1" else ["English"]):
            for v in range(4):
                for kind, ext in (("face", "jpg"), ("voice", "wav")):
                    stem = f"{p.src}/{kind}s/{lang}/{p.spk}/{v:05d}" if p.src == "v4" else f"{p.src}/{kind}s/{p.spk}/{lang}/vid{v}/00000"
                    labelled.append(dict(split=p.split, person=p.person, src=p.src, kind=kind, lang=lang,
                                         video=f"clip{v:05d}" if p.src == "v4" else f"vid{v}", relpath=f"{stem}.{ext}"))
    for source in ("voxceleb2", "voxblink"):
        for i in range(40):
            for v in range(3):
                for kind, ext in (("face", "png"), ("voice", "wav")):
                    aux.append(dict(split="train", source=source, kind=kind, person=f"id{i:05d}",
                                    relpath=f"train/{source}/{kind}s/id{i:05d}/vid{v}/00000.{ext}"))
    return pd.DataFrame(labelled), pd.DataFrame(aux)


def make_trials(people, files):
    rng = np.random.default_rng(3)
    path = files.groupby(["person", "lang", "kind"])["relpath"].apply(list)
    rows = []
    for cell, src, lang in (("v4_en", "v4", "English"), ("en_ext", "mav_v1", "English"), ("urdu", "mav_v1", "Urdu")):
        dev = people[(people["split"] == "dev") & (people["src"] == src)]
        for protocol in ("ng", "g"):
            for i in range(80):
                a = dev.iloc[rng.integers(len(dev))]
                pool = dev[(dev["person"] != a.person) & ((protocol == "ng") | (dev["gender"] == a.gender))]
                b = a if i % 2 else pool.iloc[rng.integers(len(pool))]
                rows.append(dict(key=f"{cell}_{protocol}_{i:03d}", cell=cell, protocol=protocol, label=i % 2,
                                 face=rng.choice(path[b.person, lang, "face"]), voice=rng.choice(path[a.person, lang, "voice"]),
                                 face_person=b.person, voice_person=a.person, same_gender=int(a.gender == b.gender), lang=lang))
    return pd.DataFrame(rows)


def make_features(manifest, male, folder):
    """Một thư mục mỗi encoder, như notebook 01–04. Người lạ với `male` (người phụ) có giới ngẫu nhiên."""
    rng = np.random.default_rng(1)
    ids = manifest["source"].where(~manifest["source"].isin(SOURCE.values()), "") + manifest["person"]
    code, names = pd.factorize(ids)
    is_male = np.array([male.get(n, rng.random() < 0.5) for n in names], float)
    latent = rng.normal(size=(len(names), LATENT))
    latent[:, 0] += 3 * (2 * is_male - 1)
    person_age = rng.uniform(20, 60, len(names))
    for kind, dims in (("face", FACE_DIMS), ("voice", VOICE_DIMS)):
        rows = (manifest["kind"] == kind).to_numpy()
        table, z = manifest.loc[rows, ["relpath", "split", "source", "person"]], latent[code[rows]]
        age, gender = person_age[code[rows]] + rng.normal(0, 4, len(z)), is_male[code[rows]]
        matrices = {name: z @ rng.normal(size=(LATENT, d)) + rng.normal(0, 1.0, (len(z), d)) for name, d in dims.items()}
        if kind == "face":
            matrices["age"] = np.column_stack([age, np.zeros((len(z), 9))])
        else:
            matrices["age_gender"] = np.column_stack([age, 0.9 - 0.8 * gender, 0.1 + 0.8 * gender, np.zeros(len(z))])
        for name, m in matrices.items():
            m = m.astype(np.float32)
            m[rng.choice(len(m), 3, replace=False)] = np.nan                     # vài file hỏng
            shards = 2 if name in ("whisper", "sam100p") else 1                  # một encoder chạy thành hai phần (SHARD / NSHARD)
            for i in range(shards):
                out = folder / f"{kind}_{name}{f'_part{i}' if shards > 1 else ''}"
                out.mkdir(parents=True)
                np.save(out / f"{kind}_{name}.npy", m[i::shards])
                table.iloc[i::shards].to_csv(out / f"{kind}s_index.csv", index=False)


def build_data(work):
    data = work / "data"
    people = make_people()
    files, aux = make_files(people)
    for split in ("train", "dev"):
        (data / split / "split_tables").mkdir(parents=True)
    train = people[people["split"] == "train"]
    train.to_csv(data / "train/split_tables/persons.csv", index=False)
    files[files["split"] == "train"].drop(columns="split").to_csv(data / "train/split_tables/manifest.csv", index=False)
    make_trials(people, files).to_csv(data / "dev/split_tables/trials.csv", index=False)
    labelled = files.assign(source=files["src"].map(SOURCE))
    labelled["relpath"] = labelled["split"] + "/" + labelled["source"] + "/" + labelled["relpath"].str.split("/", n=1).str[1]
    manifest = pd.concat([labelled, aux], ignore_index=True)[["split", "source", "kind", "relpath", "person"]]
    manifest = manifest.sample(frac=1, random_state=0)
    manifest.to_csv(data / "MANIFEST.csv", index=False)
    with zipfile.ZipFile(work / "mav_v2.zip", "w") as z:                         # file giọng Hindi của người MAV-Celeb v2
        for spk in train.loc[train["src"] == "mav_v2", "spk"]:
            for v in range(2):
                z.writestr(f"v2/voices/{spk}/Hindi/hin{v}/00000.wav", b"")
    return manifest, dict(zip(people["person"], people["gender"] == "M"))


# ---------------------------------------------------------------- chạy
def run(work, *scripts):
    """Chạy các notebook độc lập với nhau cùng một lúc; in log khi có lỗi."""
    env = {**os.environ, "DATA_ROOT": str(work / "data"), "FEATURE_ROOT": str(work), "SMOKE": "1", "PYTHONIOENCODING": "utf-8",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    procs = []
    for script in scripts:
        log = open(work / f"{Path(script).stem}.log", "w", encoding="utf-8")
        procs.append((script, log, subprocess.Popen([sys.executable, str(script)], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)))
    failed = [s for s, log, p in procs if (p.wait(), log.close())[0] != 0]
    for script in failed:
        print(f"--- {script}\n" + "\n".join((work / f"{Path(script).stem}.log").read_text(encoding="utf-8").splitlines()[-25:]))
    assert not failed, f"lỗi khi chạy {failed}"


# ---------------------------------------------------------------- các phép kiểm
def reference_eer(score, label):
    fpr, tpr, _ = roc_curve(label, score, drop_intermediate=False)
    return 100 * brentq(lambda x: 1 - x - interp1d(fpr, tpr)(x), 0, 1)


def check_eer():
    rng = np.random.default_rng(0)
    for i in range(50):
        n = int(rng.integers(20, 400))
        label = np.r_[0, 1, rng.integers(0, 2, n - 2)]
        score = np.round(rng.normal(size=n) + label, i % 3 + 1)                 # làm tròn để có điểm trùng
        times = rng.integers(0, 4, n)
        times[:2] = 1
        assert abs(h7s.eer(score, label) - reference_eer(score, label)) < 1e-6
        weighted = h7s.eer(score, label, times[None])[0]                         # trọng số nguyên = nhân bản cặp thử
        assert abs(weighted - reference_eer(np.repeat(score, times), np.repeat(label, times))) < 1e-6
    print("1. EER trùng cách tính của script chấm")


class Features:
    """Đọc đặc trưng của một danh sách file từ các thư mục encoder."""
    def __init__(self, folder):
        self.folder = folder

    def raw(self, kind, name, relpaths):
        parts = [(pd.read_csv(f.parent / f"{kind}s_index.csv")["relpath"], np.load(f)) for f in self.folder.glob(f"*/{kind}_{name}.npy")]
        where = {r: i for i, r in enumerate(pd.concat([p[0] for p in parts]))}
        return np.concatenate([p[1] for p in parts])[[where[r] for r in relpaths]]

    def blocks(self, kind, names, relpaths):
        out = []
        for name in names:
            x = self.raw(kind, name, relpaths)
            u = np.nan_to_num(x) / (np.linalg.norm(np.nan_to_num(x), axis=1, keepdims=True) + 1e-8)
            out.append(np.where(np.isfinite(x).all(1, keepdims=True), u, 0))
        return np.hstack(out).astype(np.float32)


def linear_branch(x, state, prefix):
    norm = torch.nn.functional.layer_norm(torch.from_numpy(x), x.shape[1:], state[prefix + "0.weight"], state[prefix + "0.bias"])
    return (norm @ state[prefix + "2.weight"].T + state[prefix + "2.bias"]).numpy()


def mlp_branch(x, state, prefix):
    s = {k[len(prefix):]: v.numpy() for k, v in state.items() if k.startswith(prefix)}
    h = x @ s["1.weight"].T + s["1.bias"]
    h = (h - s["2.running_mean"]) / np.sqrt(s["2.running_var"] + 1e-5) * s["2.weight"] + s["2.bias"]
    return np.maximum(h, 0) @ s["5.weight"].T + s["5.bias"]


def cos(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def check_weights(work):
    features, trials = Features(work / "feats"), pd.read_csv(work / "out_09/dev_trials.csv")
    face, voice = trials["face"], trials["voice"]
    saved = {n: torch.load(work / f"{d}/{n}_final.pt", weights_only=False) for n, d in (("rfx", "out_20"), ("ca", "out_21"), ("f1", "out_22"))}
    got = {}

    config = saved["rfx"]["config"]
    f, v = features.blocks("face", config["face_blocks"], face).astype(np.float16), features.blocks("voice", config["voice_blocks"], voice).astype(np.float16)
    pairs = [(linear_branch(f.astype(np.float32), s, "f."), linear_branch(v.astype(np.float32), s, "v.")) for s in saved["rfx"]["projectors"]]
    got["rfx", "lpca"] = np.mean([cos(a, b) for a, b in pairs], axis=0)
    got["rfx", "nf"] = np.mean([np.log(np.linalg.norm(a, axis=1)) for a, _ in pairs], axis=0)

    config = saved["ca"]["config"]
    f, v = features.blocks("face", config["face_blocks"], face).astype(np.float16), features.blocks("voice", config["voice_blocks"], voice).astype(np.float16)
    got["ca", "ca"] = np.mean([(cos(linear_branch(f.astype(np.float32), s, "face.net."), linear_branch(v.astype(np.float32), s, "voice.net.")) - m) / d
                               for s, (m, d) in zip(saved["ca"]["heads"], saved["ca"]["zscore"])], axis=0)

    config = saved["f1"]["config"]
    inputs = {"xall": (features.raw("face", "vggface", face), features.raw("voice", "ecapa_btc", voice)),
              "t3": (features.blocks("face", config["t3_face"], face), features.blocks("voice", config["t3_voice"], voice))}
    for name, (f, v) in inputs.items():
        head, p, c = saved["f1"][name], saved["f1"][name]["prep"], saved["f1"][name]["cca"]
        f, v = np.where(np.isfinite(f), f, p["mf"]), np.where(np.isfinite(v), v, p["mv"])
        fz, vz = (f - p["mf"]) / p["sf"] @ p["Pf"], (v - p["mv"]) / p["sv"]
        got["f1", f"{name}_deep"] = np.mean([(cos(mlp_branch(fz, s, "face_branch."), mlp_branch(vz, s, "voice_branch.")) - m) / d
                                             for s, (m, d) in zip(head["nets"], head["z_nets"])], axis=0)
        m, d = head["z_cca"]
        got["f1", f"{name}_cca"] = (cos((f - c["mx"]) / c["sx"] @ c["Px"] @ c["Wx"], (v - c["my"]) / c["sy"] @ c["Py"] @ c["Wy"]) - m) / d

    for (file, column), value in got.items():
        path = next(work.glob(f"out_2*/streams_{file}_dev.csv"))
        stream = pd.read_csv(path).set_index("key").loc[trials["key"], column].to_numpy()
        assert np.abs(stream - value).max() < 1e-3 * stream.std(), f"{column}: trọng số đã lưu không tái tạo được luồng dev"
    print("4. trọng số đã lưu tái tạo được", ", ".join(column for _, column in got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work")
    args = ap.parse_args()
    check_eer()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(args.work or tmp).resolve()
        work.mkdir(parents=True, exist_ok=True)
        assert not any(work.iterdir()), f"{work} phải là thư mục rỗng"
        manifest, male = build_data(work)
        notebooks = ROOT / "notebooks/src"
        run(work, notebooks / "09_fold_va_cap_thu.py")

        make_hindi.TRIALS_PER_CELL = 30
        sys.argv = ["make_hindi.py", "--mav-v2-zip", str(work / "mav_v2.zip"), "--manifest", str(work / "data/MANIFEST.csv"),
                    "--folds", str(work / "out_09/folds.csv"), "--out", str(work / "data/hindi_set")]
        make_hindi.main()
        make_features(pd.concat([manifest, pd.read_csv(work / "data/hindi_set/MANIFEST_hi.csv")]), male, work / "feats")

        run(work, notebooks / "20_rfx_lpca.py", notebooks / "21_ca_ispa.py", notebooks / "22_xall_t3.py")
        folders = [work / "out_09", work / "out_20", work / "out_21", work / "out_22", work / "data/hindi_set"]
        sys.argv = ["h7s.py", "--in", *map(str, folders), "--out", str(work / "out_h7s"), "--boot", "50"]
        h7s.main()

        result = json.loads((work / "out_h7s/h7s.json").read_text(encoding="utf-8"))
        scores = pd.read_csv(work / "out_h7s/scores_h7s_dev.csv").set_index("key")["score"]
        measures = {**result["oof"], **result["dev"]}
        assert {"OOF4", "M_MAV", "VAL4"} <= measures.keys() and all(np.isfinite([m["eer"], *m["ci95"]]).all() for m in measures.values())
        assert np.isfinite(scores).all() and max(measures[m]["eer"] for m in ("OOF4", "M_MAV", "VAL4")) < 40, "điểm ngược chiều hoặc mất tín hiệu"
        print("2. chạy hết 09 → 20, 21, 22 → h7s.py")
        dev = h7s.load("dev", folders)
        assert np.abs(h7s.apply_fuser(dev, result["fuser"]) - scores[dev["key"]].to_numpy()).max() < 1e-9
        print("3. bộ trộn trong h7s.json tái tạo điểm dev")
        check_weights(work)
    print("ĐẠT")


if __name__ == "__main__":
    main()
