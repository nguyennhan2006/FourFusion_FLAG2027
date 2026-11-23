"""Self-check of stages/90_uprime (the second system U′ = F1s′ + RFS, CodaBench submission 1048977). Standard library only; no
network, no Kaggle, no training. Run from anywhere:

    python stages/90_uprime/_tools/check_uprime.py

Checks:
  t163p_rfs, e163i_rfs  stage.ipy rebuilt from origin.original_notebook + patches (same rule as stages/40_R_family/_wpf_tools.py);
                        SOURCE.json / DECODED.json hashes; no embedded organisers' file left (train/gender.csv); LoRA C1 variant guard
                        (original C1 required at input with resolve saved_only, forbidden artifacts absent); JSON-only post_checks;
                        runner_requirements stated; Python syntax of every cell
  a_uprime              stage.ipy sha256 = stage.json; first line of every cell is the [cell] print; tree/ files = tree_sha256 and
                        = the byte copies used by a_factor; input / member hashes in the code = configs/expected_sha256.json
  configs               the four U′ artifacts are in data_map.json, the three stages in pipeline_1354.json and env_per_stage.json
  all files             secret scan (same patterns as _wpf_tools.py)"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]            # stages/90_uprime
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location("_wpf_tools", REPO / "stages/40_R_family/_wpf_tools.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

C1 = W.C1_SHA256
RFS_ART = "datasets/ngnnguynchn/flag2027-rfs-art-p"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sj(name):
    return json.loads((HERE / name / "stage.json").read_text(encoding="utf-8"))


def exact_stage(name, bad, say):
    s = sj(name)
    sd = HERE / name
    nbb = (sd / (s["origin"].get("original_notebook") or s["origin"]["notebook"])).read_bytes()
    ipy = W.build_ipy(nbb, s["patches"], s.get("drop_cells", []))
    cur = (sd / "stage.ipy").read_bytes()
    st = {"ipy": ipy.encode("utf-8") == cur and W.sha256b(cur) == s["stage_ipy_sha256"]
                 and s["stage_ipy_cells"] == len([c for c in ipy.split(W.CELL_SEP) if c.strip()])}
    for c in ipy.split(W.CELL_SEP):
        if c.strip():
            compile(c, f"{name}/stage.ipy", "exec")
    src = json.loads((sd / "original/SOURCE.json").read_text(encoding="utf-8"))
    st["source"] = all(W.sha256b((HERE / f["path"]).read_bytes()) == f["sha256"] for f in src["files"])
    dj = sd / "original/decoded/DECODED.json"
    if dj.is_file():
        dec = json.loads(dj.read_text(encoding="utf-8"))
        st["decoded"] = all(W.sha256b((sd / e["path"]).read_bytes()) == e["sha256"] for e in dec["files"].values() if e.get("extracted"))
        st["decoded"] &= all(not (sd / "original/decoded" / k).exists() for k, e in dec["files"].items() if e.get("withheld"))
    red = True
    for nbp in sd.rglob("*.ipynb"):
        b = nbp.read_bytes()
        for _, t in W.code_sources(json.loads(b.decode("utf-8"))):
            red &= not any(m.group(1) == "train/gender.csv" for m in W.BLOB.finditer(t))
        red &= W.GENDER_SHA256 not in [W.sha256b(v) for v in W.decode_payloads(b).values()]
    st["redaction"] = red
    arts = {i["artifact"] for i in s["inputs"]}
    var = not (arts & W.FORBIDDEN) and s.get("variant", {}).get("lora_c1") == "original"
    req = s.get("variant", {}).get("require_files", [])
    if name == "t163p_rfs":
        lin = [i for i in s["inputs"] if i["artifact"] == W.LORA_ORIG]
        var &= len(lin) == 1 and lin[0].get("resolve") == "saved_only"
        var &= any(r.get("artifact") == W.LORA_ORIG and r.get("file") == "lora_C1.pt" and r.get("sha256") == C1 for r in req)
        var &= any(v.get("file") == "rfs_art/lora_C1.pt" and v.get("sha256") == C1 and v.get("check") == "exact" for v in s["verify"])
    else:
        var &= RFS_ART in arts
        var &= any(r.get("artifact") == RFS_ART and r.get("file") == "lora_C1.pt" and r.get("sha256") == C1 for r in req)
        man = json.loads((REPO / "configs/data_map.json").read_text(encoding="utf-8"))["artifacts"][RFS_ART]["files"]
        var &= man.get("lora_C1.pt") == C1
        var &= any(r.get("file") == "manifest_final.json" and r.get("sha256") == man.get("manifest_final.json") for r in req)
    var &= all(("json_path" in c or "equals" in c) and "sha256" not in c for c in s.get("post_checks", []))
    var &= isinstance(s.get("runner_requirements", {}).get("literal_kaggle_input"), bool)
    st["variant"] = var
    say(f"{name:10s} " + " ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in st.items()) + f"  ipy {W.sha256b(cur)[:16]}")
    bad += [f"{name}:{k}" for k, v in st.items() if not v]


def assemble_stage(bad, say):
    s = sj("a_uprime")
    sd = HERE / "a_uprime"
    txt = (sd / "stage.ipy").read_text(encoding="utf-8")
    cells = [c for c in txt.split(W.CELL_SEP) if c.strip()]
    st = {"ipy": sha(sd / "stage.ipy") == s["stage_ipy_sha256"] and len(cells) == s["stage_ipy_cells"]}
    st["cell_rule"] = all(re.match(r'print\("\[cell\] ', c.lstrip()) for c in cells)
    for c in cells:
        compile(c, "a_uprime/stage.ipy", "exec")
    st["tree"] = all(sha(sd / k) == v for k, v in s["tree_sha256"].items())
    st["tree"] &= sorted(str(p.relative_to(sd).as_posix()) for p in (sd / "tree").rglob("*") if p.is_file()) == sorted(s["tree_sha256"])
    af = REPO / "stages/50_eval/a_factor"
    st["tree"] &= all(sha(af / k) == sha(sd / k) for k in s["tree_sha256"] if (af / k).is_file())
    src = json.loads((sd / "original/SOURCE.json").read_text(encoding="utf-8"))
    st["source"] = all(W.sha256b((HERE / f["path"]).read_bytes()) == f["sha256"] for f in src["files"])
    exp = json.loads((REPO / "configs/expected_sha256.json").read_text(encoding="utf-8"))
    st["hashes"] = all(h in txt for h in exp["uprime_1048977"]["members"].values())
    st["hashes"] &= exp["f1s_eval"]["zip"] in txt and exp["rfs_eval"]["zip"] in txt
    st["hashes"] &= any(v.get("zip_sha256_12_11") == exp["uprime_1048977"]["zip"] for v in s["verify"])
    st["hashes"] &= src["submitted_zip"]["sha256"] == exp["uprime_1048977"]["zip"] if isinstance(src.get("submitted_zip"), dict) else False
    say("a_uprime   " + " ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in st.items()) + f"  ipy {sha(sd / 'stage.ipy')[:16]}")
    bad += [f"a_uprime:{k}" for k, v in st.items() if not v]


def configs(bad, say):
    dm = json.loads((REPO / "configs/data_map.json").read_text(encoding="utf-8"))["artifacts"]
    pl = json.loads((REPO / "configs/pipeline_1354.json").read_text(encoding="utf-8"))
    ev = json.loads((REPO / "configs/env_per_stage.json").read_text(encoding="utf-8"))["stages"]
    need = [RFS_ART, "notebooks/ngnnguynchn/flag-2027-nb-163-rfs-p", "notebooks/ngnnguynchn/flag-2027-nb-163i-rfs-eval", "notebooks/ff/a_uprime"]
    ids = ["t163p_rfs", "e163i_rfs", "a_uprime"]
    st = {"data_map": all(k in dm for k in need), "pipeline": all(i in {x.get("id") for x in pl["stages"]} for i in ids),
          "env": all(i in ev for i in ids)}
    st["private"] = all(dm[k].get("private") is True for k in need) and dm[RFS_ART].get("voxblink") is True
    say("configs    " + " ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in st.items()))
    bad += [f"configs:{k}" for k, v in st.items() if not v]


def main():
    bad, say = [], (lambda *a: print(*a, flush=True))
    for n in ("t163p_rfs", "e163i_rfs"):
        exact_stage(n, bad, say)
    assemble_stage(bad, say)
    configs(bad, say)
    hits = []
    for p in list(HERE.rglob("*")) + [REPO / "assembly/assemble_uprime.py"]:
        if p.is_file() and p.name != Path(__file__).name and "__pycache__" not in p.parts:
            t = p.read_bytes().decode("utf-8", "replace")
            hits += [f"{p.relative_to(REPO)}: {r.pattern}" for r in W.SECRET if r.search(t)]
    say("secret scan:", "clean" if not hits else hits)
    bad += hits
    say("RESULT:", "ALL OK" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
