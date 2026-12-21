"""SENS10K-01: gộp output của các notebook Kaggle chạy song song (mỗi notebook một phân tích, run.py --only Sx).

    python Experiment/SENS10K-01/merge.py out/parts/*/sens10k.json     # → out/sens10k.json, report.txt

Không tính lại gì: nối kết quả, đại lượng và kiểm nối dây của từng phần, đếm lại nhãn đổi.
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
G7_EN = ["LPCA", "ISPA", "LPCA norms", "XALL", "T3", "CCA", "age"]
ORDER = ("S1", "S2", "S3", "S4", "S5", "S6", "D")


def main(paths):
    parts = [json.load(open(p, encoding="utf-8")) for p in paths]
    res, quant, wiring, settings, secs = {}, [], [], {}, {}
    for p, x in zip(paths, parts):
        for a in x["only"]:
            assert a not in res, f"{a} có ở hai phần"
            res[a] = x["results"][a]
            secs[a] = x["seconds"]
        quant += x["quantities"]
        wiring += x["wiring"]["bad"]
        settings[str(p)] = x["settings"]
    order = [a for a in ORDER if a in res]
    sens = [q for q in quant if q["role"] == "sensitivity" and "changed" in q]
    changed = [q for q in sens if q["changed"]]
    bad = wiring
    n_wire = sum(x["wiring"]["n"] for x in parts)
    groups = [g for x in parts for g in x["wiring"].get("groups", [])]
    out = {"parts": settings, "only": order, "wiring": {"n": n_wire, "n_cmp": sum(g[1] for g in groups), "n_bad": len(bad),
                                                        "bad": bad, "groups": groups},
           "summary": {"n_sensitivity_labels": len(sens), "n_changed": len(changed),
                       "changed": [{"id": f"{q['analysis']} {q['id']}", "k1": q["k1"], "k10": q["k10"],
                                    "dist_1k": q.get("dist_1k")} for q in changed],
                       "per_analysis": {a: {"n": sum(q["analysis"] == a for q in sens),
                                            "changed": sum(q["analysis"] == a for q in changed)} for a in order}},
           "results": res, "quantities": quant, "seconds_per_part": secs}
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "out/sens10k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    L = [f"SENS10K-01, gộp {len(parts)} phần ({time.strftime('%d/%m %H:%M')}); phân tích {order}",
         f"kiểm nối dây (1 000 lần, seed 0, so với số của nguồn; và bảng đủ / học chéo 10 000 lần so với BOOT10K-01): "
         f"{n_wire} nhóm so, lệch {len(bad)}"]
    for w in bad[:40]:
        L.append(f"   LỆCH {w['name']}: {w['bad'][:3]}")
    L.append(f"nhãn độ nhạy so được: {len(sens)}, đổi khi lên 10 000 lần: {len(changed)}")
    for a in order:
        L.append(f"  {a}: {out['summary']['per_analysis'][a]['n']} nhãn, đổi {out['summary']['per_analysis'][a]['changed']}")
    for q in changed:
        L.append(f"   ĐỔI {q['analysis']} {q['id']}: {q['k1']} → {q['k10']} | cách ngưỡng ở 1 000: {q.get('dist_1k')}")
    for a in order:
        r = res[a]
        for sn in ("old", "big"):
            if a == "D" or sn not in r:
                continue
            x = r[sn]
            tag = f"{a} [{'1 000 / seed 0' if sn == 'old' else '10 000 / seed 1'}]"
            if a == "S1":
                L.append(f"{tag} đổi nhãn so với bảng đủ: VAL4-dup {x['flips']['valdup']} | OOF-clean {x['flips']['oofclean']} "
                         f"→ luật {x['rule']}")
            elif a in ("S2", "S3"):
                L.append(f"{tag} {x['read']}")
            elif a == "S4":
                L.append(f"{tag} nhãn trò chơi cũ = nhãn trò chơi C: {all(x['labels_same'].values())} "
                         f"{[k for k, v in x['labels_same'].items() if not v]}; R5 {x['R5']}; mọi CI95 của φC − φcũ loại 0 "
                         f"{x['all_ci95_exclude_0']} ({x['shapley_n_draws']} lần rút)")
            elif a == "S5":
                L.append(f"{tag} " + "; ".join(f"{g} {m} {x[g][m]['reading']}" for g in G7_EN for m in ("OOF4", "M_MAV")))
            elif a == "S6":
                L.append(f"{tag} " + "; ".join(f"{k} {v['delta']:+.2f} {v['ci95']} {v['label']}" for k, v in x["E"].items()))
                L.append(f"{tag} H_src {x['H_src']['diff']:+.2f} {x['H_src']['diff_ci95']} {x['H_src']['ket_luan']}; SFSUB "
                         f"{x['sfsub']['read']}; tỉ số {x['sfsub']['sums']['ratio_alone']} {x['sfsub']['sums']['ratio_loo']}")
        if a == "D":
            for k, v in r.items():
                L.append(f"D {k}: SF {v['sf']['point']:.3f} {v['sf']['ci95']} − OOF {v['oof_cross']['point']:.3f} "
                         f"{v['oof_cross']['ci95']} = {v['diff']:+.3f} CI95 {v['diff_ci95']} → {v['reading']} "
                         f"(so lồng chính {v['oof_nested_point']:.3f}: {v['diff_vs_nested_point']:+.3f}, chỉ điểm)")
    txt = "\n".join(L)
    (HERE / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1:])
