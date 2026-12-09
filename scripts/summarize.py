#!/usr/bin/env python
"""Per-scene and average results of a dataset (average = mean over scenes, as in the paper).
Usage: python scripts/summarize.py output/7scenes chess fire heads ..."""
import json
import os
import sys


def main():
    root, scenes = sys.argv[1], sys.argv[2:]
    rows = []
    for s in scenes:
        p = os.path.join(root, s, "keyloc", "eval", "summary.json")
        if not os.path.exists(p):
            print(f"{s}: missing {p}")
            continue
        rows.append((s, json.load(open(p))))
    if not rows:
        return
    recalls = [k for k in rows[0][1] if k.startswith("recall_")]
    head = ["scene", "median t (cm)", "median r (deg)", "mean t (cm)"] + [k[len("recall_"):] for k in recalls]
    print(" | ".join(head))
    for s, r in rows:
        print(" | ".join([s, f"{r['median_te_cm']:.2f}", f"{r['median_ae_deg']:.2f}", f"{r['mean_te_cm']:.2f}"]
                         + [f"{r[k]:.1f}" for k in recalls]))
    avg = {k: sum(r[k] for _, r in rows) / len(rows) for k in ["median_te_cm", "median_ae_deg", "mean_te_cm"] + recalls}
    print(" | ".join(["average", f"{avg['median_te_cm']:.2f}", f"{avg['median_ae_deg']:.2f}",
                      f"{avg['mean_te_cm']:.2f}"] + [f"{avg[k]:.1f}" for k in recalls]))


if __name__ == "__main__":
    main()
