"""Reads results/results.json (written by run_grid.py), prints a comparison
table + the rescale-rescue-effect breakdown, writes a long-format CSV, and
builds the PPL-vs-BER trend plot. No GPU needed -- run this directly on the
login node: `python3 report.py`
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CALIB_DATASET, CONDITIONS, EVAL_DATASETS, MODELS, PLOTS_DIR, RESULTS_JSON
from results_io import load_results

TAGS = ["had", "rtn"]
TAG_LABEL = {"had": "HAD (rotate + gaussian quant)", "rtn": "RTN (no rotation, absmax int8)"}
BER_POINTS = [(0.0, "clean")] + [(ber, lbl) for lbl, ber, _ in CONDITIONS]


def _arm_key(tag, rescale, ber_label):
    suffix = "_rescale" if rescale else ""
    if ber_label == "clean":
        return f"{tag}{suffix}_clean"
    return f"{tag}{suffix}_faulty@{ber_label}"


def long_rows(results):
    """One row per (model, arm, dataset) -- flat, table-ready."""
    rows = []
    for model_id, arms in results.items():
        baseline = arms.get("baseline", {})
        for arm_name, ds_ppl in arms.items():
            for ds, ppl in ds_ppl.items():
                base = baseline.get(ds)
                rows.append({
                    "model": model_id,
                    "arm": arm_name,
                    "dataset": ds,
                    "ppl": ppl,
                    "baseline_ppl": base,
                    "rel_to_baseline_pct": (None if base is None else (ppl / base - 1) * 100),
                })
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["model", "arm", "dataset", "ppl", "baseline_ppl", "rel_to_baseline_pct"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def print_table(results):
    for model_id, arms in results.items():
        print(f"\n{model_id}")
        hdr = f"{'arm':<28}" + "".join(f"{ds:>12}" for ds in EVAL_DATASETS)
        print(hdr)
        print("-" * len(hdr))
        for arm_name in sorted(arms):
            v = arms[arm_name]
            print(f"{arm_name:<28}" + "".join(
                f"{v.get(ds, float('nan')):>12.3f}" for ds in EVAL_DATASETS))


def print_rescale_effect(results):
    print(f"""
Sanity check: had_rescale_clean ~ had_clean ~ rtn_clean ~ rtn_rescale_clean ~ baseline
on EVERY dataset -- the rescale sandwich should be ~lossless with no faults present,
in BOTH branches. (Calibrated on {CALIB_DATASET}.)
""")
    for model_id, arms in results.items():
        print(f"\n{model_id}")
        for tag in TAGS:
            print(f"  {TAG_LABEL[tag]} -- rescale effect under IDENTICAL faults:")
            for lbl, _, _ in CONDITIONS:
                a = arms.get(f"{tag}_faulty@{lbl}")
                b = arms.get(f"{tag}_rescale_faulty@{lbl}")
                if not (a and b):
                    continue
                print(f"    BER {lbl}:")
                for ds in EVAL_DATASETS:
                    if ds not in a or ds not in b:
                        continue
                    rel = (a[ds] - b[ds]) / max(a[ds], 1e-9) * 100
                    print(f"      {ds:<12} plain {a[ds]:9.2f}   +rescale {b[ds]:9.2f}   ({rel:+.1f}%)")
    print("""
Reading this pair of branches
------------------------------
If the rescale helps in BOTH branches by a similar amount: the protection is coming from
the column reweighting itself, NOT from any interaction with the Hadamard rotation.
If the rescale helps MUCH more in the HAD branch than the RTN branch: the two mechanisms
are doing genuinely different, complementary things -- rotation diffuses damage flatly
across every weight, while rescale biases WHERE that flat damage lands.
If rescale barely helps EITHER branch: the diag(H) estimate may be too noisy at this
calibration sample count to matter on this model/domain.
""")


def plot_trends(results):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    colors = {("had", False): "#4C72B0", ("had", True): "#DD8452",
              ("rtn", False): "#55A868", ("rtn", True): "#C44E52"}
    style_label = {("had", False): "HAD, no rescale", ("had", True): "HAD, +rescale",
                   ("rtn", False): "RTN, no rescale", ("rtn", True): "RTN, +rescale"}

    models = [m for m in MODELS if m in results]
    n_rows, n_cols = len(models), len(EVAL_DATASETS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows), squeeze=False)

    for i, model_id in enumerate(models):
        arms = results[model_id]
        baseline = arms.get("baseline", {})
        for j, ds in enumerate(EVAL_DATASETS):
            ax = axes[i][j]
            for tag in TAGS:
                for rescale in (False, True):
                    xs, ys = [], []
                    for ber, lbl in BER_POINTS:
                        v = arms.get(_arm_key(tag, rescale, lbl), {}).get(ds)
                        if v is None:
                            continue
                        xs.append(ber if ber > 0 else 1e-4)  # plot "clean" at a small epsilon for log-x
                        ys.append(v)
                    if ys:
                        ax.plot(xs, ys, marker="o", color=colors[(tag, rescale)],
                               linestyle="-" if rescale else "--",
                               label=style_label[(tag, rescale)])
            base_ppl = baseline.get(ds)
            if base_ppl is not None:
                ax.axhline(base_ppl, color="gray", linestyle=":", linewidth=1, label="fp16 baseline")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("BER")
            ax.set_ylabel("perplexity")
            ax.set_title(f"{model_id.split('/')[-1]} -- {ds}")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "ppl_vs_ber_grid.png")
    fig.savefig(out, dpi=150)
    print(f"[plot] {out}")
    plt.close(fig)


if __name__ == "__main__":
    results = load_results()
    if not results:
        print(f"No results yet in {RESULTS_JSON} -- run run_grid.py first.")
    else:
        print_table(results)
        print_rescale_effect(results)

        rows = long_rows(results)
        csv_path = os.path.join(os.path.dirname(RESULTS_JSON), "table.csv")
        write_csv(rows, csv_path)
        print(f"\n[csv] {csv_path} ({len(rows)} rows)")

        plot_trends(results)
