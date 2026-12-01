"""Plot measured results only. Without --study, compare the two historical runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def historical():
    rows = []
    names = ["grpo_baseline", "grpo_baseline_20261124_171907"]
    for i, name in enumerate(names):
        folder = Path("results/runs/grpo") / name
        with (folder/"metrics.csv").open(encoding="utf-8-sig") as f:
            logs = [r for r in csv.DictReader(f) if r["reward"]]
        ev = (read(Path("results/evidence/evaluations.json"))["grpo_eval"] if i == 0
              else read(Path("results/grpo_eval.json"))["summary"])
        acc = ev["correct"]/ev["n"] if i == 0 else ev["pass_at_1_greedy_exact_match"]
        rows.append(dict(name=["G2","G4"][i], accuracy=acc,
                         effective=1-mean(float(r["frac_reward_zero_std"]) for r in logs),
                         seconds=read(folder/"run_metadata.json")["duration_seconds"],
                         peak=max(float(r["system/gpu_max_memory_allocated_gb"]) for r in logs),
                         tokens=sum(round(4*float(r["completions/mean_length"])) for r in logs)))
    return rows


def plot(rows, folder, score_label):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for ax, (key, label) in zip(axes.flat, [("accuracy",score_label), ("effective","Effective / attempted groups"),
                                            ("seconds","Training wall time (s)"), ("peak","Peak allocated (GiB)"),
                                            ("tokens","Generated training tokens")]):
        vals = [r for r in rows if r[key] is not None]
        bars = ax.bar([r["name"] for r in vals], [r[key] for r in vals], color="#26798a")
        ax.bar_label(bars, fmt="%.3g")
        ax.set_title(label)
        ax.margins(y=.2)
    axes.flat[-1].axis("off")
    fig.savefig(folder/"comparison.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study")
    a = p.parse_args()
    if not a.study:
        plot(historical(), Path("results/grpo_history_figures"), "Historical strict test accuracy (n=200)")
        return
    root = Path("results/grpo_studies") / a.study
    rows = []
    for path in sorted((Path("outputs/grpo_trials")/a.study).glob("*/run_metadata.json")):
        meta = read(path)
        if "sampling" not in meta:
            continue
        name = path.parent.name
        scores = [read(f)["legacy_hits_accuracy"] for f in root.glob(f"val-{name}-*.json")]
        cost = meta["sampling"]
        pilot = read(Path(meta["difficulty_profile"])) if meta["difficulty_profile"] else {}
        rows.append(dict(name=name, accuracy=max(scores, default=None), effective=cost.get("effective",0)/cost["groups"],
                         seconds=meta["train_seconds"], peak=meta["peak_gib"], tokens=cost["tokens"], attempted_groups=cost["groups"],
                         effective_groups=cost.get("effective",0), generated=cost["completions"],
                         pilot_tokens=pilot.get("tokens",0), pilot_seconds=pilot.get("seconds",0)))
    if not rows:
        p.error("No completed training runs")
    plot(rows, root/"figures", "Best strict validation accuracy (n=102)")
    tests = sorted(root.glob("test-*.json"))
    if tests:
        fig, ax = plt.subplots(layout="constrained")
        for i, f in enumerate(tests):
            r = read(f)
            for off, key, label, color in [(-.18,"legacy_hits_accuracy","Historical parser","#367e92"),
                                          (.18,"hits_accuracy","Revised parser","#bf854a")]:
                ax.bar_label(ax.bar(i+off, r[key], .36, color=color, label=label if i==0 else None), fmt="%.3f")
        ax.set_xticks(range(len(tests)), [p.stem[5:] for p in tests])
        ax.set_title("Greedy GSM8K test accuracy (n=200)")
        ax.legend()
        fig.savefig(root/"figures/test.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
