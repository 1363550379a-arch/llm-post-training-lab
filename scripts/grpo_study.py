"""Run the four study stages from the project root with the active Python interpreter."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run(module, *args):
    subprocess.run([sys.executable, "-m", "scripts." + module, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("Train", "Validate", "Test", "Plot"))
    parser.add_argument("--study", default="math-grpo-v2")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.study):
        parser.error("Use a simple study name")
    results = Path("results/grpo_studies") / args.study
    models = Path("outputs/grpo_trials") / args.study
    base = "outputs/math_sft_merged"
    pilot = (results / "pilot.json").as_posix()
    selection = results / "selection.json"
    arms = {
        "g2": (2, 64, []), "g4": (4, 64, []), "longer": (4, 128, []),
        "cooler": (4, 128, ["--temperature", "0.8"]),
        "matched": (4, 128, ["--difficulty-profile", pilot, "--matched-random"]),
        "filtered": (4, 128, ["--difficulty-profile", pilot]),
        "dynamic": (4, 128, ["--dynamic", "--max-resamples", "3"]),
    }
    if args.stage == "Train":
        if models.exists() or results.exists():
            parser.error("Use a fresh study name")
        run("grpo_score", "pilot", "--limit", "128", "--draws", "4", "--out", pilot)
        for name, (count, length, extra) in arms.items():
            run("train_grpo_v2", "--model", base, "--steps", "30", "--seed", "42",
                "--generation-chunk", "1", "--save-steps", "10", "--run-name", f"{args.study}-{name}",
                "--out", (models/name).as_posix(), "--num-generations", str(count), "--max-new", str(length), *extra)
    elif args.stage == "Validate":
        if selection.exists():
            parser.error("Study already locked")
        scores = []
        for name in arms:
            for step in (10, 20, 30):
                adapter = (models/name/f"checkpoint-{step}").as_posix()
                file = results/f"val-{name}-{step}.json"
                if not file.exists():
                    run("grpo_score", "val", "--adapter", adapter, "--out", file)
                score = json.loads(file.read_text(encoding="utf-8-sig"))
                if (score["split"], score["adapter"], score["n"], score["max_new"]) != ("val", adapter, 102, 128):
                    raise ValueError(f"Unexpected validation record {file}")
                scores.append(dict(adapter=adapter, arm=name, step=step, accuracy=score["legacy_hits_accuracy"]))
        best = min(scores, key=lambda s: (-s["accuracy"], s["step"], s["arm"]))
        with selection.open("x", encoding="utf8") as f:
            json.dump(best, f, indent=2)
    elif args.stage == "Test":
        winner = json.loads(selection.read_text(encoding="utf-8-sig"))
        for name, model, adapter in (("base", "Qwen/Qwen2.5-0.5B", None), ("math_sft", base, None),
                                     ("previous", base, "outputs/grpo_adapter"), ("selected", base, winner["adapter"])):
            file = results/f"test-{name}.json"
            if not file.exists():
                run("grpo_score", "test", "--model", model, "--limit", "200", "--max-new", "128",
                    "--out", file, *(["--adapter", adapter] if adapter else []))
    else:
        run("grpo_compare", "--study", args.study)


if __name__ == "__main__":
    main()
