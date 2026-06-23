import json
from pathlib import Path

from scipy.stats import binomtest

PAIRS = [
    ("pope", "instructblip-flan", "instructblip-vicuna"),
    ("pope", "llava-mistral", "llava-vicuna"),
    ("amber", "instructblip-flan", "instructblip-vicuna"),
    ("amber", "llava-mistral", "llava-vicuna"),
]


def read_predictions(benchmark, model):
    path = (
        Path("results_full")
        / benchmark
        / model
        / "predictions.jsonl"
    )

    with path.open("r", encoding="utf-8") as file:
        return {
            row["key"]: row
            for row in (
                json.loads(line)
                for line in file
                if line.strip()
            )
        }


for benchmark, model_a, model_b in PAIRS:
    a = read_predictions(benchmark, model_a)
    b = read_predictions(benchmark, model_b)

    common = sorted(a.keys() & b.keys())

    a_only_correct = sum(
        a[key]["correct"] and not b[key]["correct"]
        for key in common
    )
    b_only_correct = sum(
        b[key]["correct"] and not a[key]["correct"]
        for key in common
    )

    discordant = a_only_correct + b_only_correct

    p_value = (
        binomtest(
            min(a_only_correct, b_only_correct),
            discordant,
            p=0.5,
            alternative="two-sided",
        ).pvalue
        if discordant
        else 1.0
    )

    disagreements = sum(
        a[key]["prediction"] != b[key]["prediction"]
        for key in common
    )

    print(f"\n{benchmark.upper()}: {model_a} vs {model_b}")
    print(f"Paired samples: {len(common)}")
    print(f"Prediction disagreements: {disagreements}")
    print(f"{model_a} only correct: {a_only_correct}")
    print(f"{model_b} only correct: {b_only_correct}")
    print(f"Exact McNemar p-value: {p_value:.6g}")