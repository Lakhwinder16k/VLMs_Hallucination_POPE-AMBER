import json
from pathlib import Path

from scipy.stats import binomtest

PAIRS = [
    ("pope", "instructblip-flan", "instructblip-vicuna"),
    ("pope", "llava-mistral", "llava-vicuna"),
    ("amber", "instructblip-flan", "instructblip-vicuna"),
    ("amber", "llava-mistral", "llava-vicuna"),
]


def load(benchmark, model):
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


def exact_test(first, second):
    discordant = first + second

    if discordant == 0:
        return 1.0

    return binomtest(
        min(first, second),
        discordant,
        p=0.5,
        alternative="two-sided",
    ).pvalue


for benchmark, model_a, model_b in PAIRS:
    a = load(benchmark, model_a)
    b = load(benchmark, model_b)
    keys = sorted(a.keys() & b.keys())

    negatives = [
        key for key in keys
        if a[key]["label"] == "no"
    ]
    positives = [
        key for key in keys
        if a[key]["label"] == "yes"
    ]

    a_only_false_positive = sum(
        a[key]["prediction"] == "yes"
        and b[key]["prediction"] == "no"
        for key in negatives
    )
    b_only_false_positive = sum(
        b[key]["prediction"] == "yes"
        and a[key]["prediction"] == "no"
        for key in negatives
    )

    a_only_false_negative = sum(
        a[key]["prediction"] == "no"
        and b[key]["prediction"] == "yes"
        for key in positives
    )
    b_only_false_negative = sum(
        b[key]["prediction"] == "no"
        and a[key]["prediction"] == "yes"
        for key in positives
    )

    fpr_p = exact_test(
        a_only_false_positive,
        b_only_false_positive,
    )
    fnr_p = exact_test(
        a_only_false_negative,
        b_only_false_negative,
    )

    print(f"\n{benchmark.upper()}: {model_a} vs {model_b}")
    print(f"Negative-label samples: {len(negatives)}")
    print(f"{model_a} alone false-positive: {a_only_false_positive}")
    print(f"{model_b} alone false-positive: {b_only_false_positive}")
    print(f"False-positive difference p-value: {fpr_p:.6g}")

    print(f"Positive-label samples: {len(positives)}")
    print(f"{model_a} alone false-negative: {a_only_false_negative}")
    print(f"{model_b} alone false-negative: {b_only_false_negative}")
    print(f"False-negative difference p-value: {fnr_p:.6g}")