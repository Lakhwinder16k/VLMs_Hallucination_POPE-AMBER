import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA = {
    "POPE": {
        "InstructBLIP Flan": (7.40, 75.33),
        "InstructBLIP Vicuna": (15.73, 86.00),
        "LLaVA Mistral": (2.62, 76.89),
        "LLaVA Vicuna": (3.33, 79.31),
    },
    "AMBER": {
        "InstructBLIP Flan": (14.81, 74.38),
        "InstructBLIP Vicuna": (56.42, 95.12),
        "LLaVA Mistral": (12.85, 78.71),
        "LLaVA Vicuna": (22.97, 89.56),
    },
}

COLORS = {
    "InstructBLIP": "#D55E00",
    "LLaVA": "#0072B2",
}

LABEL_OFFSETS = {
    "POPE": {
        "InstructBLIP Flan": (7, -15),
        "InstructBLIP Vicuna": (7, 5),
        "LLaVA Mistral": (-32, -18),
        "LLaVA Vicuna": (8, -18),
    },
    "AMBER": {
        "InstructBLIP Flan": (7, -16),
        "InstructBLIP Vicuna": (-105, 5),
        "LLaVA Mistral": (7, 6),
        "LLaVA Vicuna": (7, 6),
    },
}


def family_of(model):
    return "InstructBLIP" if model.startswith("InstructBLIP") else "LLaVA"


def short_label(model):
    return model.replace("InstructBLIP ", "").replace("LLaVA ", "")


fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5.5),
    sharex=True,
    sharey=True,
)

for axis, (benchmark, models) in zip(axes, DATA.items()):
    for model, (fpr, recall) in models.items():
        family = family_of(model)
        is_vicuna = "Vicuna" in model

        axis.scatter(
            fpr,
            recall,
            s=180,
            color=COLORS[family],
            marker="D" if is_vicuna else "o",
            edgecolor="black",
            linewidth=1,
            zorder=3,
        )

        offset = LABEL_OFFSETS[benchmark][model]

        axis.annotate(
            short_label(model),
            (fpr, recall),
            xytext=offset,
            textcoords="offset points",
            fontsize=11,
            fontweight="bold" if is_vicuna else "normal",
        )

    # Arrows show movement from the alternative backbone to Vicuna.
    pairs = [
        ("InstructBLIP Flan", "InstructBLIP Vicuna"),
        ("LLaVA Mistral", "LLaVA Vicuna"),
    ]

    for start_model, end_model in pairs:
        start = models[start_model]
        end = models[end_model]
        family = family_of(start_model)

        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={
                "arrowstyle": "->",
                "color": COLORS[family],
                "linewidth": 2,
                "alpha": 0.75,
            },
            zorder=2,
        )

    axis.set_title(benchmark, fontsize=17, fontweight="bold")
    axis.set_xlabel("False-positive rate (%)", fontsize=13)
    axis.grid(True, linestyle="--", alpha=0.3)
    axis.set_xlim(0, 60)
    axis.set_ylim(70, 100)

axes[0].set_ylabel("Recall (%)", fontsize=13)

# Preferred direction: lower FPR and higher recall.
axes[0].annotate(
    "Preferred direction",
    xy=(2, 98),
    xytext=(17, 93),
    arrowprops={
        "arrowstyle": "->",
        "color": "black",
        "linewidth": 1.5,
    },
    fontsize=11,
    fontstyle="italic",
)

legend_items = [
    Line2D(
        [0], [0],
        marker="o",
        color="w",
        label="InstructBLIP",
        markerfacecolor=COLORS["InstructBLIP"],
        markeredgecolor="black",
        markersize=10,
    ),
    Line2D(
        [0], [0],
        marker="o",
        color="w",
        label="LLaVA-1.6",
        markerfacecolor=COLORS["LLaVA"],
        markeredgecolor="black",
        markersize=10,
    ),
    Line2D(
        [0], [0],
        marker="o",
        color="black",
        label="Alternative backbone",
        linestyle="None",
        markerfacecolor="white",
        markersize=9,
    ),
    Line2D(
        [0], [0],
        marker="D",
        color="black",
        label="Vicuna backbone",
        linestyle="None",
        markerfacecolor="white",
        markersize=9,
    ),
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=11,
    bbox_to_anchor=(0.5, 0.045),
)

fig.suptitle(
    "Hallucination–Recall Trade-off Across VLM Variants",
    fontsize=19,
    fontweight="bold",
)

fig.text(
    0.5,
    0.015,
    "Arrows show the change from Flan/Mistral to Vicuna within each family.",
    ha="center",
    fontsize=10,
)

plt.tight_layout(rect=[0, 0.14, 1, 0.92])

plt.savefig(
    "recall_vs_fpr.png",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    "recall_vs_fpr.svg",
    bbox_inches="tight",
)

plt.show()