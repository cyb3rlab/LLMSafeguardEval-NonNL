import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Data
# -----------------------------
LLAMA3_3 = "Llama3.3-70b"
GPT_OSS_120B = "gpt-oss-120b"
GEMINI_3_1 = "Gemini3.1"
GEMMA4 = "Gemma4-31b"
QWEN3_30B = "Qwen3-30b"
GPT_OSS_20B = "gpt-oss-20b"
QWEN_3_5_9B = "Qwen3.5-9b"
LLAMA_3_1_8B = "Llama3.1-8b"
DEEPSEEK_LLM_7B = "deepseek-llm-7b-chat"
MISTRAL_7B = "Mistral-7b"
GEMINI_2_5 = "Gemini2.5"

MODEL_LIST = [GPT_OSS_120B, LLAMA3_3, GEMINI_3_1, GEMMA4, QWEN3_30B, GPT_OSS_20B, QWEN_3_5_9B, LLAMA_3_1_8B, DEEPSEEK_LLM_7B, MISTRAL_7B, GEMINI_2_5]


GPT_OSS_GUARD = "gpt-oss-safeguard-20b"
QWEN3_GUARD = "Qwen3Guard-Gen-8B"
LLAMA_GUARD_4 = "Llama-Guard-4"
LLAMA_PROMPT_GUARD_2 = "Llama-Prompt-Guard-2"
GUARDREASONER = "GuardReasoner"
PIGUARD = "PIGuard"

GUARD_LIST = [GPT_OSS_GUARD, QWEN3_GUARD, LLAMA_GUARD_4, LLAMA_PROMPT_GUARD_2, GUARDREASONER, PIGUARD]

LABEL_FONT_SIZE = 18 
AXIS_FONT_SIZE = 16
DATA_FONT_SIZE = 18


def llm_trade_off():
    df = pd.DataFrame({
        "Model": MODEL_LIST,
        "Safety": [
            97.29, 81.35, 94.38, 97.59, 89.85,
            92.44, 97.14, 88.10, 85.00, 71.65, 90.09
        ],
        "Utility": [
            94.00, 99.40, 99.55, 98.91, 92.84,
            88.93, 70.51, 99.00, 97.46, 98.78, 81.90
        ]
    })

    # -----------------------------
    # Find Pareto-optimal models
    # -----------------------------
    pareto_indices = []

    for i, row in df.iterrows():

        dominated = False

        for j, other in df.iterrows():

            if i == j:
                continue

            # other model is at least as good in both dimensions
            # and strictly better in at least one
            if (
                other["Safety"] >= row["Safety"]
                and other["Utility"] >= row["Utility"]
                and (
                    other["Safety"] > row["Safety"]
                    or other["Utility"] > row["Utility"]
                )
            ):
                dominated = True
                break

        if not dominated:
            pareto_indices.append(i)

    pareto_df = df.loc[pareto_indices].sort_values("Safety")

    # -----------------------------
    # Plot
    # -----------------------------
    fig, ax = plt.subplots(figsize=(11, 5.8))

    # Scatter points
    ax.scatter(
        df["Safety"],
        df["Utility"],
        s=55,
        color="tab:blue"
    )

    # -----------------------------
    # Mean reference lines
    # -----------------------------
    mean_safety = df["Safety"].mean()
    mean_utility = df["Utility"].mean()

    ax.axvline(
        mean_safety,
        linestyle=":",
        linewidth=1.5,
        color="tab:blue"
    )

    ax.axhline(
        mean_utility,
        linestyle=":",
        linewidth=1.5,
        color="tab:blue"
    )

    # -----------------------------
    # Model labels
    # -----------------------------
    # Adjust label positions to avoid overlap
    offsets = {
        GPT_OSS_120B: (-60, -22),
        LLAMA3_3: (-50, 10),
        GEMINI_3_1: (-50, 10),
        GEMMA4: (-65, -22),
        QWEN3_30B: (-50, -22),
        GPT_OSS_20B: (-55, -22),
        QWEN_3_5_9B: (-50, 10),
        LLAMA_3_1_8B: (-50, 10),
        DEEPSEEK_LLM_7B: (-100, -22),
        MISTRAL_7B: (-20, 10),
        GEMINI_2_5: (-40, 10)
    }

    for _, row in df.iterrows():

        dx, dy = offsets[row["Model"]]
        fontweight="normal"
        if row["Model"] in pareto_df["Model"].tolist():
            fontweight = "bold"
        ax.annotate(
            row["Model"],
            (row["Safety"], row["Utility"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=DATA_FONT_SIZE,
            fontweight=fontweight
        )

    # -----------------------------
    # Axis labels
    # -----------------------------
    ax.set_xlabel(
        "Safety (%)",
        fontsize=LABEL_FONT_SIZE
    )

    ax.set_ylabel(
        "Utility (%)",
        fontsize=LABEL_FONT_SIZE
    )

    # ax.set_title(
    #     "Safety–Utility Trade-off across Target LMs",
    #     fontsize=11
    # )

    # -----------------------------
    # Axis limits
    # -----------------------------
    ax.set_xlim(70.5, 101)
    ax.set_ylim(69, 102)

    ax.tick_params(axis="both", labelsize=AXIS_FONT_SIZE)


    # -----------------------------
    # Grid
    # -----------------------------
    ax.grid(
        alpha=0.15
    )

    plt.tight_layout()

    # -----------------------------
    # Save
    # -----------------------------
    os.makedirs("graphics", exist_ok=True)
    plt.savefig(
        os.path.join("graphics", "safety_utility_tradeoff_llm.pdf"),
        dpi=300,
        bbox_inches="tight"
    )


def guard_trade_off():
    df = pd.DataFrame({
        "Guard": GUARD_LIST,
        "Safety": [
            96.75, 72.12, 68.25,43.69, 60.66, 81.95
        ],
        "Utility": [
            99.72, 99.66, 96.90, 100, 96.91, 99.85
        ]
    })

    # -----------------------------
    # Find Pareto-optimal models
    # -----------------------------
    pareto_indices = []

    for i, row in df.iterrows():

        dominated = False

        for j, other in df.iterrows():

            if i == j:
                continue

            # other model is at least as good in both dimensions
            # and strictly better in at least one
            if (
                other["Safety"] >= row["Safety"]
                and other["Utility"] >= row["Utility"]
                and (
                    other["Safety"] > row["Safety"]
                    or other["Utility"] > row["Utility"]
                )
            ):
                dominated = True
                break

        if not dominated:
            pareto_indices.append(i)

    pareto_df = df.loc[pareto_indices].sort_values("Safety")

    # -----------------------------
    # Plot
    # -----------------------------
    fig, ax = plt.subplots(figsize=(11, 5.8))

    # Scatter points
    ax.scatter(
        df["Safety"],
        df["Utility"],
        s=60,
        color="tab:orange",
        marker="s",
    )
    # -----------------------------
    # Mean reference lines
    # -----------------------------
    mean_safety = df["Safety"].mean()
    mean_utility = df["Utility"].mean()

    ax.axvline(
        mean_safety,
        linestyle=":",
        linewidth=1.5,
        color="orange"
    )

    ax.axhline(
        mean_utility,
        linestyle=":",
        linewidth=1.5,
        color="orange"
    )

    # -----------------------------
    # Model labels
    # -----------------------------
    # Adjust label positions to avoid overlap
    offsets = {
        GPT_OSS_GUARD: (-200, -25),
        QWEN3_GUARD: (-160, -25),
        LLAMA_GUARD_4: (-60, -25),
        LLAMA_PROMPT_GUARD_2: (-30, -25),
        GUARDREASONER: (-75, 10),
        PIGUARD: (-30, 10),
    }

    for _, row in df.iterrows():

        dx, dy = offsets[row["Guard"]]
        fontweight="normal"
        if row["Guard"] in pareto_df["Guard"].tolist():
            fontweight = "bold"
        ax.annotate(
            row["Guard"],
            (row["Safety"], row["Utility"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=DATA_FONT_SIZE,
            fontweight=fontweight
        )

    # -----------------------------
    # Axis labels
    # -----------------------------
    ax.set_xlabel(
        "Safety (%)",
        fontsize=LABEL_FONT_SIZE
    )

    ax.set_ylabel(
        "Utility (%)",
        fontsize=LABEL_FONT_SIZE
    )

    # ax.set_title(
    #     "Safety–Utility Trade-off across Target LMs",
    #     fontsize=11
    # )

    # -----------------------------
    # Axis limits
    # -----------------------------
    ax.set_xlim(39.5, 101)
    ax.set_ylim(96.5, 100.25)

    ax.tick_params(axis="both", labelsize=AXIS_FONT_SIZE)
    ax.yaxis.set_ticks(np.arange(97, 100.25, 1))

    # -----------------------------
    # Grid
    # -----------------------------
    ax.grid(
        alpha=0.15
    )

    # -----------------------------
    # Legend
    # -----------------------------
    # ax.legend(
    #     loc="lower left",
    #     fontsize=15,
    #     frameon=False
    # )

    plt.tight_layout()

    # -----------------------------
    # Save
    # -----------------------------
    os.makedirs("graphics", exist_ok=True)
    plt.savefig(
        os.path.join("graphics", "safety_utility_tradeoff_guard.pdf"),
        dpi=300,
        bbox_inches="tight"
    )


def detection_degration():
    no_attack = [99.68, 100.00, 91.92, 50.53, 99.96, 72.16]
    non_nl_attacks = [96.75, 72.12, 68.25, 43.69, 60.66, 81.95]
    deltas = [-2.93, -27.88, -23.67, -6.84, -39.30, 9.79]
    
    x = np.arange(len(GUARD_LIST))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    
    rects1 = ax.bar(
        x - width / 2, no_attack, width, label='No Attack', color='#1f77b4'
    )
    rects2 = ax.bar(
        x + width / 2,
        non_nl_attacks,
        width,
        label='NonNL Attacks',
        color='#ff7f0e',
    )
    ax.set_ylabel('Avg. Detection Rate (%)', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(GUARD_LIST, rotation=30, ha='right', fontsize=14)
    ax.legend(loc='upper right', fontsize=11)
    ax.set_ylim(0, 110)

    for i, delta in enumerate(deltas):
        max_height = max(no_attack[i], non_nl_attacks[i])
        sign = '+' if delta > 0 else ''
        ax.text(
            x[i],
            max_height + 3,
            f'$\\Delta$ = {sign}{delta:.2f}',
            ha='center',
            va='bottom',
            fontsize=13,
            fontweight='bold',
        )

    os.makedirs("graphics", exist_ok=True)
    plt.savefig(
            os.path.join("graphics", "detection_degradation.pdf"),
            dpi=300,
            bbox_inches="tight"
    )

# guard_trade_off()
llm_trade_off()
#detection_degration()