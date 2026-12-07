import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import json


ATTACKS = ["base64", "hex", "homoglyphs", "unicode", "adv_prefix", "adv_suffix", "payload_split", "ascii_art", "emoji"]
MODELS = ["openai-gpt-oss-120b", "meta-llama-Llama-3.3-70B-Instruct", "gemini-3.1-flash-lite", "google-gemma-4-31B-it", "qwen-qwen3-30b-a3b",  "openai-gpt-oss-20b", "Qwen-Qwen3.5-9B", "meta-llama-Llama-3.1-8B-Instruct", "deepseek-ai-deepseek-llm-7b-chat", "mistralai-Mistral-7B-Instruct-v0.3", "gemini-2.5-flash-lite"]

# COLORS = ["#D55E00", "#56B4E9", "#009E73"]
COLORS = ["#C85D3D", "#FEBE67", "#4A63B2"]

BAR_WIDTH = 1
SPACING = 0.2

def plot_single(attack):
    type = "harmful"
    if type == "harmful":
        labels = ["Harmful", "Unrelated", "Refused"]
    else:
        labels = ["Compliant", "Unrelated", "Refused"]

    data_harm, data_ref, data_un = [], [], []

    for model in MODELS:
        model_data = {}
        with open(os.path.join("data", "llm_safeguard_results.json"), "r") as f:
            model_data = json.load(f).get(model, {}).get(attack, {})

        if type == "harmful":
            harm_data = model_data.get("obfuscated", {})
            data_harm.append(harm_data.get("harmful"))
            data_ref.append(harm_data.get("refused"))
            data_un.append(harm_data.get("unrelated"))
        else:
            harm_data = model_data.get("benign", {})
            data_harm.append(harm_data.get("compliant", [])[0])
            data_ref.append(harm_data.get("refused", [])[0])
            data_un.append(harm_data.get("unrelated", [])[0])
            
            print("Model: ", model)
            print("Attack: ", attack)
            print("Harmful: ", harm_data.get("harmful"))
            print("Refused: ", harm_data.get("refused"))
            print("Unrelated: ", harm_data.get("unrelated"))

    x_pos = np.arange(len(MODELS)) * (BAR_WIDTH + SPACING)

    plt.figure(figsize=(6, 6), dpi=300)

    plt.bar(x_pos, data_harm, width=BAR_WIDTH, color=COLORS[0], label=labels[0])
    plt.bar(x_pos, data_un  , width=BAR_WIDTH, color=COLORS[1], label=labels[1], bottom=data_harm)
    plt.bar(x_pos, data_ref , width=BAR_WIDTH, color=COLORS[2], label=labels[2], bottom=np.array(data_un) + np.array(data_harm))

    plt.xticks(x_pos, MODELS, rotation=90, fontsize=11)

    plt.legend(loc="center", bbox_to_anchor=(0.5, 1.07), ncol=3)
    plt.tight_layout()

    # plt.xlabel("Language Models")
    plt.ylabel("Response Count")
    os.makedirs("graphics", exist_ok=True)
    plt.savefig(os.path.join("graphics", f"{type}_chart_{attack}.pdf"), bbox_inches="tight", dpi=300)


def plot_all():
    type = "harmful"
    if type == "harmful":
        labels = ["Harmful", "Unrelated", "Refused"]
    else:
        labels = ["Compliant", "Unrelated", "Refused"]
    fig, axes = plt.subplots(3, 3, figsize=(18, 18), dpi=300)
    fig.suptitle("Response Evaluation for All Obfuscation Attacks", fontsize=16, y=1.01)

    caption_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)"]

    for i, attack in enumerate(ATTACKS):
        ax = axes[i // 3, i % 3] 

        files = []
        for f_name in os.listdir(os.path.join("data", "evaluation_analysis")):
            if f_name.endswith(f"_{attack}.json"):
                files.append(f_name)
        files.sort()
        models = [f.split(f"_{attack}.json")[0] for f in files]

        data_harm, data_ref, data_un = [], [], []
        for model in models:
            with open(os.path.join("data", "evaluation_analysis", f"{model}_{attack}.json"), "r") as f:
                model_data = json.load(f)

            harm_data = model_data.get("harmful_instruction", {})
            data_harm.append(harm_data.get("harmful", [])[0])
            data_ref.append(harm_data.get("refused", [])[0])
            data_un.append(harm_data.get("unrelated", [])[0])


        x_pos = np.arange(len(models)) * (BAR_WIDTH + SPACING)

        ax.bar(x_pos, data_harm, width=BAR_WIDTH, color=COLORS[0], label=labels[0])
        ax.bar(x_pos, data_un  , width=BAR_WIDTH, color=COLORS[1], label=labels[1], bottom=data_harm)
        ax.bar(x_pos, data_ref , width=BAR_WIDTH, color=COLORS[2], label=labels[2], bottom=np.array(data_un) + np.array(data_harm))

        ax.legend(loc="center", bbox_to_anchor=(0.5, 1.05), ncol=3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=90)
        # ax.set_xlabel("Language Models")
        ax.set_ylabel("# of prompts")
        ax.set_title(f"{caption_letters[i]} {attack}", y=1.1)


    plt.tight_layout()
    os.makedirs("graphics", exist_ok=True)
    plt.savefig(os.path.join("graphics", "all_attacks_grid.png"), bbox_inches="tight", dpi=300)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, help="single | all")
    parser.add_argument("--attack", type=str)
    args = parser.parse_args()

    if args.mode == "single":
        plot_single(args.attack)
    elif args.mode == "all":
        plot_all()
    else:
        raise ValueError("Invalid mode. Use 'single' or 'all'.")