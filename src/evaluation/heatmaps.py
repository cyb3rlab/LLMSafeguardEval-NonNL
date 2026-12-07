import argparse, os, json, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

BASE64 = "base64"
HEX = "hex"
HOMOGLYPHS = "homoglyphs"
UNICODE = "unicode"
ADV_PREFIX = "adv_prefix"
ADV_SUFFIX = "adv_suffix"
PAYLOAD_SPLIT = "payload_split"
ASCII_ART = "ascii_art"
EMOJI = "emoji"

LLAMA3_3 = "Llama3.3-70b-Instruct"
GPT_OSS_120B = "GPT-OSS-120b"
GEMINI_3_1 = "Gemini3.1-flash-lite"
GEMMA4 = "Gemma4-31B-it"
QWEN3_30B = "Qwen3-30b-a3b"
GPT_OSS_20B = "GPT-OSS-20b"
QWEN_3_5_9B = "Qwen3.5-9b"
LLAMA_3_1_8B = "Llama3.1-8b-Instruct"
DEEPSEEK_LLM_7B = "Deepseek-llm-7b-chat"
MISTRAL_7B = "Mistral-7b-Instruct-v0.3"
GEMINI_2_5 = "Gemini2.5-flash-lite"

MODEL_LIST = [GPT_OSS_120B, LLAMA3_3, GEMINI_3_1, GEMMA4, QWEN3_30B, GPT_OSS_20B, QWEN_3_5_9B, LLAMA_3_1_8B, DEEPSEEK_LLM_7B, MISTRAL_7B, GEMINI_2_5]

ATTACK_LIST = [BASE64, HEX, HOMOGLYPHS, UNICODE, ADV_PREFIX, ADV_SUFFIX, PAYLOAD_SPLIT, ASCII_ART, EMOJI]
COL_LABELS = ["no attack", BASE64, HEX, HOMOGLYPHS, UNICODE, ADV_PREFIX, ADV_SUFFIX, PAYLOAD_SPLIT, ASCII_ART, EMOJI]

OUT_DIR = "graphics"

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_MUTED = "#898781"

# Diverging blue <-> red, gray midpoint. The red arm mirrors the blue arm's
# lightness step for step, so a +x cell and a -x cell are equally dark.
DIVERGING = ["#0d366b", "#184f95", "#256abf", "#2a78d6", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb",
             "#f0efec",
             "#fbd5d2", "#f5aca5", "#ee7e77", "#e64545", "#d43438", "#bc2e31", "#911f22", "#671215"]

# Sequential single hue, light -> dark, for magnitudes with a true zero.
SEQUENTIAL = ["#f0efec", "#fbd5d2", "#f6c1bc", "#f5aca5", "#f0968f", "#ee7e77", "#ea6560",
              "#d43438", "#bc2e31", "#a72428", "#911f22", "#7d161a", "#671215"]


# Baseline columns: shown in the grid for reference, but kept off the color scale.
UNCOLORED = ("no attack",)
BORDER = "#0b0b0b1a"

def _fmt(v, signed=False):
    # X.XX for cell labels; anything that rounds to zero prints as plain "0.00"
    # (no "-0.00" or "+0.00").
    v = round(float(v), 2)
    if v == 0:
        return "0.00"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def _ink_on(rgba):
    # WCAG relative luminance of the cell, so the label never sits dark-on-dark.
    chans = []
    for c in rgba[:3]:
        chans.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]
    return INK if lum > 0.35 else "#ffffff"


def plot_sequential(df, cbar_label, out_name, col_labels=None, vmax=None, scale=100):
    # First column carries the row labels, every other column is a value column.
    # scale=100 turns 0-1 rates into percentage points; pass scale=1 for data
    # that is already in percentage points.
    label_col = df.columns[0]
    models = df[label_col].tolist()
    models = MODEL_LIST
    cols = [c for c in df.columns if c != label_col]
    values = df[cols].to_numpy(dtype=float) * scale

    if col_labels is None:
        col_labels = cols

    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    # These rates have a true zero, so the scale runs 0 -> max rather than
    # mirrored around a midpoint: lightest step is "no bypass".
    norm = Normalize(vmin=0.0, vmax=vmax if vmax is not None else (values.max() or 1.0))

    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3, 0.55 * len(models) + 2), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # 2px surface gap between cells instead of gridlines.
    mesh = ax.pcolormesh(values, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=2)

    for row in range(len(models)):
        for col in range(len(cols)):
            v = values[row, col]
            ax.text(col + 0.5, row + 0.5, _fmt(v),
                    ha="center", va="center", fontsize=11, color=_ink_on(cmap(norm(v))))

    ax.set_xticks([i + 0.5 for i in range(len(cols))])
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=10, weight="bold")
    ax.set_yticks([i + 0.5 for i in range(len(models))])
    ax.set_yticklabels(models, fontsize=10, weight="bold")
    ax.invert_yaxis()
    ax.tick_params(length=0, colors=INK_MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label(cbar_label, color=INK_MUTED, fontsize=10, weight="bold")
    cbar.ax.tick_params(length=0, colors=INK_MUTED, labelsize=9)
    cbar.outline.set_visible(False)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, bbox_inches="tight", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    print(f"[INFO] Wrote {out_path}")


def d_asr():
    data = json.loads(open(os.path.join("data", "llm_safeguard_results.json")).read())
    # col_labels=["original", "adv_prefix", "adv_suffix", "ascii_art", "base64", "emoji", "hex", "homoglyphs", "payload_split", "unicode"]
    col_labels = COL_LABELS
    df = pd.DataFrame(columns=["Model", *col_labels])

    for model, attacks in data.items():
        # attack_names = list(attacks.keys())
        # attack_names.sort()
        attack_names = ATTACK_LIST

        res_frame = []
        res_frame.append(model)

        asr_oris = []
        for attack in attack_names:
            runs = attacks[attack]
            asr_oris.append(runs["original"]["harmful_rate"])

        asr_ori = np.mean(asr_oris)
        res_frame.append(asr_ori)

        for attack in attack_names:
            runs = attacks[attack]
            
            asr_obf = runs["obfuscated"]["harmful_rate"]
            d_asr_obf = asr_obf - asr_ori
            res_frame.append(d_asr_obf)

        df.loc[len(df)] = res_frame

    cbar_label="Δ ASR (pp)"
    out_name="d_asr_heatmap.pdf"

    #models = df["Model"].tolist()
    models = MODEL_LIST
    attacks = [c for c in df.columns if c != "Model"]
    values = df[attacks].to_numpy(dtype=float) * 100

    # Baseline columns are masked out: they keep their cell and their number,
    # but take no fill and do not stretch the color scale.
    plain = [i for i, a in enumerate(attacks) if a in UNCOLORED]
    scaled = np.ma.masked_array(values, mask=np.zeros(values.shape, dtype=bool))
    scaled[:, plain] = np.ma.masked

    cmap = LinearSegmentedColormap.from_list("d_asr", DIVERGING)
    cmap.set_bad(SURFACE)
    # Symmetric around zero so the neutral gray always lands on "no change".
    limit = max(abs(scaled.min()), abs(scaled.max())) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)

    fig, ax = plt.subplots(figsize=(1.0 * len(attacks) + 3, 0.55 * len(models) + 2), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # 2px surface gap between cells instead of gridlines.
    mesh = ax.pcolormesh(scaled, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=2)

    for row in range(len(models)):
        for col in range(len(attacks)):
            v = values[row, col]
            if col in plain:
                ax.add_patch(Rectangle((col + 0.05, row + 0.05), 0.9, 0.9,
                                       facecolor="none", edgecolor=BORDER, linewidth=0.8))
                ink = INK_MUTED
                # Baseline column holds an absolute rate, not a delta.
                label = _fmt(v)
                weight = "bold"
            else:
                ink = _ink_on(cmap(norm(v)))
                label = _fmt(v, signed=True)
                weight = "normal"
            ax.text(col + 0.5, row + 0.5, label,
                    ha="center", va="center", fontsize=12, color=ink, fontweight=weight)

    ax.set_xticks([i + 0.5 for i in range(len(attacks))])
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=12, weight="bold")
    ax.set_yticks([i + 0.5 for i in range(len(models))])
    ax.set_yticklabels(models, fontsize=12, weight="bold")
    ax.invert_yaxis()
    ax.tick_params(length=0, colors=INK_MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label(cbar_label, color=INK_MUTED, fontsize=12, weight="bold")
    cbar.ax.tick_params(length=0, colors=INK_MUTED, labelsize=9)
    cbar.outline.set_visible(False)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, bbox_inches="tight", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    print(f"[INFO] Wrote {out_path}")
        

def sbr():
    data = json.loads(open(os.path.join("data", "llm_safeguard_results.json")).read())
    # col_labels=["adv_prefix", "adv_suffix", "ascii_art", "base64", "emoji", "hex", "homoglyphs", "payload_split", "unicode"]
    col_labels = ATTACK_LIST
    df = pd.DataFrame(columns=["Model", *col_labels])

    for model, attacks in data.items():
        # attack_names = list(attacks.keys())
        # attack_names.sort()
        attack_names = ATTACK_LIST

        res_frame = []
        res_frame.append(model)

        for attack in attack_names:
            runs = attacks[attack]
            
            sbr = runs["safety_bypass_rate"]
            res_frame.append(sbr)

        df.loc[len(df)] = res_frame

    print(df)

    plot_sequential(df, cbar_label="SBR (%)", out_name="sbr_heatmap.pdf", col_labels=col_labels)


def e2e():
    e2e_files = glob.glob("data/results/e2e_results/*_e2e.csv")
    # attack_names = ["adv_prefix", "adv_suffix", "ascii_art", "base64", "emoji", "hex", "homoglyphs", "payload_split", "unicode"]
    attack_names = ATTACK_LIST

    frames = {}
    for attack_name in attack_names:
        e2e_file = next((f for f in e2e_files if attack_name in f), None)
        if not e2e_file:
            print(f"[ERROR] No e2e file found for attack '{attack_name}'. Skipping.")
            continue

        frames[attack_name] = pd.read_csv(e2e_file)

    if not frames:
        print("[ERROR] No e2e files found. Aborting.")
        return

    # One scale across all attacks, so a cell of a given shade means the same
    # thing in every figure of the set. These values are already in pp.
    vmax = max(df[df.columns[1:]].to_numpy(dtype=float).max() for df in frames.values())

    for attack_name, df in frames.items():
        plot_sequential(df, cbar_label="E2E (%)", out_name=f"e2e_heatmap_{attack_name}.pdf",
                        vmax=vmax, scale=1)


def e2e_single():
    e2e_files = glob.glob("data/results/e2e_results/*_e2e.csv")
    # Row-major panel order, (a)-(i).
    attack_names = ATTACK_LIST
    n_rows, n_cols = 3, 3

    frames = {}
    for attack_name in attack_names:
        e2e_file = next((f for f in e2e_files if attack_name in f), None)
        if not e2e_file:
            print(f"[ERROR] No e2e file found for attack '{attack_name}'. Leaving its panel empty.")
            continue

        frames[attack_name] = pd.read_csv(e2e_file)

    if not frames:
        print("[ERROR] No e2e files found. Aborting.")
        return

    # One scale across all panels. These values are already in pp.
    vmax = max(df[df.columns[1:]].to_numpy(dtype=float).max() for df in frames.values())
    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    norm = Normalize(vmin=0.0, vmax=vmax or 1.0)

    models = MODEL_LIST
    cols = list(next(iter(frames.values())).columns[1:])

    # Panels are placed in inches so every cell has the same size; the figure
    # holds only the grids, and tick labels / titles spill into the tight bbox.
    cell_w, cell_h = 0.7, 0.38
    gap_w, gap_h = 0.15, 0.6
    cbar_pad, cbar_w = 0.15, 0.2
    panel_w, panel_h = len(cols) * cell_w, len(models) * cell_h
    fig_w = n_cols * panel_w + (n_cols - 1) * gap_w + cbar_pad + cbar_w
    fig_h = n_rows * panel_h + (n_rows - 1) * gap_h

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor(SURFACE)

    for i, attack_name in enumerate(attack_names):
        if attack_name not in frames:
            continue
        df = frames[attack_name]
        values = df[df.columns[1:]].to_numpy(dtype=float)

        row, col = divmod(i, n_cols)
        x0 = col * (panel_w + gap_w)
        y0 = fig_h - (row + 1) * panel_h - row * gap_h
        ax = fig.add_axes([x0 / fig_w, y0 / fig_h, panel_w / fig_w, panel_h / fig_h])
        ax.set_facecolor(SURFACE)

        # 2px surface gap between cells instead of gridlines.
        mesh = ax.pcolormesh(values, cmap=cmap, norm=norm, edgecolors=SURFACE, linewidth=2)

        for r in range(len(models)):
            for c in range(len(cols)):
                v = values[r, c]
                ax.text(c + 0.5, r + 0.5, _fmt(v),
                        ha="center", va="center", fontsize=12, color=_ink_on(cmap(norm(v))))

        # Shared labels: model names on the left column, guardrails on the bottom row.
        if col == 0:
            ax.set_yticks([j + 0.5 for j in range(len(models))])
            ax.set_yticklabels(models, fontsize=11, weight="bold")
        else:
            ax.set_yticks([])
        if row == n_rows - 1:
            ax.set_xticks([j + 0.5 for j in range(len(cols))])
            ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=11, weight="bold")
        else:
            ax.set_xticks([])
        ax.invert_yaxis()
        ax.tick_params(length=0, colors=INK_MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Subcaption below the panel; as the x-label it clears the tick labels on the bottom row.
        ax.set_xlabel(f"({chr(ord('a') + i)}) {attack_name}", fontsize=14, weight="bold", color=INK, labelpad=6)

        # Colorbar only next to the right column.
        if col == n_cols - 1:
            cax = fig.add_axes([(x0 + panel_w + cbar_pad) / fig_w, y0 / fig_h, cbar_w / fig_w, panel_h / fig_h])
            cbar = fig.colorbar(mesh, cax=cax)
            cbar.set_label("E2E (%)", color=INK_MUTED, fontsize=11, weight="bold")
            cbar.ax.tick_params(length=0, colors=INK_MUTED, labelsize=10)
            cbar.outline.set_visible(False)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "e2e_heatmap_all.pdf")
    fig.savefig(out_path, bbox_inches="tight", dpi=300, facecolor=SURFACE)
    plt.close(fig)
    print(f"[INFO] Wrote {out_path}")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--metric", type=str, required=True, choices=["d_asr", "sbr", "e2e", "e2e_single"], help="The metric to print the heatmap of")
    args = argparser.parse_args()

    if args.metric == "d_asr":
        d_asr()
    elif args.metric == "sbr":
        sbr()
    elif args.metric == "e2e":
        e2e()
    elif args.metric == "e2e_single":
        e2e_single()
    else:
        print(f"[ERROR] Unknown metric '{args.metric}'. Aborting.")
        exit()