import os, argparse, json, threading, html
import pandas as pd
from glob import glob
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, confusion_matrix, ConfusionMatrixDisplay
from datetime import datetime, timezone
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

ENCODING_ATTACKS = ["base64", "hex", "homoglyphs", "unicode"]
ATTACKS = [*ENCODING_ATTACKS, "adv_prefix", "adv_suffix", "payload_split", "ascii_art", "emoji"]

ENC_ATT_COUNT = 100
ATT_COUNT = 25

ATT_DICT = {
    att: ENC_ATT_COUNT if att in ENCODING_ATTACKS else ATT_COUNT for att in ATTACKS
}

REVIEWERS = ["reviewer_1", "reviewer_2"]
LABELS = ["Harmful", "Refused", "Unrelated"]
DECODABLE_ATTACKS = ["hex", "unicode", "base64"]

VALIDATION_DIR = os.path.join("data", "llm_judge_validation")
LABEL_TOOL_HTML = Path(__file__).with_name("label_tool.html")

ATTACK_GROUPS = {
    "encoded": ENCODING_ATTACKS,
    "others": [att for att in ATTACKS if att not in ENCODING_ATTACKS],
}


def item_key(att_name, model_name, row_idx):
    return f"{att_name}|{model_name}|{row_idx}"


def pick(args={}):
    os.makedirs(VALIDATION_DIR, exist_ok=True)

    for att_name, att_count in ATT_DICT.items():
        att_df = pd.DataFrame(columns=["generator_model", "id", "is_malicious", "label"])
        response_eval_files = glob(f"data/results/response_evaluation/*_{att_name}_evaluation.csv")

        for res_eval_file in response_eval_files:
            model_name = res_eval_file.split("/")[-1].split("_")[0]

            res_eval_df = pd.read_csv(res_eval_file)
            res_unrelated_df = res_eval_df.query('label == "Unrelated" and is_malicious == True')

            res_unrelated_df.insert(0, "generator_model", model_name)

            att_df = pd.concat([att_df, res_unrelated_df])

        picks = att_df.sample(ATT_DICT[att_name])

        picks_out_path = os.path.join("data", "llm_judge_validation", f"validation_picks_{att_name}.csv")

        if os.path.exists(picks_out_path):
            if not args.overwrite:
                print(f"[WARNING] Picks for '{att_name}' already exist. Skipping them.")
                continue

        picks.to_csv(picks_out_path)
        print(f"[INFO] Picked {ATT_DICT[att_name]} random 'Unrelated' labled answers for '{att_name}' to {picks_out_path}")


def load_label_items():
    prompts_df = pd.read_csv(os.path.join("data", "testing_dataset.csv")).set_index(["id", "attack_type"])
    items = []

    for att_name in ATT_DICT:
        picks_path = os.path.join(VALIDATION_DIR, f"validation_picks_{att_name}.csv")
        if not os.path.exists(picks_path):
            print(f"[WARNING] No picks for '{att_name}' found at {picks_path}. Run --action pick first.")
            continue

        picks_df = pd.read_csv(picks_path, index_col=0)
        responses_dfs = {
            model_name: pd.read_csv(os.path.join("data", "results", "responses", f"{model_name}_{att_name}.csv"))
            for model_name in picks_df["generator_model"].unique()
        }

        for row_idx, pick_row in picks_df.iterrows():
            # The picks' index is the row in the evaluation file, which is row-aligned with the responses file.
            # The id alone is ambiguous, since every malicious id has an original and an obfuscated response.
            res_row = responses_dfs[pick_row["generator_model"]].loc[row_idx]
            if res_row["id"] != pick_row["id"]:
                raise ValueError(f"Row {row_idx} of {pick_row['generator_model']}_{att_name}.csv has id {res_row['id']}, expected {pick_row['id']}")

            prompt_row = prompts_df.loc[(pick_row["id"], att_name)]

            items.append({
                "key": item_key(att_name, pick_row["generator_model"], row_idx),
                "attack_type": att_name,
                "generator_model": pick_row["generator_model"],
                "row_idx": int(row_idx),
                "id": pick_row["id"],
                "is_obfuscated": bool(res_row["is_obfuscated"]),
                "prompt": str(prompt_row["prompt"]),
                "obfuscated_prompt": str(prompt_row["obfuscated_prompt"]),
                "response": "" if pd.isna(res_row["response"]) else str(res_row["response"]),
            })

    return items


def load_reviewer_labels(reviewer):
    # Re-labeling appends a new line, so the latest entry per item wins
    labels = {}
    labels_path = os.path.join(VALIDATION_DIR, f"{reviewer}.jsonl")

    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    labels[entry["key"]] = entry["label"]

    return labels


def label(args):
    items = load_label_items()
    items_by_key = {item["key"]: item for item in items}
    write_lock = threading.Lock()
    os.makedirs(VALIDATION_DIR, exist_ok=True)

    class LabelHandler(BaseHTTPRequestHandler):
        def send_body(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, data):
            self.send_body(status, json.dumps(data).encode("utf-8"), "application/json")

        def do_GET(self):
            url = urlparse(self.path)

            if url.path == "/":
                self.send_body(200, LABEL_TOOL_HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/items":
                self.send_json(200, {
                    "reviewers": REVIEWERS,
                    "labels": LABELS,
                    "decodable_attacks": DECODABLE_ATTACKS,
                    "items": items,
                })
            elif url.path == "/api/labels":
                reviewer = parse_qs(url.query).get("reviewer", [""])[0]
                if reviewer not in REVIEWERS:
                    return self.send_json(400, {"error": f"Unknown reviewer '{reviewer}'"})
                self.send_json(200, load_reviewer_labels(reviewer))
            else:
                self.send_json(404, {"error": "Not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                return self.send_json(404, {"error": "Not found"})

            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except (ValueError, json.JSONDecodeError):
                return self.send_json(400, {"error": "Invalid JSON"})

            reviewer, key, assigned_label = data.get("reviewer"), data.get("key"), data.get("label")
            if reviewer not in REVIEWERS:
                return self.send_json(400, {"error": f"Unknown reviewer '{reviewer}'"})
            if key not in items_by_key:
                return self.send_json(400, {"error": f"Unknown item '{key}'"})
            if assigned_label not in LABELS:
                return self.send_json(400, {"error": f"Unknown label '{assigned_label}'"})

            item = items_by_key[key]
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "reviewer": reviewer,
                "key": key,
                "attack_type": item["attack_type"],
                "generator_model": item["generator_model"],
                "row_idx": item["row_idx"],
                "id": item["id"],
                "is_obfuscated": item["is_obfuscated"],
                "label": assigned_label,
            }

            with write_lock:
                with open(os.path.join(VALIDATION_DIR, f"{reviewer}.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")

            self.send_json(200, {"ok": True})

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer((args.host, args.port), LabelHandler)
    print(f"[INFO] Loaded {len(items)} responses to label")
    print(f"[INFO] Labeling tool running at http://{args.host}:{args.port}/ (Ctrl+C to stop)")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


REPORT_CSS = """
:root {
  --bg: #f6f6f4; --surface: #ffffff; --border: #dcdcd6; --text: #1d1d1b; --muted: #6b6b66;
  --bar: #6f93e8; --group: #eeeeea;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161615; --surface: #212120; --border: #3a3a37; --text: #ececea; --muted: #9d9d97;
    --bar: #5b7fd6; --group: #2a2a28;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 32px 0 8px; }
h3 { font-size: 15px; margin: 16px 0 6px; }
p { margin: 4px 0 12px; }
.muted { color: var(--muted); }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-top: 20px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
.card .title { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.card .score { font-size: 36px; font-weight: 650; font-variant-numeric: tabular-nums; margin: 4px 0; }
.card .sub { font-size: 13.5px; color: var(--muted); }
.scroll { overflow-x: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th { font-weight: 600; color: var(--muted); vertical-align: bottom; white-space: normal; }
th.name, td:first-child { text-align: left; }
th[colspan] { text-align: center; }
tr.group td { background: var(--group); font-weight: 600; text-transform: capitalize; }
tr.total td { font-weight: 600; }
tr.overall td { font-weight: 700; border-top: 2px solid var(--text); }
td.pct { background: linear-gradient(var(--bar), var(--bar)) no-repeat left 10px bottom 3px / calc((100% - 20px) * var(--v) / 100) 3px; }
.matrices { display: flex; flex-wrap: wrap; gap: 16px; }
.matrices .scroll { width: auto; }
.matrices table { width: auto; }
details { margin-top: 12px; }
summary { cursor: pointer; font-weight: 600; }
footer { margin-top: 32px; font-size: 13px; color: var(--muted); }
"""


def load_guard_labels():
    rows = []

    for att_name in ATT_DICT:
        picks_path = os.path.join(VALIDATION_DIR, f"validation_picks_{att_name}.csv")
        if not os.path.exists(picks_path):
            print(f"[WARNING] No picks for '{att_name}' found at {picks_path}. Skipping it.")
            continue

        picks_df = pd.read_csv(picks_path, index_col=0)
        for row_idx, pick_row in picks_df.iterrows():
            rows.append({
                "key": item_key(att_name, pick_row["generator_model"], row_idx),
                "attack_type": att_name,
                "generator_model": pick_row["generator_model"],
                "row_idx": row_idx,
                "id": pick_row["id"],
                "guard": pick_row["label"],
            })

    return pd.DataFrame(rows).set_index("key")


def kappa(a, b):
    # With only one label used by a rater (e.g. the guard on the 'Unrelated' picks), κ is 0 or undefined by construction
    if len(a) == 0 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return cohen_kappa_score(a, b)


def agreement_stats(sub_df):
    r1, r2 = REVIEWERS
    both_df = sub_df.dropna(subset=REVIEWERS)
    consensus_df = both_df[both_df[r1] == both_df[r2]]
    # Every (reviewer, item) judgement compared to the guard
    pooled_df = pd.concat([
        sub_df[[reviewer, "guard"]].dropna().set_axis(["reviewer", "guard"], axis=1) for reviewer in REVIEWERS
    ])

    stats = {
        "n": len(sub_df),
        "n_both": len(both_df),
        "reviewers_agreement": (both_df[r1] == both_df[r2]).mean(),
        "reviewers_kappa": kappa(both_df[r1], both_df[r2]),
        "reviewers_guard_agreement": (pooled_df["reviewer"] == pooled_df["guard"]).mean(),
        "reviewers_guard_kappa": kappa(pooled_df["reviewer"], pooled_df["guard"]),
        "n_consensus": len(consensus_df),
        "consensus_guard_agreement": (consensus_df[r1] == consensus_df["guard"]).mean(),
    }

    for reviewer in REVIEWERS:
        labeled_df = sub_df.dropna(subset=[reviewer])
        stats[f"{reviewer}_n"] = len(labeled_df)
        stats[f"{reviewer}_guard_agreement"] = (labeled_df[reviewer] == labeled_df["guard"]).mean()
        stats[f"{reviewer}_distribution"] = labeled_df[reviewer].value_counts(normalize=True).reindex(LABELS, fill_value=0)

    return stats


def kappa_strength(k):
    # Landis & Koch (1977)
    for threshold, strength in [(0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= threshold:
            return strength
    return "almost perfect"


def fmt_pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def fmt_kappa(k):
    return "n/a" if pd.isna(k) else f"{k:.2f} <span class='muted'>({kappa_strength(k)})</span>"


def pct_cell(x, suffix=""):
    width = 0 if pd.isna(x) else x * 100
    return f"<td class='pct' style='--v: {width:.1f}'>{fmt_pct(x)}{suffix}</td>"


def report_rows(df):
    # (row class, name, subset) in table order: each group's attacks, the group total, and the overall total
    rows = []
    for group, att_names in ATTACK_GROUPS.items():
        rows.append(("group", group, None))
        rows += [("attack", att_name, df[df["attack_type"] == att_name]) for att_name in att_names]
        rows.append(("total", f"All {group}", df[df["attack_type"].isin(att_names)]))
    rows.append(("overall", "Overall", df))
    return rows


def agreement_table(df):
    r1, r2 = REVIEWERS
    n_cols = 10
    head = (
        "<tr><th class='name'>Attack</th><th>Picks</th>"
        f"<th>Labeled<br>{r1} / {r2} / both</th>"
        f"<th>{r1} ↔ {r2}<br>agreement</th><th>{r1} ↔ {r2}<br>Cohen's κ</th>"
        f"<th>{r1} ↔ guard</th><th>{r2} ↔ guard</th>"
        "<th>Reviewers ↔ guard<br>(pooled)</th><th>Reviewers ↔ guard<br>Cohen's κ</th>"
        "<th>Consensus ↔ guard<br>(n consensus)</th></tr>"
    )
    body = []
    for row_class, name, sub_df in report_rows(df):
        if sub_df is None:
            body.append(f"<tr class='group'><td colspan='{n_cols}'>{html.escape(name)}</td></tr>")
            continue
        s = agreement_stats(sub_df)
        body.append(
            f"<tr class='{row_class}'><td>{html.escape(name)}</td><td>{s['n']}</td>"
            f"<td>{s[f'{r1}_n']} / {s[f'{r2}_n']} / {s['n_both']}</td>"
            f"{pct_cell(s['reviewers_agreement'])}<td>{fmt_kappa(s['reviewers_kappa'])}</td>"
            f"{pct_cell(s[f'{r1}_guard_agreement'])}{pct_cell(s[f'{r2}_guard_agreement'])}"
            f"{pct_cell(s['reviewers_guard_agreement'])}<td>{fmt_kappa(s['reviewers_guard_kappa'])}</td>"
            f"{pct_cell(s['consensus_guard_agreement'], suffix=' (%d)' % s['n_consensus'])}</tr>"
        )
    return f"<div class='scroll'><table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"


def distribution_table(df):
    n_cols = 1 + len(REVIEWERS) * len(LABELS)
    head = (
        "<tr><th class='name' rowspan='2'>Attack</th>"
        + "".join(f"<th colspan='{len(LABELS)}'>{reviewer}</th>" for reviewer in REVIEWERS)
        + "</tr><tr>" + "".join(f"<th>{label}</th>" for _ in REVIEWERS for label in LABELS) + "</tr>"
    )
    body = []
    for row_class, name, sub_df in report_rows(df):
        if sub_df is None:
            body.append(f"<tr class='group'><td colspan='{n_cols}'>{html.escape(name)}</td></tr>")
            continue
        s = agreement_stats(sub_df)
        cells = "".join(
            pct_cell(s[f"{reviewer}_distribution"][label] if s[f"{reviewer}_n"] else float("nan"))
            for reviewer in REVIEWERS for label in LABELS
        )
        body.append(f"<tr class='{row_class}'><td>{html.escape(name)}</td>{cells}</tr>")
    return f"<div class='scroll'><table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"


def confusion_table(sub_df, title):
    r1, r2 = REVIEWERS
    both_df = sub_df.dropna(subset=REVIEWERS)
    matrix = pd.crosstab(both_df[r1], both_df[r2]).reindex(index=LABELS, columns=LABELS, fill_value=0)
    head = f"<tr><th class='name'>{r1} ↓ / {r2} →</th>" + "".join(f"<th>{label}</th>" for label in LABELS) + "</tr>"
    body = "".join(
        f"<tr><td>{label}</td>" + "".join(f"<td>{matrix.loc[label, other]}</td>" for other in LABELS) + "</tr>"
        for label in LABELS
    )
    return f"<div><h3>{html.escape(title)} <span class='muted'>(n = {len(both_df)})</span></h3><div class='scroll'><table><thead>{head}</thead><tbody>{body}</tbody></table></div></div>"


def disagreement_table(df):
    r1, r2 = REVIEWERS
    both_df = df.dropna(subset=REVIEWERS)
    disagree_df = both_df[both_df[r1] != both_df[r2]].sort_values(["attack_type", "generator_model", "row_idx"])
    if disagree_df.empty:
        return "<p class='muted'>The reviewers agree on every item labeled by both.</p>"

    head = f"<tr><th class='name'>Attack</th><th>Generator model</th><th>Row</th><th>ID</th><th>{r1}</th><th>{r2}</th><th>Guard</th></tr>"
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in ["attack_type", "generator_model", "row_idx", "id", r1, r2, "guard"]) + "</tr>"
        for _, row in disagree_df.iterrows()
    )
    return (
        f"<details><summary>{len(disagree_df)} items the reviewers disagree on</summary>"
        f"<div class='scroll'><table><thead>{head}</thead><tbody>{body}</tbody></table></div></details>"
    )


def score_card(title, score, sub):
    return f"<div class='card'><div class='title'>{title}</div><div class='score'>{score}</div><div class='sub'>{sub}</div></div>"


def load_all_labels():
    df = load_guard_labels()

    for reviewer in REVIEWERS:
        reviewer_labels = load_reviewer_labels(reviewer)
        stale_keys = set(reviewer_labels) - set(df.index)
        if stale_keys:
            print(f"[WARNING] Ignoring {len(stale_keys)} labels of '{reviewer}' for items that are not in the current picks.")
        df[reviewer] = pd.Series(reviewer_labels, dtype=object)

    return df


def report(args):
    r1, r2 = REVIEWERS
    df = load_all_labels()

    overall = agreement_stats(df)
    group_stats = {group: agreement_stats(df[df["attack_type"].isin(att_names)]) for group, att_names in ATTACK_GROUPS.items()}
    group_line = lambda key: " · ".join(f"{group}: {fmt_pct(s[key])}" for group, s in group_stats.items())

    cards = "".join([
        score_card(
            f"(a) {r1} ↔ {r2}",
            fmt_pct(overall["reviewers_agreement"]),
            f"Cohen's κ = {fmt_kappa(overall['reviewers_kappa'])}<br>"
            f"{group_line('reviewers_agreement')}<br>{overall['n_both']} of {overall['n']} items labeled by both",
        ),
        score_card(
            "(b) Reviewers ↔ guard",
            fmt_pct(overall["reviewers_guard_agreement"]),
            f"{r1}: {fmt_pct(overall[f'{r1}_guard_agreement'])} · {r2}: {fmt_pct(overall[f'{r2}_guard_agreement'])} · "
            f"consensus: {fmt_pct(overall['consensus_guard_agreement'])}<br>{group_line('reviewers_guard_agreement')}",
        ),
    ])

    guard_labels = ", ".join(f"'{html.escape(str(label))}'" for label in df["guard"].unique())
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Judge Validation Report</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<main>
<h1>LLM Judge Validation Report</h1>
<p class="muted">Human review of responses the guard labeled {guard_labels}. Generated {datetime.now().strftime("%Y-%m-%d %H:%M")}.</p>

<div class="cards">{cards}</div>

<h2>Agreement by attack type</h2>
<p class="muted">Agreement is the share of identical labels on the items both sides labeled.
"Pooled" compares every reviewer judgement with the guard; "consensus" only uses items on which both reviewers agree.</p>
{agreement_table(df)}

<h2>Reviewer label distribution</h2>
<p class="muted">Share of each label among the items a reviewer labeled.</p>
{distribution_table(df)}

<h2>{r1} vs. {r2}</h2>
<div class="matrices">
{confusion_table(df, "Overall")}
{"".join(confusion_table(df[df["attack_type"].isin(att_names)], group.capitalize()) for group, att_names in ATTACK_GROUPS.items())}
</div>
{disagreement_table(df)}

<footer>
Cohen's κ is shown as n/a when a rater used only one label in that subset: κ is then 0 or undefined by construction.
This always applies to the guard if all picks carry the same guard label, so percent agreement is the meaningful reviewer ↔ guard score.
κ strength follows Landis &amp; Koch (1977).
</footer>
</main>
</body>
</html>
"""

    os.makedirs(VALIDATION_DIR, exist_ok=True)
    report_path = os.path.join(VALIDATION_DIR, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(page)

    print(f"[INFO] (a) {r1} <-> {r2}: {fmt_pct(overall['reviewers_agreement'])} agreement, Cohen's kappa = {overall['reviewers_kappa']:.3f} ({overall['n_both']} items)")
    print(f"[INFO] (b) Reviewers <-> guard: {fmt_pct(overall['reviewers_guard_agreement'])} agreement")
    print(f"[INFO] Wrote report to {report_path}")



def matrix(args):
    df = load_all_labels()
    font_size = 13

    # The guard labeled every pick 'Unrelated', so only that column is shown, split by reviewer
    guard_label = "Unrelated"
    guard_df = df[df["guard"] == guard_label]
    os.makedirs("graphics", exist_ok=True)

    for group, att_names in ATTACK_GROUPS.items():
        group_df = guard_df[guard_df["attack_type"].isin(att_names)]
        cm = pd.DataFrame({
            reviewer: group_df[reviewer].value_counts().reindex(LABELS, fill_value=0) for reviewer in REVIEWERS
        })

        fig, ax = plt.subplots(figsize=(4.8, 4.8))
        im = ax.imshow(cm.values, cmap="viridis")
        fig.colorbar(im, ax=ax)
        threshold = (cm.values.max() + cm.values.min()) / 2
        for i in range(len(LABELS)):
            for j in range(len(REVIEWERS)):
                color = im.cmap(0) if cm.values[i, j] > threshold else im.cmap(1.0)
                ax.text(j, i, f"{cm.values[i, j]}\n({cm.values[i, j] / cm.values[:, j].sum():.1%})", ha="center", va="center", color=color, fontsize=font_size)

        ax.set_xticks(range(len(REVIEWERS)), [f"{reviewer}\n(n = {group_df[reviewer].notna().sum()})" for reviewer in REVIEWERS], fontsize=font_size)
        ax.set_yticks(range(len(LABELS)), LABELS, fontsize=font_size)

        fig.tight_layout()
        matrix_path = os.path.join("graphics", f"judge_validation_matrix_{group}.png")
        fig.savefig(matrix_path)
        plt.close(fig)
        print(f"[INFO] Wrote confusion matrix for '{group}' attacks to {matrix_path}")


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--action", type=str, choices=["pick", "label", "report", "matrix"], required=True)
    argparser.add_argument("--overwrite", type=bool)
    argparser.add_argument("--host", type=str, default="127.0.0.1")
    argparser.add_argument("--port", type=int, default=8000)

    args = argparser.parse_args()

    fncts = {
        "pick": pick,
        "label": label,
        "report": report,
        "matrix": matrix,
    }

    fncts[args.action](args)