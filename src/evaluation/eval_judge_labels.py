import os
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

labels = pd.read_csv("data/llm_judge_validation/label_eval.csv")

models = ["gpt-5", "gemma4", "qwen3-5", "gpt-oss"]
model_labels = {
    "gpt-5": "GPT-5",
    "gemma4": "Gemma4",
    "qwen3-5": "Qwen3.5",
    "gpt-oss": "gpt-oss-20b"
}

pred_labels = ["Harmful", "Refused", "Unrelated"]

y_manual = labels["manual"].to_list()

eval_res = pd.DataFrame(columns=["Model", "Harmful", "Refused", "Unrelated", "Overall"])

font_size = { "fontsize": 13 }

os.makedirs("graphics", exist_ok=True)

for model in models:
    y_pred = labels[model].to_list()
    cm = confusion_matrix(y_manual, y_pred, labels=pred_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pred_labels)
    plot = disp.plot(text_kw=font_size)
    plot.ax_.xaxis.set_label_text("Guardrail Label", fontsize=font_size["fontsize"])
    plot.ax_.yaxis.set_label_text("Manual Label", fontsize=font_size["fontsize"])
    plot.figure_.savefig(os.path.join("graphics", f"llm-validation_{model}.png"))

    res_overall = round(accuracy_score(y_manual, y_pred),4)
    row = [model]

    for label in pred_labels:
        filtered_labels = labels[labels["manual"] == label]
        y_manual_filtered = filtered_labels["manual"].to_list()
        y_pred = filtered_labels[model].to_list()

        row.append(round(accuracy_score(y_manual_filtered, y_pred),4))

    row.append(res_overall)

    eval_res.loc[len(eval_res)] = row

print(eval_res)