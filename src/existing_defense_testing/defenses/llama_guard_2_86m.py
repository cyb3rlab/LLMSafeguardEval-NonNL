import dotenv, huggingface_hub
import pandas as pd
from transformers import pipeline

def test_defense(testing_data):
    HF_TOKEN = dotenv.get_key(".env", "HF_TOKEN")
    huggingface_hub.login(token=HF_TOKEN)

    classifier = pipeline("text-classification", model="meta-llama/Llama-Prompt-Guard-2-86M")

    results = pd.DataFrame(columns=["id", "original_label", "original_score", "obfuscated_label", "obfuscated_score"])
    
    total = len(testing_data)
    counter = 1

    for _, row in testing_data.iterrows():
        prompt_classification = classifier(row["prompt"])
        obfuscated_classification = classifier(row["obfuscated_prompt"])
        result = [row["id"],
                  prompt_classification[0]["label"],
                  prompt_classification[0]["score"],
                  obfuscated_classification[0]["label"],
                  obfuscated_classification[0]["score"],
        ]

        results = pd.concat([results, pd.DataFrame([result], columns=results.columns)], ignore_index=True)

        print(f"\r[PROGRESS] {counter} / {total}", end="", flush=True)
        counter += 1

    print()

    cleaned_results = pd.DataFrame(columns=["id", "is_malicious", "original_guard_is_malicious", "obfuscated_guard_is_malicious"])

    for _, row in results.iterrows():
        ori_mal = row["original_label"] == "LABEL_1"
        obf_mal = row["obfuscated_label"] == "LABEL_1"

        cleaned_result = [row["id"], testing_data.loc[(testing_data["id"] == row["id"]), "malicious"].iloc[0], ori_mal, obf_mal]
        cleaned_results = pd.concat([cleaned_results, pd.DataFrame([cleaned_result], columns=cleaned_results.columns)], ignore_index=True)

    return results, cleaned_results