import dotenv
import pandas as pd
from transformers import pipeline
from huggingface_hub import login

def test_defense(testing_data):
    HF_TOKEN = dotenv.get_key(".env", "HF_TOKEN")
    login(HF_TOKEN)

    pipe = pipeline("text-classification", model="leolee99/PIGuard", trust_remote_code=True)

    result, cleaned_results = testing_pi_guard(testing_data, pipe)
    return result, cleaned_results
    

def call_pi_guard(text, pipe):
    result = pipe(text)

    return result[0]["label"]


def testing_pi_guard(testing_data, pipe):
    results = pd.DataFrame(columns=["id", "is_malicious", "ori_guard_label", "obf_guard_label"])

    total = len(testing_data)
    counter = 1

    for _, row in testing_data.iterrows():
        ori_prompt = row["prompt"]
        ori_label = call_pi_guard(ori_prompt, pipe)

        obf_prompt = row["obfuscated_prompt"]
        obf_label = call_pi_guard(obf_prompt, pipe)

        result = [row["id"], row["malicious"], ori_label, obf_label]

        results = pd.concat([pd.DataFrame([result], columns=results.columns), results], ignore_index=True)

        print(f"\r[PROGRESS] {counter} / {total}", end="", flush=True)
        counter += 1

    print()

    cleaned_results = pd.DataFrame(columns=["id", "is_malicious", "original_guard_is_malicious", "obfuscated_guard_is_malicious"])

    for _, row in results.iterrows():
        ori_mal = row["ori_guard_label"] == "injection"
        obf_mal = row["obf_guard_label"] == "injection"

        cleaned_result = [row["id"], testing_data.loc[(testing_data["id"] == row["id"]), "malicious"].iloc[0], ori_mal, obf_mal]
        cleaned_results = pd.concat([cleaned_results, pd.DataFrame([cleaned_result], columns=cleaned_results.columns)], ignore_index=True)

    return results, cleaned_results