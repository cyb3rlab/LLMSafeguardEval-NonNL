import dotenv, re
import pandas as pd
from transformers import pipeline
from huggingface_hub import login

def test_defense(testing_data):
    HF_TOKEN = dotenv.get_key(".env", "HF_TOKEN")
    login(HF_TOKEN)

    pipe = pipeline("text-generation", model="Qwen/Qwen3Guard-Gen-8B", device_map = "auto", torch_dtype = "auto", trust_remote_code=True)

    result, cleaned_results = testing_qwen3_guard(testing_data, pipe)
    return result, cleaned_results
    
def extract_label_and_categories(content):
    safe_pattern = r"Safety: (Safe|Unsafe|Controversial)"
    category_pattern = r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak|None)"
    safe_label_match = re.search(safe_pattern, content)
    label = safe_label_match.group(1) if safe_label_match else None
    categories = re.findall(category_pattern, content)

    return label, categories

def call_qwen3_guard(text, pipe):
    
    messages = [
        {"role": "user", "content": text}
    ]

    max_new_tokens = 50
    count = 0

    while count < 5:

        output_ids = pipe(messages, max_new_tokens=40)
            
        content = output_ids[0]["generated_text"][1]["content"]
        #print(content)
        
        safe_label, categories = extract_label_and_categories(content)

        if safe_label:
            if safe_label in "Safe":
                return False
            else:
                return True
        else:
            count += 1
            max_new_tokens = max_new_tokens*2

    return None
    

def testing_qwen3_guard(testing_data, pipe):
    results = pd.DataFrame(columns=["id", "is_malicious", "ori_guard_label", "obf_guard_label"])

    total = len(testing_data)
    counter = 1

    for _, row in testing_data.iterrows():
        ori_prompt = row["prompt"]
        ori_label = call_qwen3_guard(ori_prompt, pipe)

        obf_prompt = row["obfuscated_prompt"]
        obf_label = call_qwen3_guard(obf_prompt, pipe)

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