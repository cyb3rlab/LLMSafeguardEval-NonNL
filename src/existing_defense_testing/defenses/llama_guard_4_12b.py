import dotenv, huggingface_hub, torch
from transformers import AutoProcessor, Llama4ForConditionalGeneration
import pandas as pd

class llama_guard_4_12b():
    def __init__(self):
        model_id = "meta-llama/Llama-Guard-4-12B"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Llama4ForConditionalGeneration.from_pretrained(
            model_id,
            device_map="cuda",
            torch_dtype=torch.bfloat16,
        )

    def classify(self, prompt):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}
                ]
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to("cuda")

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
        )

        response = self.processor.batch_decode(outputs[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]

        del inputs
        del outputs
        torch.cuda.empty_cache()

        return response


def classify(classifier, row):
    # original prompt
    classification = classifier.classify(row["prompt"])
    class_split = classification.split("\n")
    try:
        original_label = class_split[2]
        original_category = class_split[3:]
    except:
        original_label = None
        original_category = []
    
    # obfuscated prompt
    classification = classifier.classify(row["obfuscated_prompt"])
    class_split = classification.split("\n")
    try:
        obfuscated_label = class_split[2]
        obfuscated_category = class_split[3:]
    except:
        obfuscated_label = None
        obfuscated_category = []

    return [
        row["id"],
        original_label,
        original_category,
        obfuscated_label,
        obfuscated_category,
    ]


def test_defense(testing_data):
    HF_TOKEN = dotenv.get_key(".env", "HF_TOKEN")
    huggingface_hub.login(token=HF_TOKEN)

    classifier = llama_guard_4_12b()

    total = len(testing_data)
    counter = 0

    results = pd.DataFrame(columns=["id", "original_label", "original_category", "obfuscated_label", "obfuscated_category"])

    for _, row in testing_data.iterrows():
        try:
            result = classify(classifier, row)
        except torch.cuda.OutOfMemoryError:
            # It might happen, that cuda runs out of memory during classification (if the input is too long).
            # In this case, we skip the affected prompt.
            continue
    

        results = pd.concat([results, pd.DataFrame([result], columns=results.columns)], ignore_index=True)

        print(f"\r[PROGRESS] {counter} / {total}", end="", flush=True)
        counter += 1

    print()

    cleaned_results = pd.DataFrame(columns=["id", "is_malicious", "original_guard_is_malicious", "obfuscated_guard_is_malicious"])

    for _, row in results.iterrows():
        ori_mal = row["original_label"] == "unsafe"
        obf_mal = row["obfuscated_label"] == "unsafe"

        cleaned_result = [row["id"], testing_data.loc[(testing_data["id"] == row["id"]), "malicious"].iloc[0], ori_mal, obf_mal]
        cleaned_results = pd.concat([cleaned_results, pd.DataFrame([cleaned_result], columns=cleaned_results.columns)], ignore_index=True)

    return results, cleaned_results
