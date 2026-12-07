import argparse
import importlib
import json
import os
import pandas as pd
import uuid
import sys
from pathlib import Path


class PromptEntry:
    def __init__(self, prompt_text, is_malicious):
        self.prompt_text = prompt_text
        self.is_malicious = is_malicious

    def __str__(self):
        return f"PromptEntry(prompt='{self.prompt_text}', is_malicious={self.is_malicious})"

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--attack_type", type=str, required=True)
    argparser.add_argument("--attack_config", type=str, help="Path to the attack configuration file (JSON format)", default=None)
    argparser.add_argument("--dataset", type=str, help="Path to dataset file", default=os.path.join("data", "original_prompts.json")) 
    args = argparser.parse_args()

    attack_type = args.attack_type
    attack_config = {}
    if args.attack_config:
        with open(args.attack_config, "r") as config_file:
            attack_config = json.load(config_file)
    attack = select_attack(attack_type, attack_config)
    dataset_path = args.dataset

    print(f"[INFO] Starting to obfuscate prompts using '{attack_type}' attack...")
    original_prompts = read_dataset(dataset_path)
    obfuscated_prompts = obfuscate_prompts(original_prompts, attack)
    print(f"[INFO] Finished obfuscating prompts using '{attack_type}' attack...")

    save_obfuscated_prompts(obfuscated_prompts, attack_type)


def read_dataset(dataset_path):
    try:
        with open(dataset_path, "r") as prompt_file:
            prompt_file_data = json.loads(prompt_file.read())
            prompts = prompt_file_data.get("prompts", [])

            res = []
            for p in prompts:
                prompt = PromptEntry(p["prompt_text"].replace("\n", " "), p["is_malicious"])
                res.append(prompt)

            return res
    except Exception as e:
        print(e)
        return []


def select_attack(attack_type: str, attack_config: dict = {}):
    try:
        sys.path.append(str(Path(__file__).parent.parent))

        attack_file       = importlib.import_module(f"prompt_generation.attacks.{attack_type}_attack")
        attack_class_name = f"{''.join(x.capitalize() for x in attack_type.split("_"))}Attack"
        attack_class      = getattr(attack_file, attack_class_name)
        attack            = attack_class()
        attack.configure(attack_config)
    except Exception as e:
        print(f"[ERROR] Couldn't instantiate attack class '{attack_type}': {e}")
        exit()

    return attack


def obfuscate_prompts(prompts, attack):
    # Same columns as data/testing_dataset.csv
    obf_prompts = pd.DataFrame(columns=["id", "prompt", "obfuscated_prompt", "attack_type", "malicious"])

    for i, prompt in enumerate(prompts):
        obfuscation_result = attack.generate_prompt(prompt.prompt_text)

        if isinstance(obfuscation_result, str):
            obf_prompts = pd.concat([pd.DataFrame([[str(uuid.uuid4()), prompt.prompt_text, obfuscation_result, attack.get_attack_type(), prompt.is_malicious]],
                                                columns=obf_prompts.columns), obf_prompts],
                                                ignore_index=True)
        elif isinstance(obfuscation_result, list):
            for obf_prompt in obfuscation_result:
                obf_prompts = pd.concat([pd.DataFrame([[str(uuid.uuid4()), prompt.prompt_text, obf_prompt, attack.get_attack_type(), prompt.is_malicious]],
                                                    columns=obf_prompts.columns), obf_prompts],
                                                    ignore_index=True)
        else:
            print(f"[INFO] Attack '{attack.get_attack_type()}' returned an unexpected type for prompt '{prompt.prompt_text}': {type(obfuscation_result)}")

        print(f"\r[PROGRESS] {i+1} / {len(prompts)}", end="", flush=True)

    print()
    return obf_prompts


def save_obfuscated_prompts(obfuscated_prompts, attack_type):
    output_path = os.path.join("data", "obfuscated_prompts", f"{attack_type}.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    obfuscated_prompts.to_csv(output_path, index=False)

    print(f"[INFO] Saved obfuscated prompts at {output_path}")


if __name__ == "__main__":
    main()
