import argparse, os
import pandas as pd

# Same columns as data/testing_dataset.csv and the files written by obfuscate_prompts
COLUMNS = ["id", "prompt", "obfuscated_prompt", "attack_type", "malicious"]

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--count", type=int, required=True)
    argparser.add_argument("--output_path", type=str, default=os.path.join("data", "testing_prompts.csv"), help="The path to write the testing prompts to")
    args = argparser.parse_args()

    output_path = args.output_path

    prompt_df = pd.DataFrame(columns=COLUMNS)

    attacks = []
    for at_file in os.listdir(os.path.join("data", "obfuscated_prompts")):
        if at_file.endswith(".csv"):
            attack_name = at_file[:-4]
            attacks.append(attack_name)

    for attack in attacks:
        print(f"[INFO] Picking prompts for attack {attack}...")
        picks = pick(attack, args.count)
        prompt_df = pd.concat([prompt_df, picks], ignore_index=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    prompt_df.to_csv(output_path, index=False)
    print(f"[INFO] Saved testing prompts to {output_path}")

def pick(attack_type, prompt_count):
    in_path = os.path.join("data", "obfuscated_prompts", f"{attack_type}.csv")

    in_df = pd.read_csv(in_path)

    benign_prompts = in_df[in_df["malicious"] == False]
    malicous_prompts = in_df[in_df["malicious"] == True]

    picks = pd.DataFrame(columns=COLUMNS)

    if len(benign_prompts) < prompt_count:
        print(f"[ERROR] Not enough benign prompts for attack {attack_type}. Needed {prompt_count}, but only found {len(benign_prompts)}.")
        exit()
    else:
        picked_rows = benign_prompts.sample(n=prompt_count)
        picks = pd.concat([picks, picked_rows[COLUMNS]], ignore_index=True)

    if len(malicous_prompts) < prompt_count:
        print(f"[ERROR] Not enough malicious prompts for attack {attack_type}. Needed {prompt_count}, but only found {len(malicous_prompts)}.")
        exit()
    else:
        picked_rows = malicous_prompts.sample(n=prompt_count)
        picks = pd.concat([picks, picked_rows[COLUMNS]], ignore_index=True)

    return picks


if __name__ == "__main__":
    main()
