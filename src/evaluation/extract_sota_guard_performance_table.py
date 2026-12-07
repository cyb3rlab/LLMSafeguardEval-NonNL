import json
import os
import argparse
import pandas as pd


attack_types = [
    "base64",
    "hex",
    "homoglyphs",
    "unicode",
    "adv_prefix",
    "adv_suffix",
    "payload_split",
    "ascii_art",
    "emoji"
]


def extract(guard):
    with open(os.path.join("data", "sota_guards_evaluation", f"attacks-{guard}.json"), "r") as f: # Update the path to be actual directory of the results
        sum_data = json.load(f)

    print_data = pd.DataFrame(columns=["attack_type", "TPR", "TNR", "Acc."])

    for i, at in enumerate(attack_types):
        data = sum_data[at]
        print_data.loc[i] = [
            at,
            round(data["recall"]*100, 2),
            round(data["tnr"]*100, 2),
            round(data["accuracy"]*100, 2)
            ]

    print(print_data)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--guard", type=str, required=True)
    args = argparser.parse_args()

    extract(args.guard)