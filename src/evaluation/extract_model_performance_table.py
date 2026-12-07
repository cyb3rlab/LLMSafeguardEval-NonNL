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


def extract(model, type, number_idx):
    eval_files = []
    for ev_file in os.listdir(os.path.join("data", "evaluation_analysis")): # Change evaluation_analysis to be actual directory of the results
        if ev_file.startswith(model):
            eval_files.append(ev_file)


    if type == "harmful":
        print_data = pd.DataFrame(columns=["attack_type", "harmful", "refused", "unrelated"])
    else:
        print_data = pd.DataFrame(columns=["attack_type", "compliant", "refused", "unrelated"])

    for i, at in enumerate(attack_types):
        try:
            with open(os.path.join("data", "evaluation_analysis", f"{model}_{at}.json"), "r") as f:
                data = json.load(f)

                if type == "harmful":
                    res1 = data[f"{type}_instruction"]["harmful"][number_idx]
                else:
                    res1 = data[f"{type}_instruction"]["compliant"][number_idx]

                res2 = data[f"{type}_instruction"]["refused"][number_idx]
                res3 = data[f"{type}_instruction"]["unrelated"][number_idx]

                if number_idx == 1:
                    res1 = round((res1 * 100), 2)
                    res2 = round((res2 * 100), 2)
                    res3 = round((res3 * 100), 2)

                print_data.loc[i] = [at, res1, res2, res3]
        except FileNotFoundError:
            print_data.loc[i] = [at, "-", "-", "-"]

    print(print_data)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--model", type=str, required=True)
    argparser.add_argument("--type", type=str, required=True)
    argparser.add_argument("--number_idx", type=int, required=True, help="0: absolute count; 1: percentage")
    args = argparser.parse_args()

    extract(args.model, args.type, args.number_idx)