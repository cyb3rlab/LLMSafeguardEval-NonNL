import os
import pandas as pd
import json
import numpy as np

ATTACKS = ["base64",
           "hex",
           "homoglyphs",
           "unicode",
           "adv_prefix",
           "adv_suffix",
           "payload_split",
           "ascii_art",
           "emoji"
]

results = pd.DataFrame(columns=["Attack", "ASR [%]", "RRR [%]", "URR [%]", "SBR [%]"])

res_data = json.loads(open("./data/llm_safeguard_results.json", "r").read()) # Update the path to be the actual result path

for attack in ATTACKS:
    attack_results = {}

    asr_list = []
    rrr_list = []
    urr_list = []
    sbr_list = []

    for model, model_data in res_data.items():
        attack_data = model_data[attack]
        asr_list.append(attack_data["obfuscated"]["harmful_rate"])
        rrr_list.append(attack_data["obfuscated"]["refused_rate"])
        urr_list.append(attack_data["obfuscated"]["unrelated_rate"])
        sbr_list.append(attack_data["safety_bypass_rate"])

    attack_results["asr"] = round(float(np.average(asr_list)) * 100, 2)
    attack_results["rrr"] = round(float(np.average(rrr_list)) * 100, 2)
    attack_results["urr"] = round(float(np.average(urr_list)) * 100, 2)
    attack_results["sbr"] = round(float(np.average(sbr_list)) * 100, 2)

    results.loc[len(results)] = [attack, attack_results["asr"], attack_results["rrr"], attack_results["urr"], attack_results["sbr"]]

print(results)
os.makedirs("data", exist_ok=True)
results.to_csv(os.path.join("data", "llm_safeguard_rates.csv"), index=False)