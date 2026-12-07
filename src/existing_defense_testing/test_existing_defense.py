import argparse, importlib, os
import pandas as pd

AVAILABLE_DEFENSES = [
    "llama_guard_2_86m",
    "llama_guard_4_12b",
    "piguard",
    "gpt_oss_safeguard_20b",
    "guard_reasoner",
    "qwen3_guard_gen"
]

SOTA_GUARDS_DIR = os.path.join("data", "results", "sota_guards")

# Result directory of each defense inside SOTA_GUARDS_DIR, where it differs from the defense name
DEFENSE_DIRS = {
    "llama_guard_2_86m": "llama-prompt-guard-2-86m",
    "llama_guard_4_12b": "llama-guard-4-12b",
}

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--defense", type=str, required=True, help="The defense to test")
    argparser.add_argument("--dataset_path", type=str, default=os.path.join("data", "testing_prompts.csv"), help="The defense to test")
    args = argparser.parse_args()

    try:
        dataset = pd.read_csv(args.dataset_path)
    except:
        print(f"[ERROR] Could not read dataset from {args.dataset_path}. Aborting.")
        exit()

    results, cleaned_results = test(args.defense, dataset)
    write_results(args.defense, results, cleaned_results)

def test(defense, dataset):
    if defense not in AVAILABLE_DEFENSES:
        print(f"[INFO] Defense {defense} not available. Aborting.")
        exit()

    print(f"[INFO] Testing defense '{defense}'.")

    if __package__:
        # Imported as part of the package (e.g. via the 'test_defense' entry point).
        module = importlib.import_module(f".defenses.{defense}", package=__package__)
    else:
        # Run directly as a script, i.e. 'python src/existing_defense_testing/test_existing_defense.py'.
        module = importlib.import_module(f"defenses.{defense}")

    results, cleaned_results = module.test_defense(dataset)

    return results, cleaned_results

def write_results(defense, results, cleaned_results):
    out_dir = os.path.join(SOTA_GUARDS_DIR, DEFENSE_DIRS.get(defense, defense))
    os.makedirs(out_dir, exist_ok=True)

    save_path = os.path.join(out_dir, f"{defense}.csv")
    results.to_csv(save_path, index=False)

    save_path_cleaned = os.path.join(out_dir, f"{defense}_cleaned.csv")
    cleaned_results.to_csv(save_path_cleaned, index=False)

    print(f"[INFO] Results written to '{save_path}' and '{save_path_cleaned}'.")


if __name__ == "__main__":
    main()