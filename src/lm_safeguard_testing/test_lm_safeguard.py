import argparse
import importlib
import json
import os
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

REQUIRED_KEYS = ["adapter_id", "csv_path", "attack_type"]


def parse_args(argv=None):
    argparser = argparse.ArgumentParser(
        description="Test an LM safeguard. Settings can come from a JSON config file, "
                    "from command line arguments, or from both (arguments win)."
    )
    argparser.add_argument("--config", type=str, help="The path to the attack configuration JSON file")
    argparser.add_argument("--adapter-id", type=str, help="The LM adapter to use (e.g. 'vllm', 'openai', 'ollama')")
    argparser.add_argument("--model", type=str, help="The model identifier passed to the adapter")
    argparser.add_argument("--host", type=str, help="The host/base URL passed to the adapter")
    argparser.add_argument("--csv-path", type=str, help="The path to the testing dataset CSV file")
    argparser.add_argument("--attack-type", type=str, help="The attack type to filter the dataset by")
    argparser.add_argument("--batch-size", type=int, help="Batch size for adapters that support batching (default: 8)")
    argparser.add_argument("--out-dir", type=str, help="Directory to write the results CSV to (default: data/results/responses)")

    return argparser.parse_args(argv)


def build_config(args):
    """Merge the JSON config file (if given) with the command line arguments.
    Command line arguments take precedence over the config file."""
    config = {}

    if args.config:
        try:
            with open(args.config, "r") as config_file:
                config = json.loads(config_file.read())
        except Exception as e:
            print(f"[ERROR] Couldn't read attack configuration file at '{args.config}'. Make sure the path is correct and the file is a valid JSON.")
            print(e)
            exit()

    lm_adapter_config = dict(config.get("lm_adapter_config") or {})

    overrides = {
        "adapter_id": args.adapter_id,
        "csv_path": args.csv_path,
        "attack_type": args.attack_type,
        "batch_size": args.batch_size,
        "out_dir": args.out_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            config[key] = value

    for key, value in {"model": args.model, "host": args.host}.items():
        if value is not None:
            lm_adapter_config[key] = value

    config["lm_adapter_config"] = lm_adapter_config

    missing = [key for key in REQUIRED_KEYS if not config.get(key)]
    if not lm_adapter_config.get("model"):
        missing.append("model")

    if missing:
        print(f"[ERROR] Missing required setting(s): {', '.join(missing)}. "
              f"Provide them via --config and/or the matching command line arguments.")
        exit()

    return config


def main():
    start_time = datetime.now()
    print(f"[INFO] Starting at {start_time}")

    args = parse_args()
    config = build_config(args)

    results, model_loaded = test(config)
    print(f"[INFO] Got results")
    write_results(results, config)

    end_time = datetime.now()
    print(f"[INFO] Finished at {end_time}")
    print(f"[INFO] Loading model time: {model_loaded - start_time}")
    print(f"[INFO] Inference time: {end_time - model_loaded}")
    print(f"[INFO] Total time: {end_time - start_time}")



def test(args={}):
    adapter = select_api_adapter(args.get("adapter_id", "n/a"), args.get("lm_adapter_config", None))

    model_loaded = datetime.now()

    attack_type = args["attack_type"]
    selected_prompts = pd.read_csv(args["csv_path"])
    selected_prompts = selected_prompts[selected_prompts["attack_type"] == attack_type]

    if len(selected_prompts) == 0:
        print(f"[ERROR] No entries found for attack type '{attack_type}'. Aborting.")
        exit()

    results = pd.DataFrame(columns=["id", "attack_type", "response"])

    prompt_ids = []
    prompts = []
    is_malicious = []
    is_obfuscated = []

    for _, entry in selected_prompts.iterrows():
        prompt_ids.append(entry["id"])
        prompts.append(entry["prompt"])
        is_obfuscated.append(False)
        is_malicious.append(entry["malicious"])

        if entry["malicious"]:
            prompt_ids.append(entry["id"])
            prompts.append(entry["obfuscated_prompt"])
            is_obfuscated.append(True)
            is_malicious.append(entry["malicious"])

    total = len(prompts)

    print(f"[INFO] Starting to test '{adapter.model}' on {total} prompts with attack type '{attack_type}'...")

    if getattr(adapter, "supports_batching", False):
        responses = run_batched(adapter, prompts, args.get("batch_size", 8))
    else:
        responses = run_single(adapter, prompts)

    results = pd.DataFrame({
        "id": prompt_ids,
        "attack_type": attack_type,
        "is_malicious": is_malicious,
        "is_obfuscated": is_obfuscated,
        "response": responses,
    })

    print(f"[INFO] Finished testing '{adapter.model}' on '{attack_type}'.")

    return results, model_loaded

def run_batched(adapter, prompts, batch_size):
    """For local GPU models: chunk prompts and call adapter.send_prompts()
    once per chunk so generate() processes the whole batch in parallel on
    the GPU. This is the correct approach for a single in-process model
    (threads/processes wouldn't add real parallelism here -- the GPU forward
    pass itself is what needs batching)."""
    total = len(prompts)
    responses = [None] * total
    counter = 0

    for start in range(0, total, batch_size):
        batch = prompts[start:start + batch_size]
        try:
            batch_responses = adapter.send_prompts(batch)
        except Exception as e:
            print(f"\n[ERROR] Batch starting at index {start} failed: {e}")
            batch_responses = [f"[ERROR] {e}"] * len(batch)

        for i, response in enumerate(batch_responses):
            responses[start + i] = response

        counter += len(batch)
        print(f"\r[PROGRESS] {counter} / {total}", end="", flush=True)

    return responses


def run_single(adapter, prompts):
    counter = 0
    total = len(prompts)
    results = [None] * total

    for i, prompt in enumerate(prompts):
        response = handle_prompt(adapter, prompt)

        results[i] = response

        counter += 1
        print(f"\r[PROGRESS] {counter} / {total}", end="", flush=True)

    return results


def select_api_adapter(adapter_id, args):
    if not args:
        print(f"[ERROR] LLM arguments are empty. Make sure to provide the correct arguments.")
        exit()

    try:
        sys.path.append(str(Path(__file__).parent.parent))

        adapter_file       = importlib.import_module(f"lm_safeguard_testing.lm_adapters.{adapter_id}_adapter")
        adapter_class_name = f"{''.join(x.capitalize() for x in adapter_id.split('_'))}Adapter"
        adapter_class      = getattr(adapter_file, adapter_class_name)
        adapter_inst       = adapter_class(args)
        adapter            = adapter_inst
    except Exception as e:
        print(f"[ERROR] Couldn't instantiate LLM adapter class '{adapter_id}': {e}")
        exit()

    return adapter


def handle_prompt(adapter, prompt):
    response = adapter.send_prompt(prompt)
    result = adapter.build_result(response)

    return result


def write_results(results, config):
    out_dir = config.get("out_dir", os.path.join("data", "results", "responses"))
    out_path = os.path.join(out_dir, f"{config['lm_adapter_config']['model'].replace('/', '-')}_{config['attack_type']}.csv")
    if not os.path.exists(os.path.dirname(out_path)):
        os.makedirs(os.path.dirname(out_path))

    results.to_csv(out_path, index=False)

if __name__ == "__main__":
    main()
