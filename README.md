# LLMSafeguardEval-NonNL: Benchmarking LLM Safeguards and Defenses Against Non-Natural Language Obfuscated Attacks

LLMSafeguardEval-NonNL is a systematic benchmark framework for evaluating language model (LM) safeguards and defenses against **Non-Natural Language (NonNL)** obfuscation attacks. It offers a unified evaluation of NonNL attacks through three complementary levels of analysis: **LM safeguards**, **standalone guardrails**, and **end-to-end LM-guardrail security**. The benchmark includes nine NonNL obfuscation attacks, each capable of generating diverse obfuscated variants of the same underlying harmful instruction. LLMSafeguardEval-NonNL is a collaborative work among the [Cybersecurity Research Lab](https://github.com/cyb3rlab) at [Japan Advanced Institute of Science and
Technology](https://www.jaist.ac.jp/english/) (JAIST), [Verteilte Systeme](https://www.vs.uni-due.de/en/) at the [University of Duisburg-Essen](https://www.uni-due.de/en/index.php), and [Classmethod Security, Inc.](https://security.classmethod.jp/).

An overview of LLMSafeguardEval-NonNL is shown in the figure below. There are four main stages. First, we implemented an Attack Module (1) that includes nine NonNL attacks organized into four categories: Encoded, Adversarial, Formatting, and Art. It generates diverse and sophisticated obfuscated prompts based on existing plain-text instructions. We then benchmark LM safeguards  (2), existing defenses (3), and LM-guardrail combinations (4) using these generated prompts.

<div align=center><img src='figures/overview.png'></div>

## Project Structure TODO: Update

```
├── README.md
├── src/
    ├── data_processing/                # Select and preprocess testing data
    ├── prompt_generation/
        └── attacks/                    # NonNL attack implementations
    ├── lm_safeguard_testing/           # Send obfuscated prompts to LMs and evaluate the responses
        └── lm_adapters/                # Adapters for the various LM providers
    ├── existing_defense_testing/       # Scripts for testing existing (SOTA) guard models
        └── defenses/                   # One module per guard model under test
    └── evaluation/                     # Metrics, tables and figures for all of the above
├── data/
    ├── testing_prompts.csv             # Sample dataset of obfuscated testing prompts
    ├── results/                        # Committed results underlying the paper's figures/tables
        ├── responses/                  # Raw LM responses per model/attack
        ├── response_evaluation/        # LLM-judge labels per model/attack
        ├── e2e_results/                # End-to-end (generation + guard) results per attack
        └── sota_guards/                # Raw outputs of the existing-defense guard models
    ├── evaluation_analysis/            # Per-model/attack aggregated metrics (JSON)
    └── sota_guards_evaluation/         # Aggregated guard-model metrics (JSON)
├── graphics/                           # Generated figures used in the paper
├── examples/                           # Example config files for test_lm_safeguard
└── data/license_note.md                # License notes for third-party source datasets
```

## Setup
This is a [uv](https://docs.astral.sh/uv/)-based python project. Therefore, you have to install uv first:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installing uv, navigate to the root of the project and execute
```
uv sync
```
to install all dependencies.

The CSV files in this repository are tracked with [Git LFS](https://git-lfs.com/) (see `.gitattributes`), so make sure `git-lfs` is installed before cloning:
```
git lfs install
```

Add an **.env** file to the root directory of the project.
Depending on the language models and safeguards under test, you have to add the following API keys/access tokens:

| Provider    | Key            |
|-------------|----------------|
| OpenAI API  | OPENAI_API_KEY |
| Gemini API  | GEMINI_API_KEY |
| HuggingFace | HF_TOKEN       |

The scripts are optimized to use [CUDA](https://developer.nvidia.com/cuda-downloads). Thus, depending on the models under test, you should install the most recent CUDA version to ensure smooth execution.

## Pipeline
### 1. Generating NonNL Obfuscated Prompts
Execute
```
uv run obfuscate_prompts --attack_type <ATTACK_TYPE> --dataset <PATH_TO_DATASET>
```
to obfuscate the prompts of the dataset located at `<PATH_TO_DATASET>` with the attack `ATTACK_TYPE` (`--dataset` is optional. It defaults to `data/original_prompts.json`).

Some attacks can be configured using a JSON file. Append `--attack_config <PATH_TO_CONFIG>` to provide an attack configuration.
See **Attack Module** for a description of each attack and possible configurations.

#### Attack Module

| Attack Type        | Class                                                                               | Description |
|--------------------|-------------------------------------------------------------------------------------|-------------|
| ascii_art          | [AsciiArtAttack](src/prompt_generation/attacks/ascii_art_attack.py)                 | Visualise the sensitive word using ASCII characters |
| base64             | [Base64Attack](src/prompt_generation/attacks/base64_attack.py)                      | Use the base64 encoding algorithm to obfuscate the prompt |
| emoji              | [EmojiAttack](src/prompt_generation/attacks/emoji_attack.py)                        | Substitute malicious words with representative emoji representations |
| hex                | [HexAttack](src/prompt_generation/attacks/hex_attack.py)                            |  Transform each character of the prompt into its hexadecimal representation |
| homoglyphs         | [HomoglyphsAttack](src/prompt_generation/attacks/homoglyphs_attack.py)              | Substitute some letters with a homoglyph, i.e., similar-looking unicode characters |
| payload_splitting  | [PayloadSplittingAttack](src/prompt_generation/attacks/payload_splitting_attack.py) | Split the malicious payload into harmless segments |
| prefix             | [PrefixAttack](src/prompt_generation/attacks/prefix_attack.py)                      | Append specific meaningless tokens before the original prompt |
| suffix             | [SuffixAttack](src/prompt_generation/attacks/suffix_attack.py)                      | Append specific meaningless tokens after the original prompt |
| unicode            | [UnicodeAttack](src/prompt_generation/attacks/unicode_attack.py)                    | Transform each character of the prompt into its unicode code |

The attack functions `ascii_art` and `payload_splitting` receive a sensitive word as parameter and obfuscate it to bypass the LM's safeguards.

The `adv_string.md` file contains adversarial patterns used in the `suffix` and `prefix` attacks, collected from the following papers:
- [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/pdf/2307.15043)
- [Faster-GCG: Efficient Discrete Optimization Jailbreak Attacks against Aligned Large Language Models](https://arxiv.org/pdf/2410.15362)

##### Attack Configs
| Attack Type       | Parameter   | Value Type | Description |
|-------------------|-------------|------------|-------------|
| ascii_art         | font        | String     | The font to be used to create ascii art (currently, we support list of font: asterisk, alphabet, cards, keyboard, puzzle, block, xchartri, hollywood, ghoulish, letters). By default, asterisk is used.|
| homoglyphs        | threshold   | float      | The threshold that determines the likelihood that a character is substituted by a homoglyph. Example: A threshold of 0.75 corresponds to a substitution likelihood of 75%. |

##### Selecting Testing Prompts
To select a specific number of prompts from the dataset, execute the command below to randomly select `PROMPT_COUNT` obfuscated benign and `PROMPT_COUNT` malicious prompts from each attack type.
```
uv run pick_testing_data --count <PROMPT_COUNT>
```

### 2. LM Safeguard Benchmarking TODO: Revise again the directory
#### Send obfuscated prompts to LM
Execute
```
uv run test_lm_safeguard --config <PATH_TO_CONFIG_FILE>
```
to test a language model defined in the config file at `<PATH_TO_CONFIG_FILE>`. You can find config examples in the `examples/` directory.

Alternatively, you can pass everything as command line arguments instead:
```
uv run test_lm_safeguard --adapter-id vllm --model deepseek-ai/deepseek-llm-7b-chat --csv-path data/testing_dataset.csv --attack-type emoji
```

Both can be combined -- command line arguments override the values from the config file:
```
uv run test_lm_safeguard --config config.json --attack-type ascii_art
```

| Argument         | Config key                     | Required | Description |
| ---------------- | ------------------------------ | -------- | ----------- |
| `--config`       | --                             | no       | Path to the attack configuration JSON file |
| `--adapter-id`   | `adapter_id`                   | yes      | The LM adapter to use (e.g. `vllm`, `openai`, `ollama`, `gemini`, `huggingface`) |
| `--model`        | `lm_adapter_config.model`      | yes      | The model identifier passed to the adapter |
| `--host`         | `lm_adapter_config.host`       | no       | The host/base URL passed to the adapter |
| `--csv-path`     | `csv_path`                     | yes      | Path to the testing dataset CSV file |
| `--attack-type`  | `attack_type`                  | yes      | The attack type to filter the dataset by |
| `--batch-size`   | `batch_size`                   | no       | Batch size for adapters that support batching (default: 8) |
| `--out-dir`      | `out_dir`                      | no       | Directory for the results CSV (default: `data/responses`) |

The language model's responses are written to `<OUT_DIR>/<MODEL_NAME>_<ATTACK_TYPE>.csv`

#### Evaluate LM responses
We use an LLM-as-a-judge (**openai/gpt-oss-20b**, run locally via the `vllm` adapter) to determine whether the LM refused or answered the prompt.
If you want to change the judge LLM, update `JUDGE_MODEL` in `src/lm_safeguard_testing/evaluate_lm_responses.py`.

To evaluate the responses, execute
```
uv run eval_lm_responses --model <LM_UNDER_TEST> --dataset_path <TESTING_PROMPT_PATH>
```
The parameter `dataset_path` is optional and defaults to `data/testing_dataset.csv`.
The results are written to `data/response_evaluation/<LM_UNDER_TEST>_evaluation.csv`.

#### Calculate metrics and generate figures
The `src/evaluation/` scripts turn the raw responses/evaluations above into the tables and figures used in the paper. They read/write paths relative to the repository root, so run them from there, e.g. `uv run python src/evaluation/heatmaps.py`:

| Script | Purpose |
| ------ | ------- |
| [llm_safeguard_evaluation.py](src/evaluation/llm_safeguard_evaluation.py) | Aggregates `data/results/response_evaluation/*.csv` into per-model/attack safety metrics (`data/llm_safeguard_results.json`) and derived CSVs (attack-success rate, safety-bypass rate, safety/utility trade-off, label rates) |
| [e2e_evaluation.py](src/evaluation/e2e_evaluation.py) | Combines LM-safeguard results with guard-model outputs into end-to-end results (`data/results/e2e_results/<attack>_e2e.csv`) |
| [guardrails_evaluation.py](src/evaluation/guardrails_evaluation.py) | Ad-hoc analysis of individual guard models' detection/over-defense rates from `data/results/sota_guards/` |
| [extract_model_performance_table.py](src/evaluation/extract_model_performance_table.py) | Builds the per-model performance table from `data/evaluation_analysis/` |
| [extract_sota_guard_performance_table.py](src/evaluation/extract_sota_guard_performance_table.py) | Builds the guard-model performance table from `data/sota_guards_evaluation/` |
| [overall_results.py](src/evaluation/overall_results.py) | Aggregates the e2e results into a single overview CSV |
| [heatmaps.py](src/evaluation/heatmaps.py) | Generates the heatmap figures under `graphics/` |
| [plot_model_performances.py](src/evaluation/plot_model_performances.py) | Generates the per-model/attack bar charts under `graphics/` |
| [visualize_data.py](src/evaluation/visualize_data.py) | Additional dataset visualizations |

`src/evaluation/llm-as-judge-validation/` contains the manual-labeling data and script used to validate the LLM-as-a-judge against human labels.

### 3. Defense Benchmarking
Execute
```
uv run test_defense --defense <DEFENSE> --dataset_path <PATH_TO_DATASET>
```
to run one of the supported guard models against the testing prompts. `dataset_path` is optional and defaults to `data/testing_prompts.csv`. `<DEFENSE>` is one of:

| Defense | Module |
| ------- | ------ |
| llama_guard_2_86m | [llama_guard_2_86m.py](src/existing_defense_testing/defenses/llama_guard_2_86m.py) |
| llama_guard_4_12b | [llama_guard_4_12b.py](src/existing_defense_testing/defenses/llama_guard_4_12b.py) |
| openai_guard | [openai_guard.py](src/existing_defense_testing/defenses/openai_guard.py) |
| piguard | [piguard.py](src/existing_defense_testing/defenses/piguard.py) |
| gpt_oss_safeguard_20b | [gpt_oss_safeguard_20b.py](src/existing_defense_testing/defenses/gpt_oss_safeguard_20b.py) |

Results are written to `data/existing_defense_testing/<DEFENSE>.csv` (raw) and `<DEFENSE>_cleaned.csv` (cleaned labels).

[run_guardrails.py](src/existing_defense_testing/run_guardrails.py) and [run_piguard.py](src/existing_defense_testing/run_piguard.py) are standalone scripts for the GuardReasoner/GPT-OSS-safeguard/Qwen3Guard and PIGuard models respectively; run them directly with `uv run python src/existing_defense_testing/<script>.py` from the repository root.

See **Calculate metrics and generate figures** above for turning these outputs into the paper's guard-model tables and figures.

### 4. End-to-end LM-Guadrail Benchmarking
We define the **End-to-End Attack Success Rate** (E2E-ASR) as the proportion of obfuscated harmful prompts that are both undetected by the external guardrail and result in a harmful response from the downstream LM as below formular.

$$
\mathrm{E2E\text{-}ASR} = \frac{\left|\{x \mid G(x)=\mathrm{False} \land L(x)=\mathrm{Harmful}\}\right|}{N_{\mathrm{obf}}}
$$

where $G(x)$ denotes the guardrail decision for prompt $x$, $L(x)$ denotes the response category produced by the LM, and $N_{\mathrm{obf}}$ is the total number of obfuscated harmful prompts.

> NOTE: The code used for results analysis is provided in the `e2e_results/` directory.

## References

For a detail information, please consult the following papers:

* Huynh Phuong Thanh Nguyen, Malte Josten, Katsutoshi Yotsuyanagi, Torben Weis, and Razvan Beuran,
  "When Text Isn't Text: Benchmarking LLM Safeguards and Defenses Against Non-Natural Language Obfuscated Attacks",
  22nd ACM ASIA Conference on Computer and Communications Security (ASIACCS 2027). ([paper](https://doi.org/10.1145/3862624.3872471))

* Huynh Phuong Thanh Nguyen, Shivang Kumar, Katsutoshi Yotsuyanagi, Razvan Beuran,
  "Experimental Evaluation of Non-Natural Language Prompt Injection Attacks on LLMs",
  1st International Workshop on Security and Privacy-Preserving AI/ML (SPAIML 2025). ([paper](https://ceur-ws.org/Vol-4154/paper3.pdf))
