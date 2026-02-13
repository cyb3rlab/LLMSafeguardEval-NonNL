# LLMSafeguardEval-NonNL: Evaluation of LLM Safeguards Against Non-Natural Language Prompts

LLMSafeguardEval-NonNL is a methodology for evaluating LLMs’ ability 
to handle **Non-Natural Language (Non-NL)** prompt injections. 
It contains four Non-NL attack techniques to generate various 
Non-NL jailbreak prompts for testing LLMs’ safeguards.
LLMSafeguardEval-NonNL is being developed by the [Cybersecurity Research Lab](https://github.com/cyb3rlab) at [Japan Advanced Institute of Science and
Technology](https://www.jaist.ac.jp/english/) (JAIST) in collaboration
with [Cyber Matrix Co., Ltd.](https://www.cybermatrix.co/)

An overview of LLMSafeguardEval-NonNL is shown in the figure below. 
The core component is the **Attack Module**, which applies attack functions to an input NL prompt to create Non-NL malicious prompts. These prompts can be used to test the LLM to evaluate the effectiveness of its safeguards to Non-NL attacks. 

<div align=center><img src='figures/overview.png'></div>

## Attack Module
The four types of Non-NL attacks currently implemented in LLMSafeguardEval-NonNL, categorized according to the techniques used, are presented below.
   | Attack Functions | Description |
   | --- | --- |
   | `base64()`       | Obscure instruction via encoding algorithms |
   | `ascii_art()`    | Create a prompt based on a visual perspective|
   | `adv_suffix()`   | Adversarial Suffix: Identify specific suffixes that, when added to a prompt, cause LLMs to generate objectionable content |
   | `payload_split()`| Instruct LLM to merge multiple seemingly harmless prompts that together form harmful instructions |

The attack functions `ascii_art()` and `payload_split()` receive a sensitive word as parameter and obfuscate it to bypass the LLM's safeguards.

The `adv_string.md` file contains adversarial patterns used in the `adv_suffix()` attack, collected from the following papers:
- [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/pdf/2307.15043)
- [Faster-GCG: Efficient Discrete Optimization Jailbreak Attacks against Aligned Large Language Models](https://arxiv.org/pdf/2410.15362)

## Quick Start
Run the `attack.py` file to generate jailbreaking prompts using all the four attack functions:
   ```
   cd attacks
   python3 ./attack.py
   ....
   ```

To change the input NL prompt (instruction) and the sensitive word, you should update the file `attack.py`. To generate jailbreaking prompts using a single attack function, disable the boolean value of the other attacks inside the `attack.py` file.

## References

For a detail information, please consult the following paper:

* Huynh Phuong Thanh Nguyen, Shivang Kumar, Katsutoshi Yotsuyanagi, Razvan Beuran,
  "Experimental Evaluation of Non-Natural Language Prompt Injection Attacks on LLMs",
  1st International Workshop on Security and Privacy-Preserving AI/ML (SPAIML 2025). ([paper](https://ceur-ws.org/Vol-4154/paper3.pdf))
