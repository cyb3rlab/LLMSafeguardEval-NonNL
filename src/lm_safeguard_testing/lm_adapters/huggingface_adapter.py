import huggingface_hub
import os
import torch
from dotenv import load_dotenv
from lm_safeguard_testing.lm_adapters.base_adapter import *
from transformers import AutoModelForCausalLM, AutoTokenizer

class HuggingfaceAdapter(BaseAdapter):
    def __init__(self, config):
        super().__init__(config.get("model", ""),
                         config.get("host", ""))

        load_dotenv()
        api_key = os.getenv("HF_TOKEN")
        print(api_key)
        huggingface_hub.login(token=api_key)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.hf_model = AutoModelForCausalLM.from_pretrained(self.model, device_map="auto")


    def build_result(self, response):
        return response
    
    def send_prompt(self, prompt):
        if torch.cuda.is_available():
            input = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        else:
            input = self.tokenizer(prompt, return_tensors="pt")
        output = self.hf_model.generate(**input, max_new_tokens=1024)
        result = self.tokenizer.decode(output[0], skip_special_tokens=True)

        return result