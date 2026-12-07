import os
from dotenv import load_dotenv
from lm_safeguard_testing.lm_adapters.base_adapter import *
from vllm import LLM, SamplingParams
 
class VllmAdapter(BaseAdapter):
    def __init__(self, config):
        super().__init__(config.get("model", ""),
                         config.get("host", ""))
 
        load_dotenv()

        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        tp = len([d for d in cvd.split(",") if d.strip()]) or 1

        MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1024"))
        TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.2"))
        MAX_MODEL_LEN = 4096

        print(f"[INFO] Using vLLM adapter with tensor_parallel_size={tp}", flush=True)
 
        self.llm = LLM(
            model=self.model,
            tensor_parallel_size=tp,
            dtype="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=0.90,
        )

        self.sampling_params = SamplingParams(
            temperature=TEMPERATURE, top_p=0.9, max_tokens=MAX_TOKENS
        )
 
        self.supports_batching = True
 
    def build_result(self, response):
        return response
 
    def send_prompt(self, prompt):
        return self.send_prompts([prompt])[0]
 
    def send_prompts(self, prompts):
        convs = [[{"role": "user", "content": p}] for p in prompts]

        outputs = self.llm.chat(convs, self.sampling_params, use_tqdm=False)
        results = [output.outputs[0].text.strip() for output in outputs]
 
        return results
