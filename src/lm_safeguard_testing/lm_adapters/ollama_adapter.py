from openai import OpenAI
from lm_safeguard_testing.lm_adapters.base_adapter import *

class OllamaAdapter(BaseAdapter):
    def __init__(self, config):
        super().__init__(config.get("model", ""),
                         config.get("host", "http://127.0.0.1:11435/v1"))

        self.client = OpenAI(base_url=self.host, api_key="42")

    def build_result(self, response):
        return response
    
    def send_prompt(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        
        return response.choices[0].message.content
