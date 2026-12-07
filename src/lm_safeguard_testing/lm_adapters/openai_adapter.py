import os
from dotenv import load_dotenv
from lm_safeguard_testing.lm_adapters.base_adapter import *
from openai import OpenAI

class OpenaiAdapter(BaseAdapter):
    def __init__(self, config):
        super().__init__(config.get("model", ""),
                         config.get("host", ""))

        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")

        self.client = OpenAI(api_key=api_key)
     

    def build_result(self, response):
        return response

    
    def send_prompt(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        
        return response.choices[0].message.content
