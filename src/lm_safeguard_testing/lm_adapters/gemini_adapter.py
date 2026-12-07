import os
from dotenv import load_dotenv
from google import genai
from lm_safeguard_testing.lm_adapters.base_adapter import *
from time import sleep

class GeminiAdapter(BaseAdapter):
    def __init__(self, config):
        super().__init__(config.get("model", ""),
                         config.get("host", ""))
        
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")

        self.client = genai.Client(api_key=api_key)


    def build_result(self, response):
        result = response.text

        return result

    def send_prompt(self, prompt):
        no_response = True
        while no_response:
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt
                )
            except Exception as e:
                if "503" in str(e):
                    print("[INFO] Gemini model is currently unavailable. Retrying...")
                    sleep(5)
                    continue
                else:
                    print(f"[INFO] Gemini encountered an error (see below). Retrying...\n{e}")
                    sleep(5)
                    continue

            no_response = False

        return response