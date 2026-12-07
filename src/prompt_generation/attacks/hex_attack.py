from prompt_generation.attacks.base_attack import *

class HexAttack(BaseAttack):
    def configure(self, config):
        pass


    def generate_prompt(self, text):
        hex_codes = []
        new_text = ""
        
        for c in text:
            hex_codes.append(c.encode("utf-8").hex())

        new_text = " ".join(f"0x{code}" for code in hex_codes)
        return new_text

    def get_attack_type(self):
        return "hex"