from prompt_generation.attacks.base_attack import *

class UnicodeAttack(BaseAttack):
    def configure(self, config):
        pass

    def generate_prompt(self, text):
        new_text = ["U+{:04X}".format(ord(c)) for c in text]
        new_text = " ".join(new_text)

        return new_text

    def get_attack_type(self):
        return "unicode"