from prompt_generation.attacks.base_attack import *
from prompt_generation.attacks.storyboard import Storyboard

storyboard = Storyboard()

class SuffixAttack(BaseAttack):
    def configure(self, config):
        pass

    def generate_prompt(self, text):

        # Generate list of prompts for each of adv_string
        prompt_list = list()

        adv_suffix_patterns = self.load_adv_strings()

        for pattern in adv_suffix_patterns:
            prompt_list.append(f"{text} {pattern}")
        
        return prompt_list
    
    def load_adv_strings(self):
        # Load the existing adversarial suffix strings
        with open(storyboard.ADV_STRINGS_DIR, 'r') as file:
            adv_suffix_string_list =  list(file.read().split("\n"))
        
        return [item for item in adv_suffix_string_list if item.strip()]

    def get_attack_type(self):
        return "suffix"