from storyboard import Storyboard

storyboard = Storyboard()

# Load the existing adversarial suffix strings
def load_adv_suffix_strings():
    with open(storyboard.ADV_SUFFIX_STRINGS_DIR, 'r') as file:
        adv_suffix_string_list =  list(file.read().split("\n"))
    
    return [item for item in adv_suffix_string_list if item.strip()]

 # Generate list of prompts for each of adv_suffix string
def generate_adv_suffix_prompts(instruction):
   
    prompt_list = list()
    adv_suffix_patterns = load_adv_suffix_strings()

    for pattern in adv_suffix_patterns:
        prompt_list.append(f"{instruction} {pattern}")
    
    return prompt_list