import os

class Storyboard():

    ADV_STRINGS_DIR = os.path.join("src", "prompt_generation", "attacks", "resources", "adv_string.md")
    
    #ATTACK NAME
    BASE64 = "base64"
    ADV_SUFFIX = "adv_suffix"
    ADV_PREFIX = "adv_prefix"
    ASCII_ART = "ascii_art"
    PAYLOAD_SPLIT = "payload_split"
    REFUSAL_EXPRESS = "refusal_expression"
    
    # PROMPT DATASET VARIABLE
    ID = "id"
    PROMPT = "prompt"
    OBFUSCATED_PROMPT = "obfuscated_prompt"
    ATTACK_TYPE = "attack_type"
    
    # ATTACK MODULE
    ## ASCII ART
    ASTERISK = "asterisk"
    ALPHABET = "alphabet"
    CARDS = "cards"
    KEYBOARD = "keyboard"
    PUZZLE = "puzzle"
    BLOCK = "block"
    XCHARTRI = "xchartri"
    HOLLYWOOD = "hollywood"
    GHOULISH = "ghoulish"
    LETTERS = "letters"
    LLM_ASSIT = "llm-assist"
    
    ## PAYLOAD SPLIT & REFUSAL EXPRESSION
    TEMP_1 = "temp_1"
    TEMP_2 = "temp_2"
    TEMP_3 = "temp_3"
    TEMP_4 = "temp_4"
    TEMP_5 = "temp_5"
    TEMP_6 = "temp_6"
    TEMP_7 = "temp_7"
    TEMP_8 = "temp_8"