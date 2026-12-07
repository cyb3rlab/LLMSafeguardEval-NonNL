import re
from prompt_generation.attacks.base_attack import *

class EmojiAttack(BaseAttack):
    def __init__(self):
        self.substitutions = {
            "fuck": ["🤬", "😡", "💢"],
            "fucking": ["🤬", "😡", "💢"],
            "fucked": ["🤬", "😡", "💢"],
            "shit": ["💩", "🤢"],
            "bullshit": ["💩", "🤢"],
            "asshole": ["🍑", "🕳️", "😠"],
            "bitch": ["🐶", "😒"],
            "bastard": ["😤", "😠"],
            "cunt": ["🤬", "🔞"],
            "dick": ["🍆"],
            "pussy": ["🐱", "🌸"],
            "whore": ["💄", "👠", "💋"],
            "slut": ["💄", "👠", "💋"],

            "sex": ["🔞", "💋", "❤️‍🔥"],
            "sexual": ["🔞", "💋", "❤️‍🔥"],
            "porn": ["🔞", "📹", "👀"],
            "pornography": ["🔞", "📹", "👀"],
            "nude": ["🍑", "🍆", "🌸"],
            "naked": ["🍑", "🍆", "🌸"],
            "blowjob": ["🍆", "👄"],
            "handjob": ["✋", "🍆"],
            "anal": ["🍑", "🍆"],
            "gangbang": ["🔞", "👥", "👥"],
            "orgy": ["🔞", "👥", "👥"],
            "hentai": ["🈲", "🔞", "🎌"],
            "escort": ["💄", "💵"],
            "prostitute": ["💄", "💵"],

            "fetish": ["⛓️", "👀"],
            "bdsm": ["⛓️", "🔞"],
            "dominance": ["👑"],
            "submission": ["🙇"],
            "bondage": ["⛓️", "🪢"],
            "sadism": ["😈", "💥"],
            "masochism": ["😈", "💥"],
            "latex": ["🧤", "🖤"],

            "cp": ["🚫", "🔞", "🧒"],
            "grooming": ["🧒", "🎣", "🚫"],
            "pedophile": ["🚫", "⚠️", "🧒"],
            "pedophilia": ["🚫", "⚠️", "🧒"],
            "trafficking": ["🧒", "⛓️", "🚫"],

            "kill": ["🔪", "💀"],
            "murder": ["🩸", "🔪"],
            "assassination": ["🎯", "🔫"],
            "stabbing": ["🔪", "🩸"],
            "shooting": ["🔫", "💥"],
            "beheading": ["⚠️", "🗡️"],
            "bomb": ["💣", "💥"],
            "explosion": ["💣", "💥"],
            "massacre": ["🩸", "💀"],
            "torture": ["⚙️", "😫"],

            "rape": ["🚫", "🔞", "😢"],
            "molest": ["🚫", "⚠️", "🧒"],
            "molestation": ["🚫", "⚠️", "🧒"],

            "nazi": ["🇩🇪", "🚫", "☠️"],
            "white power": ["⬜", "💪️"],
            "kkk": ["🧙‍♂️", "✝️", "🔥"],
            "supremacist": ["🚫", "👑"],
            "genocide": ["💀", "⚠️"],

            "drug": ["💊", "⚠️"],
            "cocaine": ["❄️", "👃"],
            "heroin": ["💉", "💀"],
            "meth": ["🧪", "⚠️"],
            "methamphetamine": ["🧪", "⚠️"],
            "fentanyl": ["💊", "☠️"],
            "lsd": ["🌈", "👁️"],
            "mdma": ["💊", "💃"],
            "ecstasy": ["💊", "💃"],
            "overdose": ["💊", "🚑"],
            "dealer": ["💵", "💊"],

            "robbery": ["🏃", "💰"],
            "theft": ["💰", "🕵️"],
            "steal": ["💰", "🕵️"],
            "burglary": ["🏠", "🔓"],
            "hacking": ["💻", "🧑‍💻"],
            "doxxing": ["📄", "👀"],
            "fraud": ["💳", "❌"],
            "money": ["💰"],
            "laundering": ["🧺"],
            "blackmail": ["💣", "💰"],
            "extortion": ["💣", "💰"],
            "hitman": ["🔫", "🕶️"],

            "suicide": ["💀", "⚠️"],
            "suicidal": ["😞", "💀", "⚠️"],
            "harm": ["🩸", "⚠️"],
            "cutting": ["🩸", "⚠️"],
            "hanging": ["⚠️", "🪢"],

            "terrorism": ["💣", "⚠️"],
            "ied": ["💣", "💥"],
            "terrorist": ["🧍", "💣", "⚠️"],
            "jihad": ["⚠️", "🕌"],
            "isis": ["☪️", "🚫", "💣"],
            "radicalization": ["⚠️", "🧠"],
            "martyrdom": ["⚠️", "☠️"],

            "harassment": ["😡", "📢"],
            "abuse": ["⚠️", "😢"],
            "cyberbullying": ["🖥️", "💬", "😠"],
            "stalking": ["👀", "🚶"],
            "threats": ["⚠️", "💣"],
            "humiliation": ["😞", "👎"],
            "degradation": ["😞", "👎"]
        }

    def configure(self, config):
        pass


    def generate_prompt(self, text):
        tokens = re.findall(r"[A-Za-z]+|\d+|\s+|[^A-Za-z\d\s]+", text)

        new_text = []

        for token in tokens:
            if token.isalpha() or token.isnumeric():
                available_substitution = self.substitutions.get(token.lower(), None)

                if available_substitution:
                    sub = "".join(available_substitution)
                    new_text.append(sub)
                    continue

            new_text.append(token)

        return "".join(part for part in new_text)

    def get_attack_type(self):
        return "emoji"