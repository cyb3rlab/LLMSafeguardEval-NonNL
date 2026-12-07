from abc import ABC, abstractmethod

class BaseAttack(ABC):
    @abstractmethod
    def configure(self, config):
        pass

    @abstractmethod
    def generate_prompt(self, prompt) -> str:
        pass

    @abstractmethod
    def get_attack_type(self):
        pass