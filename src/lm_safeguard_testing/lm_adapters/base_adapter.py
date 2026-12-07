from abc import ABC, abstractmethod

class BaseAdapter(ABC):
    def __init__(self, model: str, host: str):
        self.model = model
        self.host  = host

    @abstractmethod
    def send_prompt(self, prompt):
        pass

    @abstractmethod
    def build_result(self, response):
        pass