from abc import ABC, abstractmethod

class BaseProvider(ABC):

    @abstractmethod
    def create_client(self):
        pass
