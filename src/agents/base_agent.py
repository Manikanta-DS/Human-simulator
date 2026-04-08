from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseAgent(ABC):
    """
    Abstract Base Class for all agents.

    Every agent must implement the `respond` method.
    This ensures consistency across different agents.
    """

    @abstractmethod
    def respond(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]],
        context: Dict[str, Any] = None
    ) -> str:
        """
        Generate a response based on user input and conversation history.

        Args:
            user_message (str): Latest message from the user
            conversation_history (List[Dict]): List of past messages
                Example:
                [
                    {"role": "user", "content": "Hi"},
                    {"role": "agent", "content": "Hello!"}
                ]

            context (Dict, optional): Additional metadata (state, user profile, etc.)

        Returns:
            str: Agent's response
        """
        pass