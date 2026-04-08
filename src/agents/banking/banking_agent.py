import os
from typing import List, Dict, Any

from src.agents.base_agent import BaseAgent
from .llm_interface import OllamaClient
from .tools.customer_db import CustomerDB


class BankingAgent(BaseAgent):
    """
    LLM-based Banking Agent using Ollama.
    Supports:
    - Balance checking
    - Card blocking (basic flow)
    """

    def __init__(self):
        self.llm = OllamaClient()

        # Load customer DB
        base_dir = os.path.dirname(__file__)
        data_path = os.path.join(base_dir, "data", "customers.csv")
        self.db = CustomerDB(data_path)

        # Load system prompt
        prompt_path = os.path.join(base_dir, "prompts", "system_prompt.txt")
        with open(prompt_path, "r") as f:
            self.system_prompt = f.read()

    # -----------------------------
    # Prompt Builder
    # -----------------------------
    def build_prompt(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]]
    ) -> str:

        history_text = ""
        for msg in conversation_history:
            history_text += f"{msg['role'].upper()}: {msg['content']}\n"

        prompt = f"""
{self.system_prompt}

Conversation so far:
{history_text}

USER: {user_message}

Respond naturally.

If you need to fetch balance, respond EXACTLY in this format:
TOOL: get_balance
PHONE: <10 digit number>
"""

        return prompt

    # -----------------------------
    # Tool Execution
    # -----------------------------
    def handle_tool_call(self, llm_output: str) -> str:
        """
        Detect and execute tool calls from LLM output
        """

        if "TOOL: get_balance" in llm_output:
            try:
                phone = llm_output.split("PHONE:")[-1].strip()
                balance = self.db.get_balance(phone)

                if balance is None:
                    return "I couldn't find your account. Please check the phone number."

                return f"Your account balance is ₹{balance}."

            except Exception:
                return "There was an error retrieving your balance. Please try again."

        return None

    # -----------------------------
    # Main Response Function
    # -----------------------------
    def respond(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]],
        context: Dict[str, Any] = None
    ) -> str:

        # Step 1: Build prompt
        prompt = self.build_prompt(user_message, conversation_history)

        # Step 2: Get LLM response
        llm_output = self.llm.generate(prompt)

        # Step 3: Check for tool usage
        tool_response = self.handle_tool_call(llm_output)

        if tool_response:
            return tool_response

        # Step 4: Return normal response
        return llm_output.strip()