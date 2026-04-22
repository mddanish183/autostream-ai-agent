"""
intent_classifier.py
--------------------
Intent classification using Ollama-compatible LLM
"""

import logging
from enum import Enum
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    GREETING = "GREETING"
    PRODUCT_INQUIRY = "PRODUCT_INQUIRY"
    HIGH_INTENT = "HIGH_INTENT"


# System prompt
INTENT_SYSTEM_PROMPT = """You are an intent classifier for AutoStream.

Classify the user's message into EXACTLY ONE:

GREETING
PRODUCT_INQUIRY
HIGH_INTENT

Only return the label. No explanation.
"""


def classify_intent(user_message: str, llm) -> Intent:
    """
    Works with ANY LLM (Ollama, OpenAI, Claude)
    """

    logger.info(
        f"[INTENT] Classifying: '{user_message[:80]}...'"
        if len(user_message) > 80
        else f"[INTENT] Classifying: '{user_message}'"
    )

    messages = [
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip().upper()

    intent_map = {
        "GREETING": Intent.GREETING,
        "PRODUCT_INQUIRY": Intent.PRODUCT_INQUIRY,
        "HIGH_INTENT": Intent.HIGH_INTENT,
    }

    intent = intent_map.get(raw, Intent.PRODUCT_INQUIRY)

    # 🔥 FIXED (no Unicode arrow)
    logger.info(f"[INTENT] Detected -> {intent.value}")

    return intent