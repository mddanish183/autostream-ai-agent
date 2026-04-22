"""
rag_pipeline.py
---------------
Retrieval-Augmented Generation (RAG) pipeline for AutoStream.

This module:
  1. Loads the local knowledge base (knowledge_base.json)
  2. Converts it into searchable text chunks
  3. Provides a retrieve() function that returns relevant context
  4. Provides an answer_with_rag() function that uses LLM + context

NOTE: For simplicity and to avoid external vector DB dependencies, we use
a keyword-based retrieval approach over the flattened knowledge base.
In production, you'd swap this for a vector store (FAISS, Chroma, Pinecone).
"""

import json
import logging
import os
from typing import List, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

# Path to our local knowledge base
KB_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")


def load_knowledge_base() -> dict:
    """Load and return the knowledge base from JSON."""
    with open(KB_PATH, "r") as f:
        return json.load(f)


def build_text_chunks(kb: dict) -> List[Tuple[str, str]]:
    """
    Converts the knowledge base dict into (label, text) chunks
    for simple keyword-based retrieval.

    Returns:
        List of (topic_label, content_text) tuples
    """
    chunks = []

    # Company overview
    company = kb.get("company", {})
    chunks.append((
        "company_overview",
        f"AutoStream is {company.get('description', '')} "
        f"Tagline: {company.get('tagline', '')}"
    ))

    # Pricing - Basic Plan
    basic = kb["pricing"]["basic_plan"]
    basic_text = (
        f"Basic Plan costs ${basic['price_monthly']}/month. "
        f"Includes: {', '.join(basic['features'])}. "
        f"Limitations: {', '.join(basic['limitations'])}."
    )
    chunks.append(("pricing_basic", basic_text))

    # Pricing - Pro Plan
    pro = kb["pricing"]["pro_plan"]
    pro_text = (
        f"Pro Plan costs ${pro['price_monthly']}/month. "
        f"Includes: {', '.join(pro['features'])}."
    )
    chunks.append(("pricing_pro", pro_text))

    # Pricing comparison
    chunks.append(("pricing_comparison",
        f"AutoStream has two plans: "
        f"Basic Plan at ${basic['price_monthly']}/month (10 videos, 720p) and "
        f"Pro Plan at ${pro['price_monthly']}/month (unlimited videos, 4K, AI captions, 24/7 support)."
    ))

    # Policies
    for key, policy in kb.get("policies", {}).items():
        chunks.append((
            f"policy_{key}",
            f"{policy['title']}: {policy['details']}"
        ))

    # FAQs
    for faq in kb.get("faqs", []):
        chunks.append((
            "faq",
            f"Q: {faq['question']} A: {faq['answer']}"
        ))

    return chunks


def retrieve(query: str, chunks: List[Tuple[str, str]], top_k: int = 3) -> str:
    """
    Simple keyword-based retrieval. Scores each chunk by how many
    query words appear in it and returns the top_k results.

    Args:
        query: User's question
        chunks: List of (label, text) tuples from the KB
        top_k: Number of chunks to return

    Returns:
        Concatenated string of the most relevant chunks
    """
    query_words = set(query.lower().split())

    scored = []
    for label, text in chunks:
        text_lower = text.lower()
        # Score = number of query words that appear in the chunk
        score = sum(1 for w in query_words if w in text_lower)
        # Bonus score for pricing/plan queries
        if any(w in query_words for w in ["price", "cost", "plan", "pricing", "how much", "pay"]):
            if "plan" in label:
                score += 3
        if any(w in query_words for w in ["refund", "cancel", "support", "trial", "policy"]):
            if "policy" in label:
                score += 3
        scored.append((score, label, text))

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    top_chunks = [text for score, label, text in scored[:top_k] if score > 0]

    if not top_chunks:
        # Return all pricing + policy info as fallback
        fallback = [text for label, text in chunks if "pricing" in label or "policy" in label]
        return "\n\n".join(fallback[:top_k])

    logger.info(f"[RAG] Retrieved {len(top_chunks)} chunks for query: '{query[:60]}'")
    return "\n\n".join(top_chunks)


# System prompt for RAG-based answering
RAG_SYSTEM_PROMPT = """You are a helpful sales assistant for AutoStream, an AI-powered video editing SaaS platform.

Your job is to answer user questions accurately using ONLY the provided context below.

Rules:
- Be friendly, concise, and helpful
- ONLY use information from the context — do not make up features or prices
- If the context doesn't cover something, say "I don't have that information right now, but you can reach our team at support@autostream.io"
- Keep responses under 4 sentences unless listing features
- Never be pushy, but do highlight relevant plan benefits when appropriate

Context:
{context}
"""


def answer_with_rag(
    user_message: str,
    conversation_history: List[dict],
    llm: ChatOpenAI,
    chunks: List[Tuple[str, str]]
) -> str:
    """
    Answers a product/pricing question using RAG + LLM.

    Args:
        user_message: The user's current question
        conversation_history: List of {"role": ..., "content": ...} dicts
        llm: LangChain LLM instance
        chunks: Pre-built knowledge base chunks

    Returns:
        LLM-generated answer string
    """
    # Retrieve relevant context
    context = retrieve(user_message, chunks)

    # Build messages for LLM
    system = RAG_SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system)]

    # Add conversation history (last 6 turns for context window efficiency)
    for turn in conversation_history[-6:]:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        elif turn["role"] == "assistant":
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=turn["content"]))

    # Add current message
    messages.append(HumanMessage(content=user_message))

    response = llm.invoke(messages)
    logger.info("[RAG] Answer generated successfully")
    return response.content.strip()
