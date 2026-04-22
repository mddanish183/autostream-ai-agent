"""
agent.py
--------
Ollama-based AutoStream conversational agent (FREE version)
"""

import logging
from typing import Annotated, TypedDict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from intent_classifier import classify_intent, Intent
from rag_pipeline import load_knowledge_base, build_text_chunks, answer_with_rag
from tools import (
    LeadData, mock_lead_capture,
    extract_email, extract_platform, next_lead_question
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# State
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: Optional[str]
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_collection_active: bool
    lead_captured: bool


# ─────────────────────────────────────────────
# Build Agent
# ─────────────────────────────────────────────

def build_agent() -> tuple:
    
    # 🔥 Ollama LLM (FREE)
    llm = ChatOllama(
        model="llama3",
        temperature=0.3
    )

    # Load knowledge base
    kb = load_knowledge_base()
    kb_chunks = build_text_chunks(kb)
    logger.info(f"[AGENT] Knowledge base loaded: {len(kb_chunks)} chunks")

    # ─────────────────────────────────────────
    # Intent Routing
    # ─────────────────────────────────────────

    def route_intent(state: AgentState) -> AgentState:
        if state.get("lead_collection_active") and not state.get("lead_captured"):
            return {**state, "intent": Intent.HIGH_INTENT}

        user_msg = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                user_msg = msg.content
                break

        if not user_msg:
            return state

        intent = classify_intent(user_msg, llm)
        return {**state, "intent": intent.value}


    # ─────────────────────────────────────────
    # Greeting
    # ─────────────────────────────────────────

    GREETING_SYSTEM = """You are Alex from AutoStream.
Give a short friendly greeting and ask how you can help."""

    def handle_greeting(state: AgentState) -> AgentState:
        response = llm.invoke([
            SystemMessage(content=GREETING_SYSTEM),
            HumanMessage(content="User greeted you")
        ])
        return {**state, "messages": [AIMessage(content=response.content.strip())]}


    # ─────────────────────────────────────────
    # RAG Inquiry
    # ─────────────────────────────────────────

    def handle_inquiry(state: AgentState) -> AgentState:
        history = []

        for msg in state["messages"][:-1]:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})

        user_msg = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                user_msg = msg.content
                break

        answer = answer_with_rag(user_msg, history, llm, kb_chunks)
        return {**state, "messages": [AIMessage(content=answer)]}


    # ─────────────────────────────────────────
    # Lead Capture
    # ─────────────────────────────────────────

    def handle_lead(state: AgentState) -> AgentState:

        if state.get("lead_captured"):
            return {
                **state,
                "messages": [AIMessage(content="You're all set! 🎉 We'll contact you soon.")]
            }

        lead = LeadData(
            name=state.get("lead_name"),
            email=state.get("lead_email"),
            platform=state.get("lead_platform"),
        )

        user_msg = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                user_msg = msg.content
                break

        # Start collection
        if not state.get("lead_collection_active"):
            return {
                **state,
                "messages": [AIMessage(content="Great! Let's get you started. What's your name?")],
                "lead_collection_active": True
            }

        # Name
        if not lead.name:
            lead.name = user_msg.strip()

        elif not lead.email:
            email = extract_email(user_msg)
            if email:
                lead.email = email
            else:
                return {
                    **state,
                    "messages": [AIMessage(content="Please provide a valid email.")]
                }

        elif not lead.platform:
            lead.platform = extract_platform(user_msg) or user_msg.strip()

        # Complete
        if lead.is_complete():
            mock_lead_capture(lead.name, lead.email, lead.platform)
            return {
                **state,
                "messages": [AIMessage(content="Lead captured successfully! 🎉")],
                "lead_name": lead.name,
                "lead_email": lead.email,
                "lead_platform": lead.platform,
                "lead_captured": True
            }

        # Ask next
        return {
            **state,
            "messages": [AIMessage(content=next_lead_question(lead))],
            "lead_name": lead.name,
            "lead_email": lead.email,
            "lead_platform": lead.platform,
        }


    # ─────────────────────────────────────────
    # Router
    # ─────────────────────────────────────────

    def intent_router(state: AgentState) -> str:
        if state.get("lead_collection_active"):
            return "handle_lead"

        intent = state.get("intent", Intent.PRODUCT_INQUIRY)

        if intent == Intent.GREETING:
            return "handle_greeting"
        elif intent == Intent.HIGH_INTENT:
            return "handle_lead"
        else:
            return "handle_inquiry"


    # ─────────────────────────────────────────
    # Graph
    # ─────────────────────────────────────────

    graph = StateGraph(AgentState)

    graph.add_node("route_intent", route_intent)
    graph.add_node("handle_greeting", handle_greeting)
    graph.add_node("handle_inquiry", handle_inquiry)
    graph.add_node("handle_lead", handle_lead)

    graph.set_entry_point("route_intent")

    graph.add_conditional_edges(
        "route_intent",
        intent_router,
        {
            "handle_greeting": "handle_greeting",
            "handle_inquiry": "handle_inquiry",
            "handle_lead": "handle_lead",
        }
    )

    graph.add_edge("handle_greeting", END)
    graph.add_edge("handle_inquiry", END)
    graph.add_edge("handle_lead", END)

    compiled = graph.compile()
    return compiled, kb_chunks