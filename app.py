import streamlit as st
from agent import build_agent
from langchain_core.messages import HumanMessage, AIMessage

# Page config
st.set_page_config(page_title="AutoStream AI Agent", page_icon="🤖")

st.title(" AutoStream - AI Agent")
st.write("Chat with your AI Agent (Powered by Ollama + LangGraph)")

# Initialize session state
if "agent" not in st.session_state:
    with st.spinner("Loading agent..."):
        agent, _ = build_agent()  # dummy key for local model
        st.session_state.agent = agent
        st.session_state.state = {
            "messages": [],
            "intent": None,
            "lead_name": None,
            "lead_email": None,
            "lead_platform": None,
            "lead_collection_active": False,
            "lead_captured": False,
        }

# Display chat history
for msg in st.session_state.state["messages"]:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# User input
user_input = st.chat_input("Type your message...")

if user_input:
    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Add to state
    st.session_state.state["messages"].append(HumanMessage(content=user_input))

    # Run agent
    with st.spinner("Thinking..."):
        result = st.session_state.agent.invoke(st.session_state.state)
        st.session_state.state = result

    # Get latest AI response
    ai_response = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage):
            ai_response = msg.content
            break

    # Show AI response
    with st.chat_message("assistant"):
        st.markdown(ai_response)