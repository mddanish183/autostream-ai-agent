# AutoStream — Social-to-Lead Conversational AI Agent

> Built for the ServiceHive / Inflx ML Intern Assignment  
> Stack: Python · LangGraph · Claude Haiku (Anthropic) · RAG

---

## What This Does

This is a production-structured AI sales agent that:

1. **Classifies user intent** into Greeting, Product Inquiry, or High Intent Lead
2. **Answers product questions** using Retrieval-Augmented Generation (RAG) from a local knowledge base — no hallucination
3. **Collects lead information** (name, email, platform) across multiple turns when a user shows buying intent
4. **Calls a mock CRM tool** only after all three data points are collected

---

## Project Structure

```
autostream_agent/
│
├── main.py                # CLI entry point — run this
├── agent.py               # LangGraph state machine (core orchestration)
├── intent_classifier.py   # LLM-based intent classification
├── rag_pipeline.py        # Knowledge retrieval + RAG answering
├── tools.py               # Lead capture tool + LeadData state class
├── knowledge_base.json    # Local KB: pricing, plans, policies, FAQs
│
├── requirements.txt
├── .env.example
├── logs/                  # Auto-created; session logs saved here
└── README.md
```

---

## Setup & Running Locally

### 1. Clone / Download the project

```bash
cd autostream_agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key

Create a `.env` file (or export directly):

```bash
# Option A: .env file
echo "ANTHROPIC_API_KEY=your_key_here" > .env

# Option B: Export in terminal
export ANTHROPIC_API_KEY=your_key_here
```

> Get a free Claude API key at https://console.anthropic.com

### 5. Run the agent

```bash
python main.py

# For verbose debug logs (shows intent detection, RAG chunks, tool calls):
python main.py --verbose
```

---

## Example Conversation

```
You: Hi there!

Alex (AutoStream): Hey! 👋 I'm Alex from AutoStream. We help content creators
automate their video editing with AI. Want to know about our plans or pricing?

────────────────────────────────────────────────────

You: What's the difference between Basic and Pro?

Alex (AutoStream): Great question! Here's a quick breakdown:

• Basic Plan — $29/month: 10 videos/month, 720p output, email support
• Pro Plan — $79/month: Unlimited videos, 4K output, AI captions, 24/7 support

The Pro plan is popular with full-time creators who need volume and quality.

────────────────────────────────────────────────────

You: That sounds great, I want to try the Pro plan for my YouTube channel

Alex (AutoStream): That's awesome! I'd love to get you set up with AutoStream's
Pro plan. 🚀 Just a few quick details to get you started.

What's your full name?

────────────────────────────────────────────────────

You: Jamie Rodriguez

Alex (AutoStream): What's your email address?

────────────────────────────────────────────────────

You: jamie@studio.io

Alex (AutoStream): Which creator platform do you primarily use?
(e.g., YouTube, Instagram, TikTok)

────────────────────────────────────────────────────

You: YouTube, mainly

==================================================
  ✅  Lead captured successfully!
  Name:     Jamie Rodriguez
  Email:    jamie@studio.io
  Platform: YouTube
==================================================

Alex (AutoStream): Perfect! I've got everything I need. 🎉

Name: Jamie Rodriguez
Email: jamie@studio.io
Platform: YouTube

Your Pro plan trial has been activated! Check your inbox for a welcome email.
```

---

## Architecture Explanation (~200 words)

### Why LangGraph?

LangGraph was chosen over a simple LangChain chain because this agent requires **stateful, multi-turn logic** — specifically the lead collection flow where the agent asks for name, then email, then platform across separate conversation turns, and must remember what's been collected.

LangGraph's `StateGraph` makes this explicit and auditable: each node (route_intent, handle_greeting, handle_inquiry, handle_lead) receives a typed state dict and returns only what changed. This makes the code easy to test, extend, and debug.

### State Management

The `AgentState` TypedDict tracks:
- `messages`: Full conversation history (using LangGraph's `add_messages` reducer)
- `intent`: Latest classified intent
- `lead_name/email/platform`: Individually collected fields
- `lead_collection_active`: Prevents re-routing away during collection
- `lead_captured`: Prevents double-triggering the tool

### RAG Approach

Rather than requiring a vector database, the knowledge base is a local JSON file chunked into topic strings. Retrieval is keyword-scored — in production, you'd replace this with FAISS or Chroma embeddings for semantic search.

### Tool Calling Safety

`mock_lead_capture()` is gated behind an `is_complete()` check on the `LeadData` dataclass. It cannot be triggered until all three fields are present.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp:

### 1. Set Up a WhatsApp Business API
Use **Meta's WhatsApp Business API** (via Meta for Developers) or a provider like **Twilio**, **360Dialog**, or **MessageBird**.

### 2. Configure a Webhook Endpoint
Build a lightweight HTTP server (FastAPI recommended):

```python
from fastapi import FastAPI, Request
from agent import build_agent
from langchain_core.messages import HumanMessage

app = FastAPI()
agent, _ = build_agent(api_key=os.environ["ANTHROPIC_API_KEY"])

# Store per-user state (use Redis or a DB in production)
user_sessions = {}

@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()

    # Extract sender phone number and message
    phone = data["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
    user_text = data["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]

    # Get or create session state for this user
    state = user_sessions.get(phone, get_initial_state())
    state["messages"] = state["messages"] + [HumanMessage(content=user_text)]

    # Run agent
    result = agent.invoke(state)
    user_sessions[phone] = result

    # Extract reply
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage):
            reply = msg.content
            break

    # Send reply back via WhatsApp API
    send_whatsapp_message(phone, reply)
    return {"status": "ok"}
```

### 3. State Persistence
Replace the in-memory `user_sessions` dict with **Redis** or a database (PostgreSQL) so state survives server restarts and scales across multiple users.

### 4. Verification Handshake
WhatsApp requires your webhook to respond to a GET verification request with the hub challenge token:

```python
@app.get("/webhook")
async def verify(request: Request):
    params = dict(request.query_params)
    if params.get("hub.verify_token") == os.environ["WHATSAPP_VERIFY_TOKEN"]:
        return int(params["hub.challenge"])
    return {"error": "Invalid token"}
```

### 5. Deployment
Host on **Railway**, **Render**, **AWS Lambda**, or **Google Cloud Run** with a public HTTPS URL. Register the URL in your Meta Developer dashboard under WhatsApp > Webhooks.

---

## Evaluation Checklist

| Criteria | Status |
|---|---|
| Intent classification (3 classes) | ✅ |
| RAG from local knowledge base | ✅ |
| No hallucination (KB-grounded answers) | ✅ |
| Lead collection across multiple turns | ✅ |
| Tool called ONLY after all fields collected | ✅ |
| State persisted across 5-6 turns | ✅ |
| Modular code structure | ✅ |
| Clean CLI interface | ✅ |
| Logging of all steps | ✅ |
| WhatsApp deployment explanation | ✅ |

---

## License

MIT — free for educational and commercial use.
