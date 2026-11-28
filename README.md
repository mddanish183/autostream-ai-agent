# 🚀 AutoStream AI Agent

An AI-powered conversational lead-generation agent that understands user intent, answers inquiries using Retrieval-Augmented Generation (RAG), and guides potential customers through a conversational lead-collection workflow.

Built with **Python, LangGraph, RAG, and Ollama**, this project demonstrates how locally running LLMs can power intelligent conversational applications without relying on paid LLM APIs.

---

## ✨ Features

- 🧠 **Intent Classification** — Identifies greetings, general inquiries, and high-intent interactions.
- 💬 **Conversational AI** — Provides an interactive chatbot experience.
- 🔎 **RAG Pipeline** — Uses a knowledge base to support relevant responses.
- 🎯 **Lead Collection** — Guides users through a lead-capture workflow.
- 🔗 **LangGraph Orchestration** — Organizes conversational logic and agent workflows.
- 🖥️ **Local LLM Integration** — Uses Ollama to run language models locally.
- 💰 **No Paid LLM API Required** — Runs with a locally available model.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM application framework |
| LangGraph | Agent workflow orchestration |
| Ollama | Local LLM execution |
| Llama 3 | Language model |
| Streamlit | Interactive application interface |
| RAG | Knowledge-grounded responses |

---

## 📂 Project Structure

```text
autostream-ai-agent/
│
├── agent.py               # Agent logic
├── app.py                 # Streamlit application
├── main.py                # Main application entry point
├── intent_classifier.py   # User intent classification
├── rag_pipeline.py        # RAG workflow
├── tools.py               # Agent tools
├── knowledge_base.json    # Knowledge base
├── requirements.txt       # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mddanish183/autostream-ai-agent.git
```

### 2. Navigate to the Project Directory

```bash
cd autostream-ai-agent
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install and Start Ollama

Install Ollama and ensure it is running.

Pull and run the Llama 3 model:

```bash
ollama run llama3
```

Keep Ollama running while using the application.

### 6. Launch the Application

Open another terminal, activate your virtual environment, navigate to the project directory, and run:

```bash
streamlit run app.py
```

### 7. Open in Your Browser

```text
http://localhost:8501
```

---

## 🔄 How It Works

The application follows a conversational workflow:

1. A user interacts with the chatbot.
2. The intent classifier identifies the user's intent.
3. The agent processes the interaction through its conversational workflow.
4. The RAG pipeline uses the knowledge base to support relevant answers.
5. For high-intent interactions, the agent guides the user through lead collection.

---

## 🎯 Project Goals

- Explore practical applications of AI agents.
- Understand LangGraph-based workflow orchestration.
- Implement Retrieval-Augmented Generation.
- Experiment with locally hosted language models.
- Build conversational applications without paid LLM API dependencies.

---

## 👨‍💻 Author

**Md Danish Ali**

B.Tech Computer Science & Engineering (AI & ML) Student

- 🌐 **Portfolio:** [Visit My Portfolio](https://md-danish-ali-portfolio.vercel.app/)
- 💼 **LinkedIn:** [Connect with Me](https://www.linkedin.com/in/md-danish-ali-ai-ml/)
- 🐙 **GitHub:** [mddanish183](https://github.com/mddanish183)

---

## 💡 My Philosophy

> Learn continuously. Build practically. Improve consistently.

⭐ If you find this project interesting, consider giving it a star!
