import os
import sys
import logging
from datetime import datetime

from agent import build_agent
from langchain_core.messages import HumanMessage

# ─────────────────────────────────────────────
# Logging Configuration
# ─────────────────────────────────────────────

def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    log_format = "%(asctime)s | %(levelname)-8s | %(message)s"

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(log_format, datefmt="%H:%M:%S"))

    os.makedirs("logs", exist_ok=True)
    log_filename = f"logs/session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, datefmt="%H:%M:%S"))

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console)
    root_logger.addHandler(file_handler)

    return log_filename


# ─────────────────────────────────────────────
# Colors
# ─────────────────────────────────────────────

class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    DIM = "\033[2m"
    MAGENTA = "\033[95m"
    RED = "\033[91m"

    @classmethod
    def user(cls, text):
        return f"{cls.CYAN}{cls.BOLD}{text}{cls.RESET}"

    @classmethod
    def agent(cls, text):
        return f"{cls.GREEN}{text}{cls.RESET}"

    @classmethod
    def system(cls, text):
        return f"{cls.DIM}{text}{cls.RESET}"

    @classmethod
    def header(cls, text):
        return f"{cls.MAGENTA}{cls.BOLD}{text}{cls.RESET}"

    @classmethod
    def error(cls, text):
        return f"{cls.RED}{text}{cls.RESET}"


# ─────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════╗
║       AutoStream - Social-to-Lead AI Agent           ║
║       Powered by LangGraph + Ollama (FREE)           ║
╚══════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────
# Initial State
# ─────────────────────────────────────────────

def get_initial_state():
    return {
        "messages": [],
        "intent": None,
        "lead_name": None,
        "lead_email": None,
        "lead_platform": None,
        "lead_collection_active": False,
        "lead_captured": False,
    }


# ─────────────────────────────────────────────
# Chat Loop
# ─────────────────────────────────────────────

def run_chat(verbose=False):
    log_file = setup_logging(verbose)

    print(Colors.header(BANNER))
    print(Colors.system(f"Logs → {log_file}\n"))

    #  Removed API key check

    # Build agent (no API key needed)
    print(Colors.system("Loading agent..."))
    try:
        agent, _ = build_agent()  #  IMPORTANT CHANGE
        print(Colors.system("Agent ready!\n"))
    except Exception as e:
        print(Colors.error(f"Error loading agent: {e}"))
        sys.exit(1)

    state = get_initial_state()

    while True:
        try:
            user_input = input(Colors.user("You: ")).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye ")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye ")
            break

        if not user_input:
            continue

        state["messages"].append(HumanMessage(content=user_input))

        try:
            print("Thinking...", end="\r")
            result = agent.invoke(state)
            state = result

            from langchain_core.messages import AIMessage
            response = ""

            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage):
                    response = msg.content
                    break

            print(" " * 20, end="\r")
            print(f"{Colors.agent('Agent:')} {response}\n")

        except Exception as e:
            print(Colors.error(f"Error: {e}"))


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_chat()