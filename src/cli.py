import os
import asyncio
import logging
import traceback

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphInterrupt

from .config import CHECKPOINT_PATH
from .guardrails import PIIRedactionFilter
from .workflow import build_workflow

EXIT_COMMANDS = {"exit", "quit"}
APPROVE_WORDS = {"approve", "a", "yes", "y"}
REFUSE_WORDS = {"refuse", "r", "no", "n"}

logging.getLogger().addFilter(PIIRedactionFilter())

WELCOME_TEXT = (
    "Welcome to Central Park Garage (CLI mode). I can help you book a parking space.\n"
    "Please provide your details (First name, Last name, Car plate number, and desired "
    "reservation times) to get started. Or ask any questions about us.\n"
    "Type 'exit' or 'quit' to leave.\n"
)


async def _resolve_admin_decision(app, config) -> None:
    """
    Simulates the Telegram admin's Approve/Refuse button click: prompts for a
    decision in the same terminal, injects it into the graph state, and
    resumes execution from the `db_recording` interrupt.
    """
    decision = None
    while decision is None:
        raw = await asyncio.to_thread(input, "Admin decision (approve/refuse): ")
        normalized = raw.strip().lower()
        if normalized in APPROVE_WORDS:
            decision = "APPROVED"
        elif normalized in REFUSE_WORDS:
            decision = "REFUSED"
        else:
            print("Please type 'approve' or 'refuse'.")

    await app.aupdate_state(config, {"admin_decision": decision})

    try:
        async for event in app.astream(None, config=config, stream_mode="updates"):
            for node_name, state_update in event.items():
                if node_name == "user_interaction" and state_update and "messages" in state_update and state_update["messages"]:
                    final_msg = state_update["messages"][-1].content
                    if final_msg:
                        print(f"Bot: {final_msg}")
    except GraphInterrupt:
        logging.info("Graph safely interrupted and checkpointed while resuming after admin decision")


async def start_cli(thread_id: str = "cli-local") -> None:
    """
    Runs a terminal-based chat loop wired into the same LangGraph workflow as
    the Telegram bot, with the admin HITL approval step simulated via an
    in-terminal prompt instead of a separate Telegram admin chat.
    """
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    config = {"configurable": {"thread_id": thread_id}}

    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_PATH) as checkpointer:
        app = build_workflow(checkpointer=checkpointer)

        print(WELCOME_TEXT)

        while True:
            current_state = await app.aget_state(config)
            if current_state and current_state.next and "db_recording" in current_state.next:
                await _resolve_admin_decision(app, config)
                continue

            try:
                user_text = await asyncio.to_thread(input, "You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if user_text.strip().lower() in EXIT_COMMANDS:
                print("Goodbye!")
                break

            try:
                async for event in app.astream(
                    {"messages": [HumanMessage(content=user_text)]},
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, state_update in event.items():
                        if state_update and isinstance(state_update, dict) and "messages" in state_update and state_update["messages"]:
                            ai_reply = state_update["messages"][-1].content
                            if ai_reply:
                                print(f"Bot: {ai_reply}")

            except GraphInterrupt:
                logging.info(f"Graph safely interrupted and checkpointed for thread {thread_id}")

            except Exception as e:
                print(f"An error occurred: {e}")
                print("Full traceback:")
                traceback.print_exc()

            current_state = await app.aget_state(config)
            if current_state and current_state.next and "db_recording" in current_state.next:
                await _resolve_admin_decision(app, config)
