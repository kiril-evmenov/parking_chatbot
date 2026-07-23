import os
import traceback
import logging
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import CommandStart
from aiogram.types import CallbackQuery
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphInterrupt

from .config import TELEGRAM_TOKEN, CHECKPOINT_PATH
from .guardrails import PIIRedactionFilter

# Import the workflow and agent 2 to inject the bot instance
from . import agent2_admin 
from .workflow import build_workflow

logging.basicConfig(level=logging.INFO)
# Redact PII (names, phone numbers, emails, plate-like tokens) from every log
logging.getLogger().addFilter(PIIRedactionFilter())
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

agent2_admin.telegram_bot_instance = bot

# Built inside `start()` once the persistent checkpointer is ready.
app = None

@dp.message(CommandStart())
async def command_start_handler(message: types.Message) -> None:
    """
    Handles the /start command. Welcomes the user and initializes the interaction.
    """
    welcome_text = (
        f"Hello, {message.from_user.first_name}! 👋\n"
        "Welcome to Central Park Garage. I can help you book a parking space. \n"
        "Please provide your details (First name, Last name, Car plate number, and desired reservation times) to get started.\n"
        "Or ask any questions about us."
    )
    await message.answer(welcome_text)

@dp.message()
async def chat_handler(message: types.Message) -> None:
    """
    Captures text messages, checks if the graph is paused for admin review, 
    and streams the user's input through the LangGraph workflow.
    """
    chat_id = str(message.chat.id)
    config = {"configurable": {"thread_id": chat_id}}
    
    current_state = await app.aget_state(config)
    if current_state and current_state.next and "db_recording" in current_state.next:
        await message.answer("⏳ Please wait! Your reservation is currently being reviewed by an administrator. I will notify you once they decide.")
        return 

    try:
        async for event in app.astream({"messages": [HumanMessage(content=message.text)]}, config=config, stream_mode="updates"):
            for node_name, state_update in event.items():
                # If a node updated the messages state, send the latest message to the user
                if state_update and isinstance(state_update, dict) and "messages" in state_update and state_update["messages"]:                   
                    ai_reply = state_update["messages"][-1].content
                    # Don't send empty messages (e.g., if a tool call returns nothing to say yet)
                    if ai_reply: 
                        await message.answer(ai_reply)
    
    except GraphInterrupt:
        logging.info(f"Graph safely interrupted and checkpointed for thread {chat_id}")
                        
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Full traceback:")
        traceback.print_exc()

@dp.callback_query(F.data.startswith('admin_'))
async def admin_decision_handler(callback_query: CallbackQuery):
    """
    Catches the button clicks from the Admin Group, updates the LangGraph state, 
    and resumes the graph execution.
    """
    data_parts = callback_query.data.split("_")
    action = data_parts[1]
    user_chat_id = data_parts[2] 

    decision = "APPROVED" if action == "approve" else "REFUSED"

    await callback_query.message.edit_text(
        f"{callback_query.message.html_text}\n\n<b>Status: {decision}</b> by @{callback_query.from_user.username}",
        parse_mode="HTML",
        reply_markup=None 
    )

    config = {"configurable": {"thread_id": user_chat_id}}
    
    await app.aupdate_state(config, {"admin_decision": decision})
    
    try:
        async for event in app.astream(None, config=config, stream_mode="updates"):
            for node_name, state_update in event.items():
                if node_name == "user_interaction" and "messages" in state_update and state_update["messages"]:
                    final_msg = state_update["messages"][-1].content
                    if final_msg:
                        await bot.send_message(chat_id=user_chat_id, text=final_msg)
    except Exception as e:
        logging.error(f"Error resuming graph: {e}")

    await callback_query.answer(f"Decision ({decision}) processed.")

async def start() -> None:
    """
    Starts the bot, wiring up a SQLite-backed checkpointer so conversation
    state (messages, reservation data, admin decisions) survives across
    script restarts instead of living only in memory.
    """
    global app

    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_PATH) as checkpointer:
        app = build_workflow(checkpointer=checkpointer)
        await dp.start_polling(bot)