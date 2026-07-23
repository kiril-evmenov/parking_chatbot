import asyncio
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton
from .config import ADMIN_GROUP_ID

telegram_bot_instance = None

async def admin_approval_node(state, config):
    """
    Node 2: Generates the Telegram message for the admin and sends it.
    """
    data = state["reservation_data"]
    user_chat_id = config["configurable"]["thread_id"]
    
    admin_text = (
        "🚨 <b>New Reservation Request</b> 🚨\n\n"
        f"<b>Name:</b> {data['first_name']} {data['last_name']}\n"
        f"<b>Spot:</b> {data.get('spot_number')}\n"
        f"<b>Car:</b> {data['car_number']}\n"
        f"<b>Time:</b> {data['start_time']} to {data['end_time']}\n"
    )
    
    keyboard = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ Approve", callback_data=f"admin_approve_{user_chat_id}"),
        InlineKeyboardButton(text="❌ Refuse", callback_data=f"admin_refuse_{user_chat_id}")
    ]])

    if telegram_bot_instance:
        await telegram_bot_instance.send_message(
            chat_id=ADMIN_GROUP_ID, 
            text=admin_text, 
            reply_markup=keyboard,
            parse_mode="HTML"
        )
    else:
        # No Telegram bot wired up (e.g. CLI mode)
        plain_text = admin_text.replace("<b>", "").replace("</b>", "")
        print(f"\n{plain_text}")

    return {}