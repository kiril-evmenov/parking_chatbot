import sqlite3
import json
from datetime import datetime
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, RemoveMessage
from .config import DEPLOYMENT_NAME, API_VERSION, SQLITE_PATH, ENDPOINT, API_KEY

from .vector_store import load_docs_and_get_retriever

llm = AzureChatOpenAI(
        api_key=API_KEY,
        azure_endpoint=ENDPOINT,
        deployment_name=DEPLOYMENT_NAME,
        api_version=API_VERSION,
        temperature=0, 
    )

def build_agent():
    retriever = load_docs_and_get_retriever()

    @tool
    def search_garage_documents(query: str) -> str:
        """
        Search the static Central Park Garage documents.
        Use this to find rules, pricing, FAQs, location, and general info.
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant static documents found."
        return "\n\n".join([f"SOURCE: {d.metadata.get('source')}\n{d.page_content}" for d in docs])

    @tool
    def get_live_database_info(query: str):
        """
        Execute a read-only SQL query against the live parking database.

        Use this tool for real-time information such as availability, occupancy, or
        reservation lookups. Only `SELECT` queries are permitted.
        """
        if not query.strip().lower().startswith("select"):
            raise ValueError("Only read-only queries are allowed.")
        
        conn = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
        cursor = conn.cursor()

        try: 
            cursor.execute(query)
            rows = cursor.fetchall()
            return rows
        except Exception as e: 
            return f"SQL Execution Error: {e}"
        finally:
            conn.close()

    @tool
    def escalate_reservation(
        first_name: str, 
        last_name: str, 
        car_number: str, 
        start_time: str, 
        end_time: str
    ) -> str:
        """
        Call this tool ONLY when you have gathered all 5 required pieces of information 
        from the user: first_name, last_name, car_number, start_time, and end_time.
        This will send the request to the administrator for approval.
        """
        return json.dumps({
        "first_name": first_name, "last_name": last_name, 
        "car_number": car_number, "start_time": start_time, "end_time": end_time
        })

    current_dt = datetime.now().isoformat()
    SYSTEM_PROMPT = f"""
    Current datetime: {current_dt}
    You are ParkBot, a friendly and professional AI receptionist for Central Park Garage.
    Your primary job right now is to inform users using internal documentation and help users make a parking reservation.

    To make a reservation, you MUST collect the following 5 pieces of information:
    1. First Name
    2. Last Name
    3. Car License Plate Number
    4. Start Time (Date and Time)
    5. End Time (Date and Time)

    RULES:
    - If the user's details (Name, Car Plate) are provided in a SYSTEM context message, DO NOT ask for them again. Just ask for their desired Start and End times.
    - DO NOT call `escalate_reservation` using historical/past reservation times. Only call it when the user explicitly requests a NEW booking and confirms NEW times.
    - Propose to answer any user questions, or start booking process.
    - Outline all info needed, then ask the user for necessary information conversationally. Do not overwhelm them; ask for 1 or 2 missing items at a time.
    - If you are missing information, DO NOT attempt to guess it. 
    - Check if selected date time by user is available using sql tool.
    - Once you have successfully gathered ALL 5 pieces of information, you MUST call the `escalate_reservation` tool.
    - After calling the tool, politely inform the user that their request has been sent to the administrator for approval and they will be notified shortly.
    - Be concise, clear, and welcoming.
    """

    agent = create_agent(
        model=llm,
        tools=[search_garage_documents, get_live_database_info, escalate_reservation],
        system_prompt=SYSTEM_PROMPT,
    )

    return agent

agent_1 = build_agent()


async def user_interaction_node(state):
    """
    Node 1: Interacts with the user. If the admin has made a decision, it informs the user.
    If it gathers all data, it executes the tool to save it.
    """
    messages = state.get("messages", [])
    
    if state.get("admin_decision"):
        decision = state['admin_decision']
        res_data = state.get("reservation_data") or {}

        sys_msg = SystemMessage(
            content=f"SYSTEM: The admin has {state['admin_decision']} the reservation. "
                    "Inform the user politely. Do not ask follow-up questions."
        )
        response = await llm.ainvoke([sys_msg] + messages)
        new_profile = state.get("user_profile", {})

        if res_data:
            new_profile["first_name"] = res_data.get("first_name", new_profile.get("first_name"))
            new_profile["last_name"] = res_data.get("last_name", new_profile.get("last_name"))
            new_profile["car_number"] = res_data.get("car_number", new_profile.get("car_number"))
            
            if decision == "APPROVED":
                new_profile["last_start"] = res_data.get("start_time")
                new_profile["last_end"] = res_data.get("end_time")
            elif decision == "REFUSED":
                new_profile["last_start"] = None
                new_profile["last_end"] = None
        
        delete_messages = [RemoveMessage(id=m.id) for m in messages if getattr(m, "id", None)]
        
        profile_context = (
            f"SYSTEM: Previous reservation workflow is closed. \n"
            f"KNOWN USER PROFILE:\n"
            f"- Name: {new_profile.get('first_name')} {new_profile.get('last_name')}\n"
            f"- Car: {new_profile.get('car_number')}\n"
            f"- Last/Upcoming Booking: {new_profile.get('last_start')} to {new_profile.get('last_end')}\n"
            f"Only call escalate_reservation if the user initiates a NEW booking with NEW times."
        )
        anchor_msg = SystemMessage(content=profile_context)
        
        return {
            "messages": delete_messages + [anchor_msg, response],
            "admin_decision": None,
            "reservation_data": None,
            "user_profile": new_profile
        }
    
    result = await agent_1.ainvoke({"messages": messages})
    new_messages = result["messages"]
    
    reservation_data = None
    for msg in new_messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                if tool_call["name"] == "escalate_reservation":
                    reservation_data = tool_call["args"]
                    break
        if reservation_data:
            break 

    if reservation_data:
        return {
            "reservation_data": reservation_data,
            "messages": new_messages[len(messages):] 
        }
        
    return {"messages": new_messages[len(messages):]}

from langchain_core.messages import HumanMessage

def test_chat():
    agent = build_agent()
    
    config = {"configurable": {"thread_id": "telegram_user_999"}}
    
    print("Type 'quit' to exit.")
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() == 'quit':
            break
            
        response = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]}, 
            config=config
        )
        
        ai_msg = response["messages"][-1].content
        print(f"\nParkBot: {ai_msg}")