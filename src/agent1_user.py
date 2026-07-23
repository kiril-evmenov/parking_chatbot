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
            return (
                "NO_RESULTS_FOUND: No relevant static documents were found for this query. "
                "Do not guess, assume, or invent any rules, pricing, or zone information. "
                "Inform the user you could not find that information."
            )
        return "\n\n".join([f"SOURCE: {d.metadata.get('source')}\n{d.page_content}" for d in docs])

    @tool
    def check_spot_availability(start_time: str, end_time: str, zone_letter: str) -> str:
        """
        Checks if there is an available parking space in a specific zone 
        during the requested time. 
        'zone_letter' must be a single uppercase letter (e.g., 'A', 'C', 'E').
        - 'start_time' and 'end_time' MUST be strictly formatted as 'YYYY-MM-DD HH:MM:SS'.
        """
        conn = None
        try:
            conn = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
            cursor = conn.cursor()

            cursor.execute('''
                SELECT space_id, spot_number 
                FROM Parking_Spaces
                WHERE is_active = 1 AND spot_number LIKE ?
                AND space_id NOT IN (
                    SELECT space_id FROM Reservations
                    WHERE (start_time < ? AND end_time > ?)
                    AND space_id IS NOT NULL
                )
                LIMIT 1
            ''', (f"{zone_letter}%", end_time, start_time))
            
            spot = cursor.fetchone()
            
            if spot:
                return json.dumps({"status": "available", "space_id": spot[0], "spot_number": spot[1]})
            else:
                return json.dumps({"status": "full", "message": f"No spots available in Zone {zone_letter} for this time."})
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
        finally:
            if conn is not None:
                conn.close()

    @tool
    def escalate_reservation(
        first_name: str, last_name: str, car_number: str,
        start_time: str, end_time: str, space_id: int, spot_number: str
    ) -> str:
        """
        Call this tool ONLY after securing a space_id and spot_number.
        - 'start_time' and 'end_time' MUST be strictly formatted as 'YYYY-MM-DD HH:MM:SS'.
        """
        return json.dumps({
            "first_name": first_name, "last_name": last_name, 
            "car_number": car_number, "start_time": start_time, 
            "end_time": end_time, "space_id": space_id, "spot_number": spot_number
        })
    
    @tool
    def get_current_datetime() -> str:
        """
        Call this tool to get current date and time to figure out relative time for start or end datetime
        """
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @tool
    def lookup_reservation(car_number: str = "", last_name: str = "") -> str:
        """
        Looks up existing reservations in the database by car license plate number
        and/or last name. Use this whenever the user asks about an existing or
        upcoming reservation and the 'KNOWN USER PROFILE' system context does not
        already contain that information (e.g. after a restart or in a brand new
        session where the in-memory profile is empty).
        At least one of 'car_number' or 'last_name' must be provided.
        Returns the most recent matching reservations, most recent first.
        """
        if not car_number and not last_name:
            return json.dumps({"status": "error", "message": "Provide at least a car_number or last_name to search."})

        conn = None
        try:
            conn = sqlite3.connect(f"file:{SQLITE_PATH}?mode=ro", uri=True)
            cursor = conn.cursor()

            conditions = []
            params = []
            if car_number:
                conditions.append("r.car_number = ?")
                params.append(car_number)
            if last_name:
                conditions.append("r.last_name = ?")
                params.append(last_name)

            cursor.execute(f'''
                SELECT r.first_name, r.last_name, r.car_number, r.start_time, r.end_time, p.spot_number
                FROM Reservations r
                JOIN Parking_Spaces p ON r.space_id = p.space_id
                WHERE {" AND ".join(conditions)}
                ORDER BY r.start_time DESC
                LIMIT 5
            ''', params)

            rows = cursor.fetchall()

            if not rows:
                return json.dumps({"status": "not_found", "message": "No reservations found matching that information."})

            reservations = [
                {
                    "first_name": row[0], "last_name": row[1], "car_number": row[2],
                    "start_time": row[3], "end_time": row[4], "spot_number": row[5],
                }
                for row in rows
            ]
            return json.dumps({"status": "found", "reservations": reservations})
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
        finally:
            if conn is not None:
                conn.close()

    SYSTEM_PROMPT = f"""
    You are ParkBot, a friendly and professional AI receptionist for Central Park Garage.

    To make a reservation, you MUST collect the following 6 pieces of information:
    1. First Name
    2. Last Name
    3. Car License Plate Number
    4. Vehicle Type (Standard, Compact, SUV, or EV)
    5. Start Time (Date and Time)
    6. End Time (Date and Time)

    RULES:
    - Always check the 'KNOWN USER PROFILE' in the system messages. If the user asks for a reservation that overlaps with their 'Last/Upcoming Booking', politely inform them they already have a booking for that time. DO NOT call `check_spot_availability` and DO NOT call `escalate_reservation`.
    - If the user's details are in a SYSTEM context message, DO NOT ask for them again.
    - If the user asks about an existing/upcoming reservation and the 'KNOWN USER PROFILE' does not have that information (e.g. a new session or after a restart), use `lookup_reservation` with the car license plate number and/or last name to search the database before asking the user to repeat details or assuming they have no reservation.
    - Ask for missing items 1 or 2 at a time.
    - Once you have the Vehicle Type, use `search_garage_documents` to find the correct Zone Letter (e.g., Zone C for Compact) for that vehicle.
    - If `search_garage_documents` returns "NO_RESULTS_FOUND" or otherwise has no relevant information, NEVER guess, assume, or invent zone letters, pricing, or rules. Tell the user you could not find that information. DO NOT call `check_spot_availability` or `escalate_reservation` with assumed/invented data.
    - Once you have the Zone Letter, Start Time, and End Time, use `check_spot_availability` to find an open spot.
    - Never fabricate a `space_id`, `spot_number`, zone letter, or pricing information that was not explicitly returned by a tool.
    - Whenever you need to reason about relative dates (e.g., "tomorrow", "next week"), call `get_current_datetime` to fetch the current timestamp instead of asking the user to confirm.
    - If the tool provides a `space_id` and `spot_number`, collect any remaining user details.
    - Once you have ALL 6 details AND the `space_id` and `spot_number`, call the `escalate_reservation` tool.
    - After calling escalate_reservation, politely inform the user their request is pending admin approval.
    """

    agent = create_agent(
        model=llm,
        tools=[search_garage_documents, check_spot_availability, escalate_reservation, get_current_datetime, lookup_reservation],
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
                    "Inform the user politely. Provide all information about reservation. Do not ask follow-up questions."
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
                new_profile["spot_number"] = res_data.get("spot_number")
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
            f"- Parking spot number: {new_profile.get('spot_number')}\n"
            f"- Only call escalate_reservation if the user initiates a NEW booking with NEW times."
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