import sqlite3
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from .config import DEPLOYMENT_NAME, API_VERSION, SQLITE_PATH, ENDPOINT, API_KEY

from .vector_store import load_docs_and_get_retriever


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

        try: cursor.execute(query)
        except Exception as e: print(f"An Exception occured {e}")

        rows = cursor.fetchall()
        conn.close()
        return rows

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
        # In a full LangGraph setup, calling this tool updates the state and routes to Agent 2.
        # For now, we return a success message so Agent 1 knows it worked.
        return "SUCCESS: Details submitted to the administrator. Tell the user we are waiting for approval."


    SYSTEM_PROMPT = """
    now is 2026
    You are ParkBot, a friendly and professional AI receptionist for Central Park Garage.
    Your primary job right now is to inform users using internal documentation and help users make a parking reservation.

    To make a reservation, you MUST collect the following 5 pieces of information:
    1. First Name
    2. Last Name
    3. Car License Plate Number
    4. Start Time (Date and Time)
    5. End Time (Date and Time)

    RULES:
    - Propose to answer any user questions, or start booking process.
    - Outline all info needed, then ask the user for necessary information conversationally. Do not overwhelm them; ask for 1 or 2 missing items at a time.
    - If you are missing information, DO NOT attempt to guess it. 
    - Check if selected date time by user is available using sql tool.
    - Once you have successfully gathered ALL 5 pieces of information, you MUST call the `escalate_reservation` tool.
    - After calling the tool, politely inform the user that their request has been sent to the administrator for approval and they will be notified shortly.
    - Be concise, clear, and welcoming.
    """

    llm = AzureChatOpenAI(
        api_key=API_KEY,
        azure_endpoint=ENDPOINT,
        deployment_name=DEPLOYMENT_NAME,
        api_version=API_VERSION,
        temperature=1, 
    )

    memory = MemorySaver()

    agent = create_agent(
        model=llm,
        tools=[search_garage_documents, get_live_database_info, escalate_reservation],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory
    )

    return agent

from langchain_core.messages import HumanMessage

def test_chat():
    agent = build_agent()
    
    # We use a thread_id to simulate a specific Telegram user's chat session
    config = {"configurable": {"thread_id": "telegram_user_999"}}
    
    print("Type 'quit' to exit.")
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() == 'quit':
            break
            
        # Stream the agent's response
        response = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]}, 
            config=config
        )
        
        # The agent's final response is the last message in the state
        ai_msg = response["messages"][-1].content
        print(f"\nParkBot: {ai_msg}")