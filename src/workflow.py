from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import SystemMessage

from .state import WorkflowState
from .agent1_user import user_interaction_node
from .agent2_admin import admin_approval_node

async def db_recording_node(state):
    """
    Node 3: Placeholder for writing to DB and MCP server.
    """
    print(f"--> [SYSTEM] Mocking DB Save: {state['reservation_data']} as {state['admin_decision']}")
    
    return {"messages": [SystemMessage(content="Database recording successful.")]}

def router(state):
    """
    Decides where to go after Agent 1 runs.
    """
    if state.get("admin_decision"):
        return END
        
    if state.get("reservation_data") and not state.get("admin_decision"):
        return "admin_approval"
        
    return END

def build_workflow():
    workflow = StateGraph(WorkflowState)

    workflow.add_node("user_interaction", user_interaction_node)
    workflow.add_node("admin_approval", admin_approval_node)
    workflow.add_node("db_recording", db_recording_node)

    workflow.set_entry_point("user_interaction")
    workflow.add_conditional_edges("user_interaction", router)
    
    workflow.add_edge("admin_approval", "db_recording")
    
    workflow.add_edge("db_recording", "user_interaction")

    memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["db_recording"] 
    )
    
    return app