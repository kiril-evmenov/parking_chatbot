from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import WorkflowState
from .agent1_user import user_interaction_node
from .agent2_admin import admin_approval_node
from .node3_writing import db_recording_node

def router(state):
    """
    Decides where to go after Agent 1 runs.
    """
    if state.get("admin_decision"):
        return END
        
    if state.get("reservation_data") and not state.get("admin_decision"):
        return "admin_approval"
        
    return END

def build_workflow(checkpointer=None):
    """
    Builds and compiles the LangGraph workflow.

    Args:
        checkpointer: An optional checkpoint saver used to persist graph state
            (e.g. AsyncSqliteSaver) so conversations survive process restarts.
            Defaults to an in-memory MemorySaver, which does NOT persist
            across script reloads.
    """
    workflow = StateGraph(WorkflowState)

    workflow.add_node("user_interaction", user_interaction_node)
    workflow.add_node("admin_approval", admin_approval_node)
    workflow.add_node("db_recording", db_recording_node)

    workflow.set_entry_point("user_interaction")
    workflow.add_conditional_edges("user_interaction", router)
    
    workflow.add_edge("admin_approval", "db_recording")
    
    workflow.add_edge("db_recording", "user_interaction")

    if checkpointer is None:
        checkpointer = MemorySaver()

    app = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["db_recording"] 
    )
    
    return app