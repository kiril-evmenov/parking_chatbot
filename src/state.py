from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages

class WorkflowState(TypedDict):
    messages: Annotated[list, add_messages] 
    reservation_data: Optional[dict]        
    admin_decision: Optional[str]
    user_profile: Optional[dict]      