from src.state import WorkflowState


def test_workflow_state_accepts_all_fields():
    state: WorkflowState = {
        "messages": ["hello"],
        "reservation_data": {"first_name": "Jane"},
        "admin_decision": "APPROVED",
        "user_profile": {"car_number": "AA1234"},
    }
    assert state["messages"] == ["hello"]
    assert state["reservation_data"]["first_name"] == "Jane"
    assert state["admin_decision"] == "APPROVED"
    assert state["user_profile"]["car_number"] == "AA1234"


def test_workflow_state_allows_none_optional_fields():
    state: WorkflowState = {
        "messages": [],
        "reservation_data": None,
        "admin_decision": None,
        "user_profile": None,
    }
    assert state["reservation_data"] is None
    assert state["admin_decision"] is None
    assert state["user_profile"] is None


def test_workflow_state_is_plain_dict():
    # WorkflowState is a TypedDict -> at runtime it behaves like a regular dict.
    state = {"messages": [], "reservation_data": None, "admin_decision": None, "user_profile": None}
    assert isinstance(state, dict)
    assert set(state.keys()) == {"messages", "reservation_data", "admin_decision", "user_profile"}
