from langgraph.graph import END

import src.workflow as workflow


def test_router_returns_end_when_admin_decision_present():
    state = {"admin_decision": "APPROVED", "reservation_data": {"first_name": "Jane"}}
    assert workflow.router(state) == END


def test_router_returns_admin_approval_when_reservation_pending():
    state = {"admin_decision": None, "reservation_data": {"first_name": "Jane"}}
    assert workflow.router(state) == "admin_approval"


def test_router_returns_end_when_nothing_pending():
    state = {"admin_decision": None, "reservation_data": None}
    assert workflow.router(state) == END


def test_build_workflow_contains_expected_nodes():
    app = workflow.build_workflow()

    assert set(app.nodes.keys()) >= {"user_interaction", "admin_approval", "db_recording"}


def test_build_workflow_interrupts_before_db_recording():
    app = workflow.build_workflow()

    assert "db_recording" in app.interrupt_before_nodes
