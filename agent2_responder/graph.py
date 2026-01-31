"""LangGraph workflow definition for the Email Responder agent."""

from langgraph.graph import StateGraph, END

from .state import ResponderState
from .nodes.generate_response import generate_response
from .nodes.format_email import format_email


def build_graph():
    """Build and compile the email responder workflow.

    Workflow: generate_response -> format_email -> END

    Returns:
        Compiled LangGraph workflow ready for invocation
    """
    workflow = StateGraph(ResponderState)

    # Add nodes
    workflow.add_node("generate_response", generate_response)
    workflow.add_node("format_email", format_email)

    # Set entry point
    workflow.set_entry_point("generate_response")

    # Define edges
    workflow.add_edge("generate_response", "format_email")
    workflow.add_edge("format_email", END)

    return workflow.compile()
