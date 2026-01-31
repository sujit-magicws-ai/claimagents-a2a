"""LangGraph workflow definition for the Email Classifier agent."""

from typing import Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.base import BaseCheckpointSaver

from .state import ClassifierState
from .nodes.read_email import read_email
from .nodes.classify_email import classify_email
from .nodes.human_review import human_review, check_confidence


def build_graph(checkpointer: Optional[BaseCheckpointSaver] = None):
    """Build and compile the email classifier workflow.

    Workflow:
        read_email -> classify_email -> [confidence check]
                                            |
                                   >= 0.8   |   < 0.8
                                            |
                                      END <-+-> human_review -> END

    Args:
        checkpointer: Optional checkpointer for state persistence.
                      Required for status checking, human review, and resume.

    Returns:
        Compiled LangGraph workflow ready for invocation
    """
    workflow = StateGraph(ClassifierState)

    # Add nodes
    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_email", classify_email)
    workflow.add_node("human_review", human_review)

    # Set entry point
    workflow.set_entry_point("read_email")

    # Define edges
    workflow.add_edge("read_email", "classify_email")

    # Conditional routing after classification
    workflow.add_conditional_edges(
        "classify_email",
        check_confidence,
        {
            "human_review": "human_review",
            "end": END
        }
    )

    # Human review leads to end
    workflow.add_edge("human_review", END)

    return workflow.compile(checkpointer=checkpointer)
