"""State definition for the Email Responder agent."""

from typing import TypedDict, Optional


class Classification(TypedDict):
    """Classification result from Agent 1."""
    category: str  # "complaint", "inquiry", "feedback", "spam", "other"
    priority: str  # "high", "medium", "low"
    confidence: float  # 0.0 to 1.0


class ResponderState(TypedDict):
    """State for the Email Responder workflow.

    Inputs (from Agent 1):
        sender: Email address of the original sender
        subject: Original email subject line
        body: Original email body content
        classification: Classification result with category, priority, confidence

    Outputs:
        response_text: Generated response content (before formatting)
        formatted_email: Final formatted email ready to send
        error: Error message if processing failed
    """
    # Inputs from Agent 1
    sender: Optional[str]
    subject: Optional[str]
    body: Optional[str]
    classification: Optional[Classification]

    # Outputs
    response_text: Optional[str]
    formatted_email: Optional[str]
    error: Optional[str]
