"""State definition for the Email Classifier agent."""

from typing import TypedDict, Optional, Literal


class Classification(TypedDict):
    """Classification result from the LLM."""
    category: str  # e.g., "complaint", "inquiry", "feedback", "spam"
    priority: str  # e.g., "high", "medium", "low"
    confidence: float  # 0.0 to 1.0


class HumanReviewInput(TypedDict, total=False):
    """Human review decision input."""
    approved: bool  # Whether the classification is approved
    corrected_category: Optional[str]  # Corrected category if not approved
    corrected_priority: Optional[str]  # Corrected priority if not approved
    notes: Optional[str]  # Optional reviewer notes


class ClassifierState(TypedDict):
    """State for the Email Classifier workflow.

    Attributes:
        raw_email: The original raw email string to process
        sender: Extracted sender email address
        subject: Extracted email subject line
        body: Extracted email body content
        classification: LLM classification result
        error: Error message if processing failed
        needs_review: Whether human review is required (confidence < threshold)
        human_review: Human reviewer's input after review
        review_completed: Whether human review has been completed
    """
    raw_email: str
    sender: Optional[str]
    subject: Optional[str]
    body: Optional[str]
    classification: Optional[Classification]
    error: Optional[str]
    needs_review: Optional[bool]
    human_review: Optional[HumanReviewInput]
    review_completed: Optional[bool]


# Confidence threshold for automatic approval
CONFIDENCE_THRESHOLD = 0.8
