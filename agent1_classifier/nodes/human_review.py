"""Human review node for low-confidence classifications.

This node interrupts the workflow to request human review when
the classification confidence is below the threshold.
"""

from typing import Any

from langgraph.types import interrupt

from ..state import ClassifierState, CONFIDENCE_THRESHOLD


def human_review(state: ClassifierState) -> dict:
    """Request human review for low-confidence classification.

    This node triggers an interrupt, pausing the workflow until
    a human provides their review decision.

    Args:
        state: Current workflow state with classification

    Returns:
        Updated state with human review input
    """
    classification = state.get("classification")

    # Build the review request with context
    review_request = {
        "message": "Classification confidence is below threshold. Please review.",
        "threshold": CONFIDENCE_THRESHOLD,
        "email": {
            "sender": state.get("sender"),
            "subject": state.get("subject"),
            "body": state.get("body")
        },
        "proposed_classification": classification,
        "instructions": {
            "approved": "Set to true if the proposed classification is correct",
            "corrected_category": "Provide correct category if approved is false (complaint, inquiry, feedback, spam, other)",
            "corrected_priority": "Provide correct priority if approved is false (high, medium, low)",
            "notes": "Optional notes about your decision"
        }
    }

    # Interrupt and wait for human input
    # The resume value will be the human's review decision
    human_input = interrupt(review_request)

    # Process the human's decision
    if human_input is None:
        # No input provided, keep original classification
        return {
            "review_completed": True,
            "human_review": {"approved": True, "notes": "No input provided, auto-approved"}
        }

    # Validate and process human input
    approved = human_input.get("approved", True)

    if approved:
        # Human approved the original classification
        return {
            "review_completed": True,
            "human_review": {
                "approved": True,
                "notes": human_input.get("notes")
            }
        }
    else:
        # Human provided corrections
        corrected_category = human_input.get("corrected_category")
        corrected_priority = human_input.get("corrected_priority")

        # Build corrected classification
        new_classification = {
            "category": corrected_category or classification.get("category", "other"),
            "priority": corrected_priority or classification.get("priority", "medium"),
            "confidence": 1.0  # Human-verified = 100% confidence
        }

        return {
            "classification": new_classification,
            "review_completed": True,
            "human_review": {
                "approved": False,
                "corrected_category": corrected_category,
                "corrected_priority": corrected_priority,
                "notes": human_input.get("notes")
            }
        }


def check_confidence(state: ClassifierState) -> str:
    """Routing function to check if human review is needed.

    Args:
        state: Current workflow state

    Returns:
        "human_review" if confidence is below threshold,
        "end" if confidence is acceptable
    """
    # If there's an error, skip to end
    if state.get("error"):
        return "end"

    classification = state.get("classification")

    # If no classification, skip to end
    if not classification:
        return "end"

    confidence = classification.get("confidence", 0.0)

    if confidence < CONFIDENCE_THRESHOLD:
        return "human_review"
    else:
        return "end"
