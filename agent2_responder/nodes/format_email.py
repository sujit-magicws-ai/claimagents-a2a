"""Node for formatting generated responses into complete emails."""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import ResponderState

DEFAULT_SIGNATURE = """Best regards,
Customer Support Team"""


def _extract_name_from_sender(sender: str) -> str | None:
    """Extract a name from the sender email if possible.

    Attempts to derive a name from:
    - Email local part (before @), converting dots/underscores to spaces
    - Returns None if no reasonable name can be extracted

    Args:
        sender: Email address string

    Returns:
        Extracted name or None
    """
    if not sender:
        return None

    # Get local part (before @)
    local_part = sender.split("@")[0] if "@" in sender else sender

    # Skip if it looks like a generic address
    generic_patterns = ["info", "support", "admin", "contact", "noreply", "no-reply", "sales"]
    if local_part.lower() in generic_patterns:
        return None

    # Convert separators to spaces and title case
    name = re.sub(r"[._-]+", " ", local_part)
    name = name.strip().title()

    # Skip if too short or looks like random characters
    if len(name) < 2 or not re.match(r"^[A-Za-z\s]+$", name):
        return None

    return name


def _build_greeting(sender: str | None) -> str:
    """Build an appropriate greeting based on sender info.

    Args:
        sender: Email address of original sender

    Returns:
        Greeting string (e.g., "Dear John," or "Dear Customer,")
    """
    if sender:
        name = _extract_name_from_sender(sender)
        if name:
            # Use first name only
            first_name = name.split()[0]
            return f"Dear {first_name},"

    return "Dear Customer,"


def format_email(
    state: "ResponderState",
    signature: str = DEFAULT_SIGNATURE
) -> dict:
    """Format the generated response into a complete email.

    Args:
        state: Current workflow state containing response_text and original email info
        signature: Email signature to append (default: Customer Support Team)

    Returns:
        Dict with formatted_email or error
    """
    # Check for prior errors
    if state.get("error"):
        return {"formatted_email": None}

    # Get response text
    response_text = state.get("response_text")
    if not response_text:
        # No response to format (could be spam or skipped)
        return {
            "formatted_email": None,
            "error": None
        }

    # Get original email info
    sender = state.get("sender")
    subject = state.get("subject")

    # Build email components
    to_address = sender or "unknown@example.com"
    reply_subject = f"Re: {subject}" if subject else "Re: Your Email"
    greeting = _build_greeting(sender)

    # Assemble the formatted email
    formatted_email = f"""To: {to_address}
Subject: {reply_subject}

{greeting}

{response_text}

{signature}"""

    return {
        "formatted_email": formatted_email,
        "error": None
    }
