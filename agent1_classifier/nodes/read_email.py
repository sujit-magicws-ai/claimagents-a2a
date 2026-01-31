"""Node for parsing raw email into components."""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import ClassifierState


def read_email(state: "ClassifierState") -> dict:
    """Parse raw email string into sender, subject, and body.

    Args:
        state: Current workflow state containing raw_email

    Returns:
        Dict with extracted sender, subject, body, and optional error
    """
    raw_email = state.get("raw_email", "")

    if not raw_email or not raw_email.strip():
        return {
            "sender": None,
            "subject": None,
            "body": None,
            "error": "Empty email provided"
        }

    try:
        sender = _extract_sender(raw_email)
        subject = _extract_subject(raw_email)
        body = _extract_body(raw_email)

        return {
            "sender": sender,
            "subject": subject,
            "body": body,
            "error": None
        }
    except Exception as e:
        return {
            "sender": None,
            "subject": None,
            "body": None,
            "error": f"Failed to parse email: {str(e)}"
        }


def _extract_sender(raw_email: str) -> str | None:
    """Extract sender email address from raw email.

    Handles formats:
    - From: user@example.com
    - From: Name <user@example.com>
    """
    # Look for From: header (allow leading whitespace)
    from_match = re.search(r'^\s*From:\s*(.+)$', raw_email, re.MULTILINE | re.IGNORECASE)
    if not from_match:
        return None

    from_value = from_match.group(1).strip()

    # Check if it's in "Name <email>" format
    email_match = re.search(r'<([^>]+)>', from_value)
    if email_match:
        return email_match.group(1).strip()

    # Otherwise return the whole value (assumed to be just the email)
    return from_value


def _extract_subject(raw_email: str) -> str | None:
    """Extract subject line from raw email."""
    # Allow leading whitespace for indented emails
    subject_match = re.search(r'^\s*Subject:\s*(.+)$', raw_email, re.MULTILINE | re.IGNORECASE)
    if subject_match:
        return subject_match.group(1).strip()
    return None


def _extract_body(raw_email: str) -> str | None:
    """Extract body content from raw email.

    The body is everything after the headers (first blank line).
    """
    # Split on first blank line (headers end with blank line)
    parts = re.split(r'\n\s*\n', raw_email, maxsplit=1)

    if len(parts) > 1:
        body = parts[1].strip()
        return body if body else None

    # No blank line found - might be malformed, try to get content after headers
    lines = raw_email.strip().split('\n')
    body_lines = []
    in_body = False

    for line in lines:
        if in_body:
            body_lines.append(line)
        elif not re.match(r'^(From|To|Subject|Date|Cc|Bcc):\s*', line, re.IGNORECASE):
            # Not a header line, start of body
            in_body = True
            body_lines.append(line)

    body = '\n'.join(body_lines).strip()
    return body if body else None
