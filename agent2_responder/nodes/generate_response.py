"""Node for generating email responses using Azure OpenAI."""

import os
from typing import TYPE_CHECKING

from openai import OpenAI

if TYPE_CHECKING:
    from ..state import ResponderState

# Default maximum body length to control token usage
DEFAULT_MAX_BODY_LENGTH = 1000

RESPONSE_PROMPT = """You are a professional customer service representative. Generate an appropriate email response based on the original email and its classification.

Original Email:
From: {sender}
Subject: {subject}

Body:
{body}

Classification:
- Category: {category}
- Priority: {priority}

Response Guidelines based on category:
- complaint: Be apologetic and solution-focused. Acknowledge their specific issue and offer concrete next steps.
- inquiry: Be helpful and informative. Directly answer their question with relevant details.
- feedback: Be thankful and appreciative. Acknowledge their specific points and show you value their input.
- other: Be professional and helpful. Address their message appropriately.

Write ONLY the response body text (no greeting or signature - those will be added later).
Keep the response concise but thorough (2-4 paragraphs).
Reference specific details from their email to show you read and understood it.
"""


def get_openai_client() -> OpenAI:
    """Create and return an OpenAI client configured for Azure.

    Note: AZURE_OPENAI_ENDPOINT must include the full path /openai/v1/
    Example: https://your-resource.openai.azure.com/openai/v1/
    """
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")

    if not api_key or not endpoint:
        raise ValueError(
            "Missing required environment variables: "
            "AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT"
        )

    return OpenAI(
        base_url=endpoint,
        api_key=api_key
    )


def _truncate_body(body: str, max_length: int = DEFAULT_MAX_BODY_LENGTH) -> str:
    """Truncate body text to max_length, adding ellipsis if truncated.

    Args:
        body: Original body text
        max_length: Maximum allowed length

    Returns:
        Truncated body with "..." if it exceeded max_length
    """
    if not body or len(body) <= max_length:
        return body

    return body[:max_length].rstrip() + "..."


def generate_response(
    state: "ResponderState",
    max_body_length: int = DEFAULT_MAX_BODY_LENGTH
) -> dict:
    """Generate an email response using Azure OpenAI LLM.

    Args:
        state: Current workflow state containing email context and classification
        max_body_length: Maximum body length to pass to LLM (default 1000)

    Returns:
        Dict with response_text or error
    """
    # Check for prior errors
    if state.get("error"):
        return {"response_text": None}

    # Get classification
    classification = state.get("classification")
    if not classification:
        return {
            "response_text": None,
            "error": "Cannot generate response without classification"
        }

    # Skip response generation for spam
    category = classification.get("category", "").lower()
    if category == "spam":
        return {
            "response_text": None,
            "error": None  # Not an error, just skipped
        }

    # Get email context
    sender = state.get("sender") or "Unknown Sender"
    subject = state.get("subject") or "No Subject"
    body = state.get("body") or ""

    if not body:
        return {
            "response_text": None,
            "error": "Cannot generate response without email body"
        }

    # Truncate body to control token usage
    truncated_body = _truncate_body(body, max_body_length)

    try:
        client = get_openai_client()
        deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")

        prompt = RESPONSE_PROMPT.format(
            sender=sender,
            subject=subject,
            body=truncated_body,
            category=category,
            priority=classification.get("priority", "medium")
        )

        response = client.chat.completions.create(
            model=deployment_name,
            max_tokens=512,
            temperature=0.7,  # Slightly creative for natural responses
            messages=[{"role": "user", "content": prompt}]
        )

        response_text = response.choices[0].message.content.strip()

        return {
            "response_text": response_text,
            "error": None
        }

    except Exception as e:
        return {
            "response_text": None,
            "error": f"Response generation failed: {str(e)}"
        }
