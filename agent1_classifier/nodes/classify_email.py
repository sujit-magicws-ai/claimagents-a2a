"""Node for classifying emails using Azure OpenAI."""

import json
import os
from typing import TYPE_CHECKING

from openai import OpenAI

if TYPE_CHECKING:
    from ..state import ClassifierState

# Valid categories and priorities for classification
VALID_CATEGORIES = ["complaint", "inquiry", "feedback", "spam", "other"]
VALID_PRIORITIES = ["high", "medium", "low"]

CLASSIFICATION_PROMPT = """Analyze the following email and classify it.

Email:
From: {sender}
Subject: {subject}

Body:
{body}

Classify this email and respond with ONLY a JSON object (no markdown, no explanation) in this exact format:
{{
    "category": "<one of: complaint, inquiry, feedback, spam, other>",
    "priority": "<one of: high, medium, low>",
    "confidence": <number between 0.0 and 1.0>
}}

Classification guidelines:
- complaint: Customer expressing dissatisfaction, reporting problems, or requesting refunds
- inquiry: Questions about products, services, pricing, or general information requests
- feedback: Suggestions, compliments, or general opinions (not complaints)
- spam: Unsolicited promotional content, phishing, or irrelevant messages
- other: Emails that don't fit the above categories

Priority guidelines:
- high: Urgent issues, angry customers, potential legal/safety concerns, time-sensitive matters
- medium: Standard requests requiring attention but not urgent
- low: General feedback, non-urgent inquiries, informational emails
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


def classify_email(state: "ClassifierState") -> dict:
    """Classify email using Azure OpenAI LLM.

    Args:
        state: Current workflow state containing parsed email fields

    Returns:
        Dict with classification result or error
    """
    # Check for prior errors
    if state.get("error"):
        return {"classification": None}

    # Check required fields
    sender = state.get("sender")
    subject = state.get("subject")
    body = state.get("body")

    if not body:
        return {
            "classification": None,
            "error": "Cannot classify email without body content"
        }

    try:
        client = get_openai_client()
        deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")

        prompt = CLASSIFICATION_PROMPT.format(
            sender=sender or "Unknown",
            subject=subject or "No Subject",
            body=body
        )

        response = client.chat.completions.create(
            model=deployment_name,
            max_tokens=256,
            temperature=0.1,  # Low temperature for consistent classification
            messages=[{"role": "user", "content": prompt}]
        )

        content = response.choices[0].message.content.strip()
        classification = _parse_classification(content)

        return {
            "classification": classification,
            "error": None
        }

    except Exception as e:
        return {
            "classification": None,
            "error": f"Classification failed: {str(e)}"
        }


def _parse_classification(content: str) -> dict:
    """Parse and validate the LLM classification response.

    Args:
        content: Raw JSON string from LLM

    Returns:
        Validated classification dict

    Raises:
        ValueError: If parsing or validation fails
    """
    # Clean up potential markdown code blocks
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1])

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response: {e}")

    # Validate required fields
    if "category" not in data:
        raise ValueError("Missing 'category' in classification")
    if "priority" not in data:
        raise ValueError("Missing 'priority' in classification")
    if "confidence" not in data:
        raise ValueError("Missing 'confidence' in classification")

    # Validate values
    category = data["category"].lower()
    if category not in VALID_CATEGORIES:
        category = "other"  # Default to 'other' for unknown categories

    priority = data["priority"].lower()
    if priority not in VALID_PRIORITIES:
        priority = "medium"  # Default to 'medium' for unknown priorities

    confidence = float(data["confidence"])
    confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]

    return {
        "category": category,
        "priority": priority,
        "confidence": confidence
    }
