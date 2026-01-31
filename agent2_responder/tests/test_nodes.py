"""Tests for agent2_responder nodes."""

import pytest
from unittest.mock import patch, MagicMock
from agent2_responder.nodes.generate_response import (
    generate_response,
    _truncate_body,
    DEFAULT_MAX_BODY_LENGTH
)


class TestTruncateBody:
    """Tests for the _truncate_body helper function."""

    def test_returns_short_body_unchanged(self):
        """Test that short body is returned as-is."""
        body = "This is a short email body."
        result = _truncate_body(body, max_length=1000)
        assert result == body

    def test_truncates_long_body(self):
        """Test that long body is truncated with ellipsis."""
        body = "A" * 1500
        result = _truncate_body(body, max_length=1000)
        assert len(result) == 1003  # 1000 + "..."
        assert result.endswith("...")

    def test_handles_empty_body(self):
        """Test handling of empty body."""
        assert _truncate_body("", max_length=1000) == ""
        assert _truncate_body(None, max_length=1000) is None

    def test_respects_custom_max_length(self):
        """Test that custom max_length is respected."""
        body = "A" * 500
        result = _truncate_body(body, max_length=100)
        assert len(result) == 103  # 100 + "..."
        assert result.endswith("...")

    def test_exact_length_not_truncated(self):
        """Test that body at exact max_length is not truncated."""
        body = "A" * 1000
        result = _truncate_body(body, max_length=1000)
        assert result == body
        assert not result.endswith("...")


class TestGenerateResponse:
    """Tests for the generate_response node."""

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_generates_complaint_response(self, mock_get_client):
        """Test response generation for a complaint email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "We sincerely apologize for the issue with your order. We understand how frustrating this must be."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "angry@customer.com",
            "subject": "Product Broken!",
            "body": "The product I received is completely broken. I want a refund!",
            "classification": {
                "category": "complaint",
                "priority": "high",
                "confidence": 0.95
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is not None
        assert "apologize" in result["response_text"].lower()
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_generates_inquiry_response(self, mock_get_client):
        """Test response generation for an inquiry email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you for your interest in our pricing plans. Here are the details you requested."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "curious@user.com",
            "subject": "Question about pricing",
            "body": "Hi, I would like to know more about your enterprise pricing plans.",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.88
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is not None
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_generates_feedback_response(self, mock_get_client):
        """Test response generation for a feedback email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you so much for taking the time to share your positive feedback!"
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "happy@customer.com",
            "subject": "Great product!",
            "body": "Just wanted to say I love your product. Keep up the good work!",
            "classification": {
                "category": "feedback",
                "priority": "low",
                "confidence": 0.92
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is not None
        assert "thank" in result["response_text"].lower()
        assert result["error"] is None

    def test_skips_spam_emails(self):
        """Test that spam emails are skipped (no response generated)."""
        state = {
            "sender": "spammer@spam.com",
            "subject": "YOU WON A MILLION DOLLARS",
            "body": "Click here to claim your prize!",
            "classification": {
                "category": "spam",
                "priority": "low",
                "confidence": 0.99
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert result["error"] is None  # Not an error, just skipped

    def test_handles_missing_classification(self):
        """Test handling when classification is missing."""
        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body content",
            "classification": None,
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert "without classification" in result["error"]

    def test_handles_missing_body(self):
        """Test handling when email body is missing."""
        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": None,
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert "without email body" in result["error"]

    def test_handles_empty_body(self):
        """Test handling when email body is empty string."""
        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": "",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert "without email body" in result["error"]

    def test_skips_on_prior_error(self):
        """Test that response generation is skipped if there's a prior error."""
        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": "Previous processing error"
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert "error" not in result  # Should not add new error key

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_handles_llm_error(self, mock_get_client):
        """Test handling of LLM API errors."""
        mock_get_client.side_effect = Exception("API connection failed")

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body content",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is None
        assert "Response generation failed" in result["error"]

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_truncates_long_body(self, mock_get_client):
        """Test that long body is truncated before sending to LLM."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Response generated successfully."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        long_body = "A" * 2000  # Exceeds DEFAULT_MAX_BODY_LENGTH

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": long_body,
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        # Verify the LLM was called
        assert mock_client.chat.completions.create.called

        # Check the prompt passed to LLM contains truncated body
        call_args = mock_client.chat.completions.create.call_args
        prompt_content = call_args[1]["messages"][0]["content"]
        assert "..." in prompt_content  # Body was truncated
        assert "A" * 1001 not in prompt_content  # Full body not present

        assert result["response_text"] is not None
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_handles_unknown_sender(self, mock_get_client):
        """Test handling when sender is None."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Response for unknown sender."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": None,
            "subject": "Test Subject",
            "body": "Test body content",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        # Should use "Unknown Sender" as default
        call_args = mock_client.chat.completions.create.call_args
        prompt_content = call_args[1]["messages"][0]["content"]
        assert "Unknown Sender" in prompt_content

        assert result["response_text"] is not None
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_handles_missing_subject(self, mock_get_client):
        """Test handling when subject is None."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Response for email without subject."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "test@example.com",
            "subject": None,
            "body": "Test body content",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            },
            "error": None
        }

        result = generate_response(state)

        # Should use "No Subject" as default
        call_args = mock_client.chat.completions.create.call_args
        prompt_content = call_args[1]["messages"][0]["content"]
        assert "No Subject" in prompt_content

        assert result["response_text"] is not None
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_handles_other_category(self, mock_get_client):
        """Test response generation for 'other' category."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you for reaching out. We have received your message."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "someone@example.com",
            "subject": "General Message",
            "body": "This is a general message that doesn't fit other categories.",
            "classification": {
                "category": "other",
                "priority": "low",
                "confidence": 0.75
            },
            "error": None
        }

        result = generate_response(state)

        assert result["response_text"] is not None
        assert result["error"] is None


class TestExtractNameFromSender:
    """Tests for the _extract_name_from_sender helper function."""

    def test_extracts_name_from_simple_email(self):
        """Test extracting name from simple email format."""
        from agent2_responder.nodes.format_email import _extract_name_from_sender

        assert _extract_name_from_sender("john@example.com") == "John"
        assert _extract_name_from_sender("jane.doe@example.com") == "Jane Doe"
        assert _extract_name_from_sender("bob_smith@example.com") == "Bob Smith"

    def test_returns_none_for_generic_addresses(self):
        """Test that generic addresses return None."""
        from agent2_responder.nodes.format_email import _extract_name_from_sender

        assert _extract_name_from_sender("info@example.com") is None
        assert _extract_name_from_sender("support@example.com") is None
        assert _extract_name_from_sender("noreply@example.com") is None

    def test_handles_empty_sender(self):
        """Test handling of empty/None sender."""
        from agent2_responder.nodes.format_email import _extract_name_from_sender

        assert _extract_name_from_sender("") is None
        assert _extract_name_from_sender(None) is None

    def test_handles_numeric_local_part(self):
        """Test that numeric-only local parts return None."""
        from agent2_responder.nodes.format_email import _extract_name_from_sender

        assert _extract_name_from_sender("12345@example.com") is None


class TestBuildGreeting:
    """Tests for the _build_greeting helper function."""

    def test_builds_personalized_greeting(self):
        """Test building greeting with extracted name."""
        from agent2_responder.nodes.format_email import _build_greeting

        assert _build_greeting("john.doe@example.com") == "Dear John,"
        assert _build_greeting("jane@example.com") == "Dear Jane,"

    def test_builds_generic_greeting_for_unknown(self):
        """Test building generic greeting when name can't be extracted."""
        from agent2_responder.nodes.format_email import _build_greeting

        assert _build_greeting(None) == "Dear Customer,"
        assert _build_greeting("info@example.com") == "Dear Customer,"
        assert _build_greeting("") == "Dear Customer,"


class TestFormatEmail:
    """Tests for the format_email node."""

    def test_formats_complete_email(self):
        """Test formatting a complete email response."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "john.doe@example.com",
            "subject": "Question about product",
            "response_text": "Thank you for your question. Here is the information you requested.",
            "error": None
        }

        result = format_email(state)

        assert result["formatted_email"] is not None
        assert "To: john.doe@example.com" in result["formatted_email"]
        assert "Subject: Re: Question about product" in result["formatted_email"]
        assert "Dear John," in result["formatted_email"]
        assert "Thank you for your question" in result["formatted_email"]
        assert "Best regards," in result["formatted_email"]
        assert result["error"] is None

    def test_handles_missing_sender(self):
        """Test formatting when sender is None."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": None,
            "subject": "Test Subject",
            "response_text": "This is the response.",
            "error": None
        }

        result = format_email(state)

        assert "To: unknown@example.com" in result["formatted_email"]
        assert "Dear Customer," in result["formatted_email"]
        assert result["error"] is None

    def test_handles_missing_subject(self):
        """Test formatting when subject is None."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "test@example.com",
            "subject": None,
            "response_text": "This is the response.",
            "error": None
        }

        result = format_email(state)

        assert "Subject: Re: Your Email" in result["formatted_email"]
        assert result["error"] is None

    def test_handles_no_response_text(self):
        """Test handling when response_text is None (e.g., spam skipped)."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "spammer@spam.com",
            "subject": "Spam",
            "response_text": None,
            "error": None
        }

        result = format_email(state)

        assert result["formatted_email"] is None
        assert result["error"] is None  # Not an error, just nothing to format

    def test_handles_empty_response_text(self):
        """Test handling when response_text is empty string."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "response_text": "",
            "error": None
        }

        result = format_email(state)

        assert result["formatted_email"] is None
        assert result["error"] is None

    def test_skips_on_prior_error(self):
        """Test that formatting is skipped if there's a prior error."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "response_text": "Some response",
            "error": "Previous error occurred"
        }

        result = format_email(state)

        assert result["formatted_email"] is None
        assert "error" not in result  # Should not add new error

    def test_uses_custom_signature(self):
        """Test that custom signature is used when provided."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "response_text": "Response content here.",
            "error": None
        }

        custom_signature = "Warm regards,\nJohn Smith\nCEO"
        result = format_email(state, signature=custom_signature)

        assert "Warm regards," in result["formatted_email"]
        assert "John Smith" in result["formatted_email"]
        assert "CEO" in result["formatted_email"]
        assert "Customer Support Team" not in result["formatted_email"]

    def test_email_structure_is_correct(self):
        """Test that the email has correct structure with headers, greeting, body, signature."""
        from agent2_responder.nodes.format_email import format_email

        state = {
            "sender": "mary.jane@example.com",
            "subject": "Inquiry",
            "response_text": "Here is your answer.",
            "error": None
        }

        result = format_email(state)
        email = result["formatted_email"]

        # Check structure order
        lines = email.split("\n")
        assert lines[0].startswith("To:")
        assert lines[1].startswith("Subject:")
        assert lines[2] == ""  # Blank line after headers
        assert "Dear Mary," in email
        assert "Here is your answer." in email
        assert "Best regards," in email
