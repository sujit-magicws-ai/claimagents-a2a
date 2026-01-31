"""Tests for agent1_classifier nodes."""

import pytest
from unittest.mock import patch, MagicMock
from agent1_classifier.nodes.read_email import read_email
from agent1_classifier.nodes.classify_email import classify_email, _parse_classification


class TestReadEmail:
    """Tests for the read_email node."""

    def test_parses_simple_email(self):
        """Test parsing a simple email with all fields."""
        state = {
            "raw_email": """From: test@example.com
Subject: Hello World

This is the email body.
"""
        }
        result = read_email(state)

        assert result["sender"] == "test@example.com"
        assert result["subject"] == "Hello World"
        assert result["body"] == "This is the email body."
        assert result["error"] is None

    def test_parses_sender_with_name(self):
        """Test parsing sender in 'Name <email>' format."""
        state = {
            "raw_email": """From: John Doe <john.doe@example.com>
Subject: Test

Body content here.
"""
        }
        result = read_email(state)

        assert result["sender"] == "john.doe@example.com"
        assert result["subject"] == "Test"
        assert result["body"] == "Body content here."

    def test_parses_multiline_body(self):
        """Test parsing email with multiline body."""
        state = {
            "raw_email": """From: customer@example.com
Subject: Product Issue

Hi there,

I have a problem with my order.
The product arrived damaged.

Please help.
Thanks,
Customer
"""
        }
        result = read_email(state)

        assert result["sender"] == "customer@example.com"
        assert result["subject"] == "Product Issue"
        assert "problem with my order" in result["body"]
        assert "Please help" in result["body"]
        assert "Customer" in result["body"]

    def test_handles_empty_email(self):
        """Test handling of empty email string."""
        state = {"raw_email": ""}
        result = read_email(state)

        assert result["sender"] is None
        assert result["subject"] is None
        assert result["body"] is None
        assert result["error"] == "Empty email provided"

    def test_handles_whitespace_only_email(self):
        """Test handling of whitespace-only email."""
        state = {"raw_email": "   \n\n  "}
        result = read_email(state)

        assert result["error"] == "Empty email provided"

    def test_handles_missing_sender(self):
        """Test email without From header."""
        state = {
            "raw_email": """Subject: No Sender

Body without sender.
"""
        }
        result = read_email(state)

        assert result["sender"] is None
        assert result["subject"] == "No Sender"
        assert result["body"] == "Body without sender."
        assert result["error"] is None

    def test_handles_missing_subject(self):
        """Test email without Subject header."""
        state = {
            "raw_email": """From: test@example.com

Body without subject.
"""
        }
        result = read_email(state)

        assert result["sender"] == "test@example.com"
        assert result["subject"] is None
        assert result["body"] == "Body without subject."
        assert result["error"] is None

    def test_case_insensitive_headers(self):
        """Test that headers are parsed case-insensitively."""
        state = {
            "raw_email": """from: test@example.com
SUBJECT: Test Subject

Body here.
"""
        }
        result = read_email(state)

        assert result["sender"] == "test@example.com"
        assert result["subject"] == "Test Subject"

    def test_handles_additional_headers(self):
        """Test email with additional headers like To, Date, etc."""
        state = {
            "raw_email": """From: sender@example.com
To: recipient@example.com
Subject: With Extra Headers
Date: Mon, 1 Jan 2024 10:00:00 +0000

Email body after multiple headers.
"""
        }
        result = read_email(state)

        assert result["sender"] == "sender@example.com"
        assert result["subject"] == "With Extra Headers"
        assert result["body"] == "Email body after multiple headers."

    def test_handles_missing_raw_email_key(self):
        """Test handling when raw_email key is missing from state."""
        state = {}
        result = read_email(state)

        assert result["error"] == "Empty email provided"


class TestClassifyEmail:
    """Tests for the classify_email node."""

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_classifies_complaint_email(self, mock_get_client):
        """Test classification of a complaint email."""
        # Mock the OpenAI response
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "complaint", "priority": "high", "confidence": 0.95}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "angry@customer.com",
            "subject": "Product Broken!",
            "body": "This is terrible! The product stopped working after one day.",
            "error": None
        }

        result = classify_email(state)

        assert result["classification"]["category"] == "complaint"
        assert result["classification"]["priority"] == "high"
        assert result["classification"]["confidence"] == 0.95
        assert result["error"] is None

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_classifies_inquiry_email(self, mock_get_client):
        """Test classification of an inquiry email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "inquiry", "priority": "medium", "confidence": 0.88}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "curious@user.com",
            "subject": "Question about pricing",
            "body": "Hi, I would like to know more about your enterprise pricing plans.",
            "error": None
        }

        result = classify_email(state)

        assert result["classification"]["category"] == "inquiry"
        assert result["classification"]["priority"] == "medium"

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_classifies_feedback_email(self, mock_get_client):
        """Test classification of a feedback email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "feedback", "priority": "low", "confidence": 0.92}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        state = {
            "sender": "happy@customer.com",
            "subject": "Great product!",
            "body": "Just wanted to say I love your product. Keep up the good work!",
            "error": None
        }

        result = classify_email(state)

        assert result["classification"]["category"] == "feedback"
        assert result["classification"]["priority"] == "low"

    def test_handles_missing_body(self):
        """Test handling when email body is missing."""
        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": None,
            "error": None
        }

        result = classify_email(state)

        assert result["classification"] is None
        assert "without body content" in result["error"]

    def test_skips_classification_on_prior_error(self):
        """Test that classification is skipped if there's a prior error."""
        state = {
            "sender": None,
            "subject": None,
            "body": None,
            "error": "Previous parsing error"
        }

        result = classify_email(state)

        assert result["classification"] is None
        assert "error" not in result  # Should not add new error

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_handles_llm_error(self, mock_get_client):
        """Test handling of LLM API errors."""
        mock_get_client.side_effect = Exception("API connection failed")

        state = {
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body content",
            "error": None
        }

        result = classify_email(state)

        assert result["classification"] is None
        assert "Classification failed" in result["error"]


class TestParseClassification:
    """Tests for the _parse_classification helper function."""

    def test_parses_valid_json(self):
        """Test parsing valid JSON classification."""
        content = '{"category": "complaint", "priority": "high", "confidence": 0.9}'
        result = _parse_classification(content)

        assert result["category"] == "complaint"
        assert result["priority"] == "high"
        assert result["confidence"] == 0.9

    def test_handles_markdown_code_blocks(self):
        """Test parsing JSON wrapped in markdown code blocks."""
        content = '''```json
{"category": "inquiry", "priority": "medium", "confidence": 0.85}
```'''
        result = _parse_classification(content)

        assert result["category"] == "inquiry"
        assert result["priority"] == "medium"

    def test_normalizes_category_case(self):
        """Test that category is normalized to lowercase."""
        content = '{"category": "COMPLAINT", "priority": "HIGH", "confidence": 0.9}'
        result = _parse_classification(content)

        assert result["category"] == "complaint"
        assert result["priority"] == "high"

    def test_defaults_unknown_category_to_other(self):
        """Test that unknown categories default to 'other'."""
        content = '{"category": "unknown_category", "priority": "medium", "confidence": 0.7}'
        result = _parse_classification(content)

        assert result["category"] == "other"

    def test_defaults_unknown_priority_to_medium(self):
        """Test that unknown priorities default to 'medium'."""
        content = '{"category": "complaint", "priority": "urgent", "confidence": 0.8}'
        result = _parse_classification(content)

        assert result["priority"] == "medium"

    def test_clamps_confidence_to_valid_range(self):
        """Test that confidence is clamped to [0, 1]."""
        content = '{"category": "complaint", "priority": "high", "confidence": 1.5}'
        result = _parse_classification(content)

        assert result["confidence"] == 1.0

        content = '{"category": "complaint", "priority": "high", "confidence": -0.5}'
        result = _parse_classification(content)

        assert result["confidence"] == 0.0

    def test_raises_on_invalid_json(self):
        """Test that invalid JSON raises ValueError."""
        with pytest.raises(ValueError, match="Invalid JSON"):
            _parse_classification("not valid json")

    def test_raises_on_missing_category(self):
        """Test that missing category raises ValueError."""
        with pytest.raises(ValueError, match="Missing 'category'"):
            _parse_classification('{"priority": "high", "confidence": 0.9}')

    def test_raises_on_missing_priority(self):
        """Test that missing priority raises ValueError."""
        with pytest.raises(ValueError, match="Missing 'priority'"):
            _parse_classification('{"category": "complaint", "confidence": 0.9}')

    def test_raises_on_missing_confidence(self):
        """Test that missing confidence raises ValueError."""
        with pytest.raises(ValueError, match="Missing 'confidence'"):
            _parse_classification('{"category": "complaint", "priority": "high"}')
