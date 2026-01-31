"""Tests for the Email Responder graph workflow."""

import pytest
from unittest.mock import patch, MagicMock

from agent2_responder.graph import build_graph


class TestBuildGraph:
    """Tests for the build_graph function."""

    def test_graph_compiles(self):
        """Test that the graph compiles without errors."""
        graph = build_graph()
        assert graph is not None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_processes_complaint_email(self, mock_get_client):
        """Test full workflow with a complaint email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "We sincerely apologize for the inconvenience. We will process your refund immediately."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "sender": "angry.customer@example.com",
            "subject": "Product Broken!",
            "body": "The product I received is completely broken. I demand a refund!",
            "classification": {
                "category": "complaint",
                "priority": "high",
                "confidence": 0.95
            }
        })

        assert result["response_text"] is not None
        assert "apologize" in result["response_text"].lower()
        assert result["formatted_email"] is not None
        assert "To: angry.customer@example.com" in result["formatted_email"]
        assert "Subject: Re: Product Broken!" in result["formatted_email"]
        assert "Dear Angry," in result["formatted_email"]
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_processes_inquiry_email(self, mock_get_client):
        """Test full workflow with an inquiry email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you for your interest. Our enterprise plan starts at $99/month with volume discounts available."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "sender": "curious.user@example.com",
            "subject": "Question about pricing",
            "body": "Hi, I would like to know more about your enterprise pricing plans. Do you offer volume discounts?",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.88
            }
        })

        assert result["response_text"] is not None
        assert result["formatted_email"] is not None
        assert "To: curious.user@example.com" in result["formatted_email"]
        assert "Subject: Re: Question about pricing" in result["formatted_email"]
        assert result["error"] is None

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_processes_feedback_email(self, mock_get_client):
        """Test full workflow with a feedback email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you so much for your kind words! We truly appreciate your feedback."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "sender": "happy.customer@example.com",
            "subject": "Great product!",
            "body": "Just wanted to say I love your product. Keep up the good work!",
            "classification": {
                "category": "feedback",
                "priority": "low",
                "confidence": 0.92
            }
        })

        assert result["response_text"] is not None
        assert "thank" in result["response_text"].lower()
        assert result["formatted_email"] is not None
        assert "Dear Happy," in result["formatted_email"]
        assert result["error"] is None

    def test_graph_skips_spam_email(self):
        """Test that spam emails result in no response."""
        graph = build_graph()
        result = graph.invoke({
            "sender": "spammer@spam.com",
            "subject": "YOU WON A MILLION DOLLARS!!!",
            "body": "Click here to claim your prize! This is totally not a scam.",
            "classification": {
                "category": "spam",
                "priority": "low",
                "confidence": 0.99
            }
        })

        assert result["response_text"] is None
        assert result["formatted_email"] is None
        assert result["error"] is None  # Not an error, just skipped

    def test_graph_handles_missing_classification(self):
        """Test workflow with missing classification."""
        graph = build_graph()
        result = graph.invoke({
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body content",
            "classification": None
        })

        assert result["response_text"] is None
        assert result["formatted_email"] is None
        assert "without classification" in result["error"]

    def test_graph_handles_missing_body(self):
        """Test workflow with missing email body."""
        graph = build_graph()
        result = graph.invoke({
            "sender": "test@example.com",
            "subject": "Test",
            "body": None,
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            }
        })

        assert result["response_text"] is None
        assert result["formatted_email"] is None
        assert "without email body" in result["error"]

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_preserves_all_state_fields(self, mock_get_client):
        """Test that all state fields are preserved through the workflow."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you for your message. We have received it."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "sender": "john.doe@example.com",
            "subject": "General inquiry",
            "body": "I have a general question.",
            "classification": {
                "category": "other",
                "priority": "low",
                "confidence": 0.75
            }
        })

        # Verify all expected fields exist
        assert "sender" in result
        assert "subject" in result
        assert "body" in result
        assert "classification" in result
        assert "response_text" in result
        assert "formatted_email" in result
        assert "error" in result

        # Verify input values preserved
        assert result["sender"] == "john.doe@example.com"
        assert result["subject"] == "General inquiry"
        assert result["body"] == "I have a general question."
        assert result["classification"]["category"] == "other"

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_handles_llm_error(self, mock_get_client):
        """Test that LLM errors are handled gracefully."""
        mock_get_client.side_effect = Exception("API connection failed")

        graph = build_graph()
        result = graph.invoke({
            "sender": "test@example.com",
            "subject": "Test",
            "body": "Test body content",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.85
            }
        })

        assert result["response_text"] is None
        assert result["formatted_email"] is None
        assert "Response generation failed" in result["error"]

    @patch("agent2_responder.nodes.generate_response.get_openai_client")
    def test_graph_with_missing_sender_and_subject(self, mock_get_client):
        """Test workflow handles missing sender and subject gracefully."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Thank you for reaching out."
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "sender": None,
            "subject": None,
            "body": "I need help with something.",
            "classification": {
                "category": "inquiry",
                "priority": "medium",
                "confidence": 0.80
            }
        })

        assert result["response_text"] is not None
        assert result["formatted_email"] is not None
        assert "To: unknown@example.com" in result["formatted_email"]
        assert "Subject: Re: Your Email" in result["formatted_email"]
        assert "Dear Customer," in result["formatted_email"]
        assert result["error"] is None
