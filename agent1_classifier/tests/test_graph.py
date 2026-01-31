"""Tests for the Email Classifier graph workflow."""

import pytest
from unittest.mock import patch, MagicMock

from agent1_classifier.graph import build_graph


class TestBuildGraph:
    """Tests for the build_graph function."""

    def test_graph_compiles(self):
        """Test that the graph compiles without errors."""
        graph = build_graph()
        assert graph is not None

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_graph_processes_complaint_email(self, mock_get_client):
        """Test full workflow with a complaint email."""
        # Mock LLM response
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "complaint", "priority": "high", "confidence": 0.92}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "raw_email": """From: angry@customer.com
Subject: Product Broken!

This is terrible! The product stopped working after one day.
I demand a refund!
"""
        })

        assert result["sender"] == "angry@customer.com"
        assert result["subject"] == "Product Broken!"
        assert "terrible" in result["body"]
        assert result["classification"]["category"] == "complaint"
        assert result["classification"]["priority"] == "high"
        assert result["error"] is None

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_graph_processes_inquiry_email(self, mock_get_client):
        """Test full workflow with an inquiry email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "inquiry", "priority": "medium", "confidence": 0.88}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "raw_email": """From: curious@user.com
Subject: Question about pricing

Hi, I would like to know more about your enterprise pricing plans.
Do you offer volume discounts?
"""
        })

        assert result["sender"] == "curious@user.com"
        assert result["subject"] == "Question about pricing"
        assert result["classification"]["category"] == "inquiry"
        assert result["classification"]["priority"] == "medium"

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_graph_processes_feedback_email(self, mock_get_client):
        """Test full workflow with a feedback email."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "feedback", "priority": "low", "confidence": 0.95}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "raw_email": """From: happy@customer.com
Subject: Great product!

Just wanted to say I love your product. Keep up the good work!
"""
        })

        assert result["classification"]["category"] == "feedback"
        assert result["classification"]["priority"] == "low"
        assert result["classification"]["confidence"] == 0.95

    def test_graph_handles_empty_email(self):
        """Test workflow with empty email input."""
        graph = build_graph()
        result = graph.invoke({
            "raw_email": ""
        })

        assert result["sender"] is None
        assert result["subject"] is None
        assert result["body"] is None
        assert result["error"] == "Empty email provided"
        assert result["classification"] is None

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_graph_handles_email_without_body(self, mock_get_client):
        """Test workflow with email missing body content."""
        graph = build_graph()
        result = graph.invoke({
            "raw_email": """From: test@example.com
Subject: No body here
"""
        })

        assert result["sender"] == "test@example.com"
        assert result["subject"] == "No body here"
        assert result["body"] is None
        assert result["classification"] is None
        assert "without body content" in result["error"]

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_graph_preserves_all_state_fields(self, mock_get_client):
        """Test that all state fields are preserved through the workflow."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        # Use high confidence to avoid human review
        mock_response.choices[0].message.content = '{"category": "other", "priority": "low", "confidence": 0.85}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        graph = build_graph()
        result = graph.invoke({
            "raw_email": """From: John Doe <john@example.com>
Subject: General message

This is a general message.
"""
        })

        # Verify all expected fields exist
        assert "raw_email" in result
        assert "sender" in result
        assert "subject" in result
        assert "body" in result
        assert "classification" in result
        assert "error" in result

        # Verify values
        assert result["sender"] == "john@example.com"
        assert result["subject"] == "General message"
        assert result["body"] == "This is a general message."
        assert result["classification"]["category"] == "other"


class TestHumanReviewFlow:
    """Tests for the human review workflow."""

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_low_confidence_triggers_pause(self, mock_get_client):
        """Low confidence should pause workflow for human review."""
        from langgraph.checkpoint.memory import MemorySaver

        mock_client = MagicMock()
        mock_response = MagicMock()
        # Low confidence triggers human review
        mock_response.choices[0].message.content = '{"category": "other", "priority": "medium", "confidence": 0.6}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "test-low-confidence"}}
        result = graph.invoke({
            "raw_email": """From: user@example.com
Subject: Unclear message

This message is ambiguous.
"""
        }, config)

        # Check workflow state
        state = graph.get_state(config)

        # Should be paused at human_review
        assert state.next == ("human_review",)

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_high_confidence_skips_human_review(self, mock_get_client):
        """High confidence should complete without human review."""
        from langgraph.checkpoint.memory import MemorySaver

        mock_client = MagicMock()
        mock_response = MagicMock()
        # High confidence skips human review
        mock_response.choices[0].message.content = '{"category": "complaint", "priority": "high", "confidence": 0.95}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "test-high-confidence"}}
        result = graph.invoke({
            "raw_email": """From: angry@customer.com
Subject: Broken product

This is clearly a complaint!
"""
        }, config)

        # Check workflow state
        state = graph.get_state(config)

        # Should be completed (no next steps)
        assert state.next == ()
        assert result["classification"]["category"] == "complaint"

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_resume_after_human_approval(self, mock_get_client):
        """Resuming with approval should complete workflow."""
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.types import Command

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "inquiry", "priority": "low", "confidence": 0.5}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "test-resume-approval"}}

        # First invocation - should pause
        graph.invoke({
            "raw_email": """From: test@example.com
Subject: Question

Is this an inquiry?
"""
        }, config)

        # Resume with approval
        result = graph.invoke(
            Command(resume={"approved": True, "notes": "Looks correct"}),
            config
        )

        # Should be completed now
        state = graph.get_state(config)
        assert state.next == ()
        assert result["review_completed"] is True
        assert result["human_review"]["approved"] is True

    @patch("agent1_classifier.nodes.classify_email.get_openai_client")
    def test_resume_with_corrections(self, mock_get_client):
        """Resuming with corrections should update classification."""
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.types import Command

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "other", "priority": "low", "confidence": 0.4}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "test-resume-corrections"}}

        # First invocation - should pause
        graph.invoke({
            "raw_email": """From: test@example.com
Subject: Issue

Something is wrong.
"""
        }, config)

        # Resume with corrections
        result = graph.invoke(
            Command(resume={
                "approved": False,
                "corrected_category": "complaint",
                "corrected_priority": "high"
            }),
            config
        )

        # Should be completed with corrected classification
        state = graph.get_state(config)
        assert state.next == ()
        assert result["classification"]["category"] == "complaint"
        assert result["classification"]["priority"] == "high"
        assert result["classification"]["confidence"] == 1.0  # Human-verified
