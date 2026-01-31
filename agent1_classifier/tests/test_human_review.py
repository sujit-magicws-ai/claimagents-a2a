"""Tests for the human review node and confidence routing."""

import pytest
from unittest.mock import patch, MagicMock

from agent1_classifier.nodes.human_review import human_review, check_confidence
from agent1_classifier.state import CONFIDENCE_THRESHOLD


class TestCheckConfidence:
    """Tests for the check_confidence routing function."""

    def test_routes_to_end_when_high_confidence(self):
        """Should route to 'end' when confidence >= threshold."""
        state = {
            "classification": {
                "category": "complaint",
                "priority": "high",
                "confidence": 0.95
            }
        }
        result = check_confidence(state)
        assert result == "end"

    def test_routes_to_human_review_when_low_confidence(self):
        """Should route to 'human_review' when confidence < threshold."""
        state = {
            "classification": {
                "category": "other",
                "priority": "medium",
                "confidence": 0.6
            }
        }
        result = check_confidence(state)
        assert result == "human_review"

    def test_routes_to_end_at_threshold(self):
        """Should route to 'end' when confidence equals threshold."""
        state = {
            "classification": {
                "category": "inquiry",
                "priority": "low",
                "confidence": CONFIDENCE_THRESHOLD
            }
        }
        result = check_confidence(state)
        assert result == "end"

    def test_routes_to_human_review_just_below_threshold(self):
        """Should route to 'human_review' when just below threshold."""
        state = {
            "classification": {
                "category": "feedback",
                "priority": "medium",
                "confidence": CONFIDENCE_THRESHOLD - 0.01
            }
        }
        result = check_confidence(state)
        assert result == "human_review"

    def test_routes_to_end_when_error_present(self):
        """Should route to 'end' when there's an error."""
        state = {
            "error": "Some error occurred",
            "classification": {
                "category": "other",
                "priority": "low",
                "confidence": 0.3
            }
        }
        result = check_confidence(state)
        assert result == "end"

    def test_routes_to_end_when_no_classification(self):
        """Should route to 'end' when classification is missing."""
        state = {
            "raw_email": "test email"
        }
        result = check_confidence(state)
        assert result == "end"

    def test_routes_to_end_when_classification_is_none(self):
        """Should route to 'end' when classification is None."""
        state = {
            "classification": None
        }
        result = check_confidence(state)
        assert result == "end"

    def test_routes_to_human_review_when_confidence_zero(self):
        """Should route to 'human_review' when confidence is 0."""
        state = {
            "classification": {
                "category": "spam",
                "priority": "low",
                "confidence": 0.0
            }
        }
        result = check_confidence(state)
        assert result == "human_review"

    def test_routes_to_human_review_when_confidence_missing(self):
        """Should route to 'human_review' when confidence is missing."""
        state = {
            "classification": {
                "category": "other",
                "priority": "medium"
            }
        }
        result = check_confidence(state)
        assert result == "human_review"


class TestHumanReviewNode:
    """Tests for the human_review node function."""

    def test_interrupt_contains_email_context(self):
        """Interrupt request should contain email context."""
        state = {
            "sender": "test@example.com",
            "subject": "Test Subject",
            "body": "Test body content",
            "classification": {
                "category": "other",
                "priority": "medium",
                "confidence": 0.5
            }
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {"approved": True}
            human_review(state)

            # Check interrupt was called with correct structure
            call_args = mock_interrupt.call_args[0][0]
            assert call_args["email"]["sender"] == "test@example.com"
            assert call_args["email"]["subject"] == "Test Subject"
            assert call_args["email"]["body"] == "Test body content"

    def test_interrupt_contains_proposed_classification(self):
        """Interrupt request should contain proposed classification."""
        state = {
            "classification": {
                "category": "complaint",
                "priority": "high",
                "confidence": 0.7
            }
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {"approved": True}
            human_review(state)

            call_args = mock_interrupt.call_args[0][0]
            assert call_args["proposed_classification"]["category"] == "complaint"
            assert call_args["proposed_classification"]["priority"] == "high"
            assert call_args["proposed_classification"]["confidence"] == 0.7

    def test_interrupt_contains_threshold(self):
        """Interrupt request should contain confidence threshold."""
        state = {
            "classification": {"category": "other", "priority": "low", "confidence": 0.5}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {"approved": True}
            human_review(state)

            call_args = mock_interrupt.call_args[0][0]
            assert call_args["threshold"] == CONFIDENCE_THRESHOLD

    def test_approved_returns_review_completed(self):
        """Approved review should set review_completed to True."""
        state = {
            "classification": {"category": "inquiry", "priority": "medium", "confidence": 0.6}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {"approved": True}
            result = human_review(state)

            assert result["review_completed"] is True
            assert result["human_review"]["approved"] is True

    def test_approved_preserves_original_classification(self):
        """Approved review should not change classification."""
        state = {
            "classification": {"category": "feedback", "priority": "low", "confidence": 0.7}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {"approved": True}
            result = human_review(state)

            # Should not include classification update
            assert "classification" not in result

    def test_rejected_with_corrections_updates_classification(self):
        """Rejected review with corrections should update classification."""
        state = {
            "classification": {"category": "other", "priority": "medium", "confidence": 0.5}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {
                "approved": False,
                "corrected_category": "complaint",
                "corrected_priority": "high"
            }
            result = human_review(state)

            assert result["classification"]["category"] == "complaint"
            assert result["classification"]["priority"] == "high"
            assert result["classification"]["confidence"] == 1.0  # Human-verified

    def test_rejected_sets_human_review_details(self):
        """Rejected review should set human_review details."""
        state = {
            "classification": {"category": "other", "priority": "low", "confidence": 0.4}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {
                "approved": False,
                "corrected_category": "spam",
                "corrected_priority": "low",
                "notes": "This is clearly spam"
            }
            result = human_review(state)

            assert result["human_review"]["approved"] is False
            assert result["human_review"]["corrected_category"] == "spam"
            assert result["human_review"]["corrected_priority"] == "low"
            assert result["human_review"]["notes"] == "This is clearly spam"

    def test_approved_with_notes(self):
        """Approved review should preserve notes."""
        state = {
            "classification": {"category": "inquiry", "priority": "medium", "confidence": 0.75}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = {
                "approved": True,
                "notes": "Classification looks correct"
            }
            result = human_review(state)

            assert result["human_review"]["approved"] is True
            assert result["human_review"]["notes"] == "Classification looks correct"

    def test_none_input_auto_approves(self):
        """None input should auto-approve with note."""
        state = {
            "classification": {"category": "other", "priority": "medium", "confidence": 0.6}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            mock_interrupt.return_value = None
            result = human_review(state)

            assert result["review_completed"] is True
            assert result["human_review"]["approved"] is True
            assert "auto-approved" in result["human_review"]["notes"]

    def test_partial_corrections_use_defaults(self):
        """Partial corrections should use original values for missing fields."""
        state = {
            "classification": {"category": "inquiry", "priority": "high", "confidence": 0.5}
        }

        with patch('agent1_classifier.nodes.human_review.interrupt') as mock_interrupt:
            # Only correcting category, not priority
            mock_interrupt.return_value = {
                "approved": False,
                "corrected_category": "complaint"
            }
            result = human_review(state)

            assert result["classification"]["category"] == "complaint"
            assert result["classification"]["priority"] == "high"  # Original preserved


class TestConfidenceThreshold:
    """Tests for the confidence threshold constant."""

    def test_threshold_is_0_8(self):
        """Confidence threshold should be 0.8."""
        assert CONFIDENCE_THRESHOLD == 0.8

    def test_threshold_is_float(self):
        """Confidence threshold should be a float."""
        assert isinstance(CONFIDENCE_THRESHOLD, float)
