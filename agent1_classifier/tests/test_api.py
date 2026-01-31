"""Tests for the Email Classifier FastAPI server."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from agent1_classifier.api_server import create_app, AppState, app_state


@pytest.fixture
def client():
    """Create a test client with mocked LLM."""
    app = create_app()

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def mock_openai():
    """Mock OpenAI client for all tests."""
    with patch("agent1_classifier.nodes.classify_email.get_openai_client") as mock:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"category": "complaint", "priority": "high", "confidence": 0.95}'
        mock_client.chat.completions.create.return_value = mock_response
        mock.return_value = mock_client
        yield mock


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_returns_healthy(self, client):
        """Test that health endpoint returns healthy status."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "email-classifier"


class TestProcessEndpoint:
    """Tests for the /process endpoint."""

    def test_process_returns_thread_id(self, client, mock_openai):
        """Test that process endpoint returns a thread_id."""
        response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Test\n\nTest body"}
        )

        assert response.status_code == 200
        data = response.json()
        assert "thread_id" in data
        assert data["thread_id"] is not None
        assert len(data["thread_id"]) > 0

    def test_process_returns_completed_status(self, client, mock_openai):
        """Test that process endpoint returns completed status for valid email."""
        response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Test\n\nTest body"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"

    def test_process_returns_classification_result(self, client, mock_openai):
        """Test that process endpoint returns classification in result."""
        response = client.post(
            "/process",
            json={"raw_email": "From: angry@customer.com\nSubject: Broken!\n\nThis is terrible!"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["result"] is not None
        assert "classification" in data["result"]
        assert data["result"]["classification"]["category"] == "complaint"

    def test_process_returns_parsed_fields(self, client, mock_openai):
        """Test that process endpoint returns parsed email fields."""
        response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Hello\n\nBody content here"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["result"]["sender"] == "test@example.com"
        assert data["result"]["subject"] == "Hello"
        assert data["result"]["body"] == "Body content here"

    def test_process_handles_empty_email(self, client):
        """Test that process handles empty email gracefully."""
        response = client.post(
            "/process",
            json={"raw_email": ""}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["result"]["error"] == "Empty email provided"

    def test_process_requires_raw_email_field(self, client):
        """Test that process endpoint requires raw_email field."""
        response = client.post(
            "/process",
            json={}
        )

        assert response.status_code == 422  # Validation error


class TestStatusEndpoint:
    """Tests for the /status/{thread_id} endpoint."""

    def test_status_returns_not_found_for_unknown_thread(self, client):
        """Test that status returns not_found for unknown thread_id."""
        response = client.get("/status/unknown-thread-id")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "not_found"
        assert data["thread_id"] == "unknown-thread-id"

    def test_status_returns_completed_for_processed_email(self, client, mock_openai):
        """Test that status returns completed for a processed email."""
        # First, process an email
        process_response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Test\n\nTest body"}
        )
        thread_id = process_response.json()["thread_id"]

        # Then check status
        status_response = client.get(f"/status/{thread_id}")

        assert status_response.status_code == 200
        data = status_response.json()
        assert data["status"] == "completed"
        assert data["thread_id"] == thread_id
        assert data["result"] is not None

    def test_status_returns_result_with_classification(self, client, mock_openai):
        """Test that status result includes classification."""
        # Process an email
        process_response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Test\n\nTest body"}
        )
        thread_id = process_response.json()["thread_id"]

        # Check status
        status_response = client.get(f"/status/{thread_id}")

        data = status_response.json()
        assert "classification" in data["result"]


class TestResumeEndpoint:
    """Tests for the /resume/{thread_id} endpoint."""

    def test_resume_returns_404_for_unknown_thread(self, client):
        """Test that resume returns 404 for unknown thread_id."""
        response = client.post(
            "/resume/unknown-thread-id",
            json={"decision": {"category": "complaint"}}
        )

        assert response.status_code == 404

    def test_resume_returns_400_for_completed_workflow(self, client, mock_openai):
        """Test that resume returns 400 for already completed workflow."""
        # First, process an email (it will complete, not pause)
        process_response = client.post(
            "/process",
            json={"raw_email": "From: test@example.com\nSubject: Test\n\nTest body"}
        )
        thread_id = process_response.json()["thread_id"]

        # Try to resume a completed workflow
        resume_response = client.post(
            f"/resume/{thread_id}",
            json={"decision": {"category": "complaint"}}
        )

        assert resume_response.status_code == 400
        assert "not paused" in resume_response.json()["detail"]


class TestAPIIntegration:
    """Integration tests for the full API flow."""

    def test_full_flow_process_and_status(self, client, mock_openai):
        """Test full flow: process email, then check status."""
        # Step 1: Process email
        process_response = client.post(
            "/process",
            json={
                "raw_email": """From: customer@example.com
Subject: Product Issue

Hi, I have a problem with my recent order.
The item arrived damaged.

Thanks,
Customer"""
            }
        )

        assert process_response.status_code == 200
        process_data = process_response.json()
        assert process_data["status"] == "completed"
        thread_id = process_data["thread_id"]

        # Step 2: Check status
        status_response = client.get(f"/status/{thread_id}")

        assert status_response.status_code == 200
        status_data = status_response.json()
        assert status_data["status"] == "completed"
        assert status_data["result"]["sender"] == "customer@example.com"
        assert status_data["result"]["subject"] == "Product Issue"
        assert status_data["result"]["classification"]["category"] == "complaint"

    def test_multiple_concurrent_requests(self, client, mock_openai):
        """Test that multiple requests get unique thread_ids."""
        emails = [
            "From: user1@example.com\nSubject: Test 1\n\nBody 1",
            "From: user2@example.com\nSubject: Test 2\n\nBody 2",
            "From: user3@example.com\nSubject: Test 3\n\nBody 3",
        ]

        thread_ids = []
        for email in emails:
            response = client.post("/process", json={"raw_email": email})
            assert response.status_code == 200
            thread_ids.append(response.json()["thread_id"])

        # All thread_ids should be unique
        assert len(thread_ids) == len(set(thread_ids))

    def test_each_thread_has_own_state(self, client, mock_openai):
        """Test that each thread maintains its own state."""
        # Process two different emails
        response1 = client.post(
            "/process",
            json={"raw_email": "From: user1@example.com\nSubject: Subject 1\n\nBody 1"}
        )
        response2 = client.post(
            "/process",
            json={"raw_email": "From: user2@example.com\nSubject: Subject 2\n\nBody 2"}
        )

        thread_id1 = response1.json()["thread_id"]
        thread_id2 = response2.json()["thread_id"]

        # Check each thread has correct state
        status1 = client.get(f"/status/{thread_id1}").json()
        status2 = client.get(f"/status/{thread_id2}").json()

        assert status1["result"]["sender"] == "user1@example.com"
        assert status2["result"]["sender"] == "user2@example.com"
        assert status1["result"]["subject"] == "Subject 1"
        assert status2["result"]["subject"] == "Subject 2"
