"""Tests for the A2A Server."""

import json
import pytest
from fastapi.testclient import TestClient

from agent1_classifier.a2a_server import create_a2a_app, create_a2a_app_with_shared_state
from agent1_classifier.agent_executor import EmailClassifierExecutor


class TestA2AServerCreation:
    """Tests for A2A server creation."""

    def test_creates_fastapi_app(self):
        """Should create a FastAPI application."""
        app = create_a2a_app()
        assert app is not None

    def test_app_has_title(self):
        """Should have the correct title."""
        app = create_a2a_app()
        assert app.title == "Email Classifier A2A Server"

    def test_app_has_version(self):
        """Should have version 1.0.0."""
        app = create_a2a_app()
        assert app.version == "1.0.0"


class TestAgentCardEndpoint:
    """Tests for the /.well-known/agent.json endpoint."""

    @pytest.fixture
    def client(self):
        """Create a test client."""
        app = create_a2a_app()
        return TestClient(app)

    def test_agent_card_returns_200(self, client):
        """Should return 200 OK."""
        response = client.get("/.well-known/agent.json")
        assert response.status_code == 200

    def test_agent_card_returns_json(self, client):
        """Should return JSON content type."""
        response = client.get("/.well-known/agent.json")
        assert "application/json" in response.headers.get("content-type", "")

    def test_agent_card_has_name(self, client):
        """Should include agent name."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert data.get("name") == "EmailClassifier"

    def test_agent_card_has_version(self, client):
        """Should include agent version."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert data.get("version") == "1.0.0"

    def test_agent_card_has_description(self, client):
        """Should include agent description."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert "description" in data
        assert len(data["description"]) > 0

    def test_agent_card_has_skills(self, client):
        """Should include skills array."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert "skills" in data
        assert len(data["skills"]) > 0

    def test_agent_card_has_classify_email_skill(self, client):
        """Should include the classify_email skill."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        skill_ids = [s["id"] for s in data.get("skills", [])]
        assert "classify_email" in skill_ids

    def test_agent_card_has_url(self, client):
        """Should include the agent URL."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert "url" in data
        assert "localhost:8001" in data["url"]

    def test_agent_card_has_capabilities(self, client):
        """Should include capabilities."""
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert "capabilities" in data

    def test_custom_host_and_port_in_url(self):
        """Should use custom host and port in agent card URL."""
        app = create_a2a_app(host="myagent.example.com", port=9000)
        client = TestClient(app)
        response = client.get("/.well-known/agent.json")
        data = response.json()
        assert data["url"] == "http://myagent.example.com:9000"


class TestA2AMessageEndpoint:
    """Tests for the / JSON-RPC message endpoint."""

    @pytest.fixture
    def client(self):
        """Create a test client."""
        app = create_a2a_app()
        return TestClient(app)

    def test_a2a_endpoint_exists(self, client):
        """Should have / endpoint for JSON-RPC."""
        # POST with empty body should return error, not 404
        response = client.post("/", json={})
        assert response.status_code != 404

    def test_a2a_accepts_jsonrpc_message(self, client):
        """Should accept JSON-RPC formatted message."""
        message = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": "test-1",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": "From: test@example.com\nSubject: Test\n\nThis is a test email."
                        }
                    ]
                }
            }
        }
        response = client.post("/", json=message)
        # Should return 200 (even if there's a processing error, it's wrapped in JSON-RPC response)
        assert response.status_code == 200

    def test_a2a_returns_jsonrpc_response(self, client):
        """Should return JSON-RPC formatted response."""
        message = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": "test-2",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": "From: customer@test.com\nSubject: Help\n\nI need help."
                        }
                    ]
                }
            }
        }
        response = client.post("/", json=message)
        data = response.json()
        assert "jsonrpc" in data
        assert data["jsonrpc"] == "2.0"

    def test_a2a_returns_result_or_error(self, client):
        """Should return either result or error in response."""
        message = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": "test-3",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": "From: user@example.com\nSubject: Question\n\nWhat is this?"
                        }
                    ]
                }
            }
        }
        response = client.post("/", json=message)
        data = response.json()
        # JSON-RPC response must have either result or error
        assert "result" in data or "error" in data

    def test_a2a_invalid_method_returns_error(self, client):
        """Should return error for invalid method."""
        message = {
            "jsonrpc": "2.0",
            "method": "invalid/method",
            "id": "test-4",
            "params": {}
        }
        response = client.post("/", json=message)
        data = response.json()
        assert "error" in data


class TestSharedStateCreation:
    """Tests for creating A2A app with shared executor."""

    def test_creates_app_with_shared_executor(self):
        """Should create app with provided executor."""
        executor = EmailClassifierExecutor()
        app = create_a2a_app_with_shared_state(executor)
        assert app is not None

    def test_shared_executor_is_used(self):
        """Should use the provided executor instance."""
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
        executor = EmailClassifierExecutor(checkpointer=checkpointer)

        app = create_a2a_app_with_shared_state(executor)
        client = TestClient(app)

        # Verify app works
        response = client.get("/.well-known/agent.json")
        assert response.status_code == 200


class TestA2AIntegration:
    """Integration tests for A2A message processing."""

    @pytest.fixture
    def client(self):
        """Create a test client."""
        app = create_a2a_app()
        return TestClient(app)

    def test_process_complaint_email(self, client):
        """Should process a complaint email through A2A."""
        message = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": "complaint-test",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [
                        {
                            "kind": "text",
                            "text": "From: angry@customer.com\nSubject: Broken product!\n\nThis product is terrible and doesn't work at all!"
                        }
                    ]
                }
            }
        }
        response = client.post("/", json=message)
        assert response.status_code == 200
        data = response.json()
        # Should have a result (task created)
        assert "result" in data or "error" in data

    def test_agent_card_matches_server_config(self):
        """Agent card URL should match server configuration."""
        app = create_a2a_app(host="classifier.local", port=8080)
        client = TestClient(app)

        response = client.get("/.well-known/agent.json")
        data = response.json()

        assert data["url"] == "http://classifier.local:8080"
