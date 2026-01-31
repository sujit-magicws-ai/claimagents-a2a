"""Tests for the Agent Card definition."""

import pytest
from agent1_classifier.agent_card import get_agent_card, AGENT_CARD


class TestGetAgentCard:
    """Tests for the get_agent_card function."""

    def test_returns_agent_card(self):
        """Should return an AgentCard instance."""
        card = get_agent_card()
        assert card is not None

    def test_default_name(self):
        """Should have the correct agent name."""
        card = get_agent_card()
        assert card.name == "EmailClassifier"

    def test_default_version(self):
        """Should have version 1.0.0."""
        card = get_agent_card()
        assert card.version == "1.0.0"

    def test_description_includes_categories(self):
        """Description should mention email categories."""
        card = get_agent_card()
        assert "complaint" in card.description.lower()
        assert "inquiry" in card.description.lower()
        assert "feedback" in card.description.lower()
        assert "spam" in card.description.lower()

    def test_description_includes_priorities(self):
        """Description should mention priority levels."""
        card = get_agent_card()
        assert "high" in card.description.lower()
        assert "medium" in card.description.lower()
        assert "low" in card.description.lower()

    def test_has_classify_email_skill(self):
        """Should have a classify_email skill."""
        card = get_agent_card()
        assert len(card.skills) >= 1
        skill_ids = [s.id for s in card.skills]
        assert "classify_email" in skill_ids

    def test_skill_has_description(self):
        """The classify_email skill should have a description."""
        card = get_agent_card()
        classify_skill = next(s for s in card.skills if s.id == "classify_email")
        assert classify_skill.description
        assert len(classify_skill.description) > 10

    def test_skill_has_tags(self):
        """The classify_email skill should have tags."""
        card = get_agent_card()
        classify_skill = next(s for s in card.skills if s.id == "classify_email")
        assert classify_skill.tags
        assert len(classify_skill.tags) > 0
        assert "email" in classify_skill.tags

    def test_default_url(self):
        """Default URL should use localhost:8001."""
        card = get_agent_card()
        assert card.url == "http://localhost:8001"

    def test_custom_host_and_port(self):
        """Should accept custom host and port."""
        card = get_agent_card(host="agent1.example.com", port=9000)
        assert card.url == "http://agent1.example.com:9000"

    def test_custom_host_only(self):
        """Should accept custom host with default port."""
        card = get_agent_card(host="myhost")
        assert card.url == "http://myhost:8001"

    def test_custom_port_only(self):
        """Should accept custom port with default host."""
        card = get_agent_card(port=8080)
        assert card.url == "http://localhost:8080"

    def test_has_capabilities(self):
        """Should have capabilities defined."""
        card = get_agent_card()
        assert card.capabilities is not None

    def test_has_default_input_modes(self):
        """Should have default input modes."""
        card = get_agent_card()
        assert card.default_input_modes
        assert "text" in card.default_input_modes

    def test_has_default_output_modes(self):
        """Should have default output modes."""
        card = get_agent_card()
        assert card.default_output_modes
        assert "text" in card.default_output_modes


class TestAgentCardConstant:
    """Tests for the AGENT_CARD constant."""

    def test_agent_card_exists(self):
        """AGENT_CARD constant should be defined."""
        assert AGENT_CARD is not None

    def test_agent_card_is_default(self):
        """AGENT_CARD should match default get_agent_card()."""
        default = get_agent_card()
        assert AGENT_CARD.name == default.name
        assert AGENT_CARD.version == default.version
        assert AGENT_CARD.url == default.url
