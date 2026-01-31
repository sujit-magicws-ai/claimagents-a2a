"""Agent Card definition for the Email Classifier agent.

The Agent Card is a JSON document that describes the agent's capabilities,
skills, and endpoint URL. It's served at /.well-known/agent.json for discovery.
"""

from a2a.types import AgentCard, AgentSkill, AgentCapabilities


def get_agent_card(host: str = "localhost", port: int = 8001) -> AgentCard:
    """Create the Agent Card for the Email Classifier.

    Args:
        host: Hostname where the agent is running
        port: Port where the A2A server is listening

    Returns:
        AgentCard describing this agent's capabilities
    """
    return AgentCard(
        name="EmailClassifier",
        description="Parses and classifies emails by category and priority. "
                    "Categories: complaint, inquiry, feedback, spam, other. "
                    "Priorities: high, medium, low.",
        version="1.0.0",
        url=f"http://{host}:{port}",
        capabilities=AgentCapabilities(
            streaming=False,
            pushNotifications=False,
            stateTransitionHistory=True
        ),
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        skills=[
            AgentSkill(
                id="classify_email",
                name="Classify Email",
                description="Parse a raw email string and classify it by category and priority. "
                            "Returns sender, subject, body, and classification with confidence score.",
                tags=["email", "classification", "nlp"]
            )
        ]
    )


# Default agent card for local development
AGENT_CARD = get_agent_card()
