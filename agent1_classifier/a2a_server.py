"""A2A Server for the Email Classifier agent.

Provides A2A protocol endpoints:
- GET /.well-known/agent.json - Agent discovery (returns agent card)
- POST /a2a/ - Message send/receive (JSON-RPC)
"""

from typing import Optional

from fastapi import FastAPI
from a2a.server.apps import A2AFastAPIApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from langgraph.checkpoint.memory import MemorySaver

from .agent_card import get_agent_card
from .agent_executor import EmailClassifierExecutor


def create_a2a_app(
    host: str = "localhost",
    port: int = 8001,
    checkpointer: Optional[MemorySaver] = None
) -> FastAPI:
    """Create and configure the A2A FastAPI application.

    Args:
        host: Hostname for the agent card URL
        port: Port for the agent card URL
        checkpointer: Optional checkpointer for LangGraph state persistence.
                      If None, a new MemorySaver is created.

    Returns:
        Configured FastAPI application with A2A endpoints
    """
    # Create the agent card with the correct URL
    agent_card = get_agent_card(host=host, port=port)

    # Create the executor that bridges A2A to LangGraph
    executor = EmailClassifierExecutor(checkpointer=checkpointer)

    # Create task store for tracking A2A tasks
    task_store = InMemoryTaskStore()

    # Create the request handler that processes A2A messages
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=task_store
    )

    # Create the A2A FastAPI application
    a2a_app = A2AFastAPIApplication(
        agent_card=agent_card,
        http_handler=request_handler
    )

    # Create the FastAPI app wrapper
    app = FastAPI(
        title="Email Classifier A2A Server",
        description="A2A protocol server for email classification agent",
        version="1.0.0"
    )

    # Mount the A2A application
    # This adds /.well-known/agent.json and /a2a/ endpoints
    app.mount("/", a2a_app.build())

    return app


def create_a2a_app_with_shared_state(
    executor: EmailClassifierExecutor,
    host: str = "localhost",
    port: int = 8001
) -> FastAPI:
    """Create A2A app with a shared executor instance.

    Use this when you want to share state between FastAPI and A2A servers.

    Args:
        executor: Pre-configured EmailClassifierExecutor instance
        host: Hostname for the agent card URL
        port: Port for the agent card URL

    Returns:
        Configured FastAPI application with A2A endpoints
    """
    agent_card = get_agent_card(host=host, port=port)
    task_store = InMemoryTaskStore()

    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=task_store
    )

    a2a_app = A2AFastAPIApplication(
        agent_card=agent_card,
        http_handler=request_handler
    )

    app = FastAPI(
        title="Email Classifier A2A Server",
        description="A2A protocol server for email classification agent",
        version="1.0.0"
    )

    app.mount("/", a2a_app.build())

    return app


# For running directly with uvicorn: uvicorn agent1_classifier.a2a_server:app
app = create_a2a_app()
