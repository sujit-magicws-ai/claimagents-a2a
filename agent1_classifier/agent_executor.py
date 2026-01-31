"""Agent Executor that bridges A2A protocol with LangGraph.

The AgentExecutor receives A2A requests, invokes the LangGraph workflow,
and returns results in A2A format.
"""

import json
from typing import Optional

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState
from a2a.utils import new_agent_text_message, new_task
from langgraph.checkpoint.memory import MemorySaver

from .graph import build_graph


class EmailClassifierExecutor(AgentExecutor):
    """Bridges A2A protocol with the Email Classifier LangGraph agent."""

    def __init__(self, checkpointer: Optional[MemorySaver] = None):
        """Initialize the executor with a LangGraph workflow.

        Args:
            checkpointer: Optional checkpointer for state persistence.
                          If None, a new MemorySaver is created.
        """
        self.checkpointer = checkpointer or MemorySaver()
        self.graph = build_graph(checkpointer=self.checkpointer)

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Execute the email classification workflow.

        Args:
            context: A2A request context containing the message
            event_queue: Queue for sending task status updates
        """
        # Extract the raw email from the user's message
        query = context.get_user_input()
        task = context.current_task

        # Create a new task if one doesn't exist
        if not task:
            task = new_task(context.message)
            event_queue.enqueue_event(task)

        # Create task updater for status updates
        # Note: SDK uses snake_case for attribute access (context_id)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        updater.update_status(TaskState.working)

        try:
            # Configure LangGraph with context ID as thread ID for persistence
            config = {"configurable": {"thread_id": task.context_id}}

            # Invoke the LangGraph workflow
            result = self.graph.invoke(
                {"raw_email": query},
                config
            )

            # Check if the workflow completed or is paused (human review needed)
            state = self.graph.get_state(config)

            if state.next:
                # Workflow is paused - needs human input
                updater.update_status(TaskState.input_required)

                # Include current state in the response
                response_data = {
                    "status": "paused",
                    "sender": result.get("sender"),
                    "subject": result.get("subject"),
                    "body": result.get("body"),
                    "classification": result.get("classification"),
                    "message": "Low confidence classification. Human review required."
                }
                updater.add_artifact(
                    new_agent_text_message(json.dumps(response_data, indent=2))
                )
            else:
                # Workflow completed successfully
                updater.update_status(TaskState.completed)

                # Build response with full classification result
                response_data = {
                    "status": "completed",
                    "sender": result.get("sender"),
                    "subject": result.get("subject"),
                    "body": result.get("body"),
                    "classification": result.get("classification")
                }

                # Include error if present
                if result.get("error"):
                    response_data["error"] = result["error"]

                updater.add_artifact(
                    new_agent_text_message(json.dumps(response_data, indent=2))
                )

        except Exception as e:
            # Handle errors
            updater.update_status(TaskState.failed)
            error_response = {
                "status": "failed",
                "error": str(e)
            }
            updater.add_artifact(
                new_agent_text_message(json.dumps(error_response, indent=2))
            )

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Cancel an ongoing task.

        Args:
            context: A2A request context
            event_queue: Queue for sending task status updates
        """
        task = context.current_task
        if task:
            updater = TaskUpdater(event_queue, task.id, task.context_id)
            updater.update_status(TaskState.canceled)
