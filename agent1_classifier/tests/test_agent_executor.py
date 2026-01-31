"""Tests for the Agent Executor that bridges A2A and LangGraph."""

import json
import pytest
from unittest.mock import Mock, AsyncMock, patch, MagicMock

from agent1_classifier.agent_executor import EmailClassifierExecutor


class TestEmailClassifierExecutorInit:
    """Tests for EmailClassifierExecutor initialization."""

    def test_creates_graph(self):
        """Should create a LangGraph workflow on init."""
        executor = EmailClassifierExecutor()
        assert executor.graph is not None

    def test_creates_default_checkpointer(self):
        """Should create a MemorySaver if none provided."""
        executor = EmailClassifierExecutor()
        assert executor.checkpointer is not None

    def test_accepts_custom_checkpointer(self):
        """Should accept a custom checkpointer."""
        from langgraph.checkpoint.memory import MemorySaver
        custom_checkpointer = MemorySaver()
        executor = EmailClassifierExecutor(checkpointer=custom_checkpointer)
        assert executor.checkpointer is custom_checkpointer


class TestEmailClassifierExecutorExecute:
    """Tests for the execute method."""

    @pytest.fixture
    def executor(self):
        """Create an executor instance."""
        return EmailClassifierExecutor()

    @pytest.fixture
    def mock_context(self):
        """Create a mock RequestContext."""
        context = Mock()
        context.get_user_input.return_value = (
            "From: customer@example.com\n"
            "Subject: Product Issue\n\n"
            "I have a problem with my order."
        )
        context.current_task = None
        context.message = Mock()
        return context

    @pytest.fixture
    def mock_event_queue(self):
        """Create a mock EventQueue."""
        queue = Mock()
        queue.enqueue_event = Mock()
        return queue

    @pytest.mark.asyncio
    async def test_creates_new_task_when_none_exists(self, executor, mock_context, mock_event_queue):
        """Should create a new task if current_task is None."""
        with patch('agent1_classifier.agent_executor.new_task') as mock_new_task:
            mock_task = Mock()
            mock_task.id = "test-task-id"
            mock_task.context_id = "test-context-id"  # snake_case for attribute access
            mock_new_task.return_value = mock_task

            with patch('agent1_classifier.agent_executor.TaskUpdater'):
                with patch.object(executor.graph, 'invoke') as mock_invoke:
                    mock_invoke.return_value = {
                        "sender": "customer@example.com",
                        "subject": "Product Issue",
                        "body": "I have a problem with my order.",
                        "classification": {
                            "category": "complaint",
                            "priority": "high",
                            "confidence": 0.95
                        }
                    }
                    with patch.object(executor.graph, 'get_state') as mock_get_state:
                        mock_state = Mock()
                        mock_state.next = None  # Workflow completed
                        mock_get_state.return_value = mock_state

                        await executor.execute(mock_context, mock_event_queue)

            mock_new_task.assert_called_once_with(mock_context.message)
            mock_event_queue.enqueue_event.assert_called_once_with(mock_task)

    @pytest.mark.asyncio
    async def test_uses_existing_task(self, executor, mock_context, mock_event_queue):
        """Should use existing task if present."""
        existing_task = Mock()
        existing_task.id = "existing-task-id"
        existing_task.context_id = "existing-context-id"
        mock_context.current_task = existing_task

        with patch('agent1_classifier.agent_executor.new_task') as mock_new_task:
            with patch('agent1_classifier.agent_executor.TaskUpdater'):
                with patch.object(executor.graph, 'invoke') as mock_invoke:
                    mock_invoke.return_value = {
                        "sender": "test@example.com",
                        "classification": {"category": "inquiry", "priority": "low", "confidence": 0.9}
                    }
                    with patch.object(executor.graph, 'get_state') as mock_get_state:
                        mock_state = Mock()
                        mock_state.next = None
                        mock_get_state.return_value = mock_state

                        await executor.execute(mock_context, mock_event_queue)

            mock_new_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_updates_status_to_working(self, executor, mock_context, mock_event_queue):
        """Should update task status to working."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.return_value = {"classification": {"category": "other", "priority": "low", "confidence": 0.8}}
                with patch.object(executor.graph, 'get_state') as mock_get_state:
                    mock_state = Mock()
                    mock_state.next = None
                    mock_get_state.return_value = mock_state

                    await executor.execute(mock_context, mock_event_queue)

            # First call should be working
            from a2a.types import TaskState
            mock_updater.update_status.assert_any_call(TaskState.working)

    @pytest.mark.asyncio
    async def test_invokes_graph_with_raw_email(self, executor, mock_context, mock_event_queue):
        """Should invoke the graph with the raw email."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "ctx-123"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater'):
            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.return_value = {"classification": {"category": "spam", "priority": "low", "confidence": 0.99}}
                with patch.object(executor.graph, 'get_state') as mock_get_state:
                    mock_state = Mock()
                    mock_state.next = None
                    mock_get_state.return_value = mock_state

                    await executor.execute(mock_context, mock_event_queue)

            mock_invoke.assert_called_once()
            call_args = mock_invoke.call_args
            assert call_args[0][0]["raw_email"] == mock_context.get_user_input()

    @pytest.mark.asyncio
    async def test_uses_context_id_as_thread_id(self, executor, mock_context, mock_event_queue):
        """Should use context_id as thread_id for LangGraph."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "my-context-123"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater'):
            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.return_value = {"classification": {"category": "inquiry", "priority": "medium", "confidence": 0.85}}
                with patch.object(executor.graph, 'get_state') as mock_get_state:
                    mock_state = Mock()
                    mock_state.next = None
                    mock_get_state.return_value = mock_state

                    await executor.execute(mock_context, mock_event_queue)

            call_args = mock_invoke.call_args
            config = call_args[0][1]
            assert config["configurable"]["thread_id"] == "my-context-123"

    @pytest.mark.asyncio
    async def test_completed_workflow_updates_status(self, executor, mock_context, mock_event_queue):
        """Should update status to completed when workflow finishes."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.return_value = {
                    "sender": "test@example.com",
                    "subject": "Test",
                    "body": "Test body",
                    "classification": {"category": "feedback", "priority": "low", "confidence": 0.9}
                }
                with patch.object(executor.graph, 'get_state') as mock_get_state:
                    mock_state = Mock()
                    mock_state.next = None  # No next step = completed
                    mock_get_state.return_value = mock_state

                    await executor.execute(mock_context, mock_event_queue)

            from a2a.types import TaskState
            mock_updater.update_status.assert_called_with(TaskState.completed)

    @pytest.mark.asyncio
    async def test_paused_workflow_updates_status_to_input_required(self, executor, mock_context, mock_event_queue):
        """Should update status to input_required when workflow pauses."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.return_value = {
                    "classification": {"category": "other", "priority": "medium", "confidence": 0.6}
                }
                with patch.object(executor.graph, 'get_state') as mock_get_state:
                    mock_state = Mock()
                    mock_state.next = ["human_review"]  # Has next step = paused
                    mock_get_state.return_value = mock_state

                    await executor.execute(mock_context, mock_event_queue)

            from a2a.types import TaskState
            mock_updater.update_status.assert_called_with(TaskState.input_required)

    @pytest.mark.asyncio
    async def test_adds_artifact_with_result(self, executor, mock_context, mock_event_queue):
        """Should add artifact with classification result."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            with patch('agent1_classifier.agent_executor.new_agent_text_message') as mock_msg:
                mock_msg.return_value = "artifact-message"

                with patch.object(executor.graph, 'invoke') as mock_invoke:
                    mock_invoke.return_value = {
                        "sender": "test@example.com",
                        "subject": "Test Subject",
                        "body": "Test body content",
                        "classification": {"category": "complaint", "priority": "high", "confidence": 0.92}
                    }
                    with patch.object(executor.graph, 'get_state') as mock_get_state:
                        mock_state = Mock()
                        mock_state.next = None
                        mock_get_state.return_value = mock_state

                        await executor.execute(mock_context, mock_event_queue)

                mock_updater.add_artifact.assert_called_once()

    @pytest.mark.asyncio
    async def test_handles_error_gracefully(self, executor, mock_context, mock_event_queue):
        """Should handle errors and update status to failed."""
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            with patch.object(executor.graph, 'invoke') as mock_invoke:
                mock_invoke.side_effect = Exception("LLM API error")

                await executor.execute(mock_context, mock_event_queue)

            from a2a.types import TaskState
            mock_updater.update_status.assert_called_with(TaskState.failed)


class TestEmailClassifierExecutorCancel:
    """Tests for the cancel method."""

    @pytest.fixture
    def executor(self):
        """Create an executor instance."""
        return EmailClassifierExecutor()

    @pytest.mark.asyncio
    async def test_cancel_updates_status_to_canceled(self, executor):
        """Should update status to canceled."""
        mock_context = Mock()
        mock_task = Mock()
        mock_task.id = "task-id"
        mock_task.context_id = "context-id"
        mock_context.current_task = mock_task

        mock_event_queue = Mock()

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            mock_updater = Mock()
            MockUpdater.return_value = mock_updater

            await executor.cancel(mock_context, mock_event_queue)

            from a2a.types import TaskState
            mock_updater.update_status.assert_called_once_with(TaskState.canceled)

    @pytest.mark.asyncio
    async def test_cancel_does_nothing_without_task(self, executor):
        """Should do nothing if no current task."""
        mock_context = Mock()
        mock_context.current_task = None

        mock_event_queue = Mock()

        with patch('agent1_classifier.agent_executor.TaskUpdater') as MockUpdater:
            await executor.cancel(mock_context, mock_event_queue)
            MockUpdater.assert_not_called()
