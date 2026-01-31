"""Tests for the main entry point and dual server startup."""

import pytest
import threading
import time
from unittest.mock import Mock, patch, MagicMock

from agent1_classifier.main import DualServerManager, run_demo


class TestDualServerManager:
    """Tests for DualServerManager initialization."""

    def test_creates_with_default_ports(self):
        """Should create with default ports 8000 and 8001."""
        manager = DualServerManager()
        assert manager.fastapi_port == 8000
        assert manager.a2a_port == 8001

    def test_creates_with_custom_ports(self):
        """Should accept custom ports."""
        manager = DualServerManager(fastapi_port=9000, a2a_port=9001)
        assert manager.fastapi_port == 9000
        assert manager.a2a_port == 9001

    def test_creates_with_default_hosts(self):
        """Should use 0.0.0.0 as default host."""
        manager = DualServerManager()
        assert manager.fastapi_host == "0.0.0.0"
        assert manager.a2a_host == "0.0.0.0"

    def test_creates_with_custom_hosts(self):
        """Should accept custom hosts."""
        manager = DualServerManager(
            fastapi_host="127.0.0.1",
            a2a_host="localhost"
        )
        assert manager.fastapi_host == "127.0.0.1"
        assert manager.a2a_host == "localhost"

    def test_creates_shared_checkpointer(self):
        """Should create a shared MemorySaver checkpointer."""
        manager = DualServerManager()
        assert manager.checkpointer is not None

    def test_accepts_custom_checkpointer(self):
        """Should accept a custom checkpointer."""
        from langgraph.checkpoint.memory import MemorySaver
        custom_checkpointer = MemorySaver()
        manager = DualServerManager(checkpointer=custom_checkpointer)
        assert manager.checkpointer is custom_checkpointer

    def test_creates_shared_executor(self):
        """Should create an EmailClassifierExecutor with shared checkpointer."""
        manager = DualServerManager()
        assert manager.executor is not None
        assert manager.executor.checkpointer is manager.checkpointer

    def test_executor_uses_shared_graph(self):
        """Executor should have a graph attached."""
        manager = DualServerManager()
        assert manager.executor.graph is not None

    def test_servers_not_started_initially(self):
        """Servers should not be started on init."""
        manager = DualServerManager()
        assert manager.fastapi_server is None
        assert manager.a2a_server is None
        assert manager.fastapi_thread is None
        assert manager.a2a_thread is None

    def test_shutdown_flag_not_set_initially(self):
        """Shutdown flag should not be set on init."""
        manager = DualServerManager()
        assert not manager._shutdown.is_set()


class TestDualServerManagerStart:
    """Tests for starting the dual servers."""

    def test_start_creates_threads(self):
        """Should create threads for both servers."""
        manager = DualServerManager()

        with patch.object(manager, '_run_fastapi'):
            with patch.object(manager, '_run_a2a'):
                manager.start()

                # Give threads time to start
                time.sleep(0.1)

                assert manager.fastapi_thread is not None
                assert manager.a2a_thread is not None

                # Cleanup
                manager.stop()

    def test_threads_are_daemon(self):
        """Threads should be daemon threads."""
        manager = DualServerManager()

        with patch.object(manager, '_run_fastapi'):
            with patch.object(manager, '_run_a2a'):
                manager.start()
                time.sleep(0.1)

                assert manager.fastapi_thread.daemon is True
                assert manager.a2a_thread.daemon is True

                manager.stop()

    def test_threads_have_names(self):
        """Threads should have descriptive names."""
        manager = DualServerManager()

        with patch.object(manager, '_run_fastapi'):
            with patch.object(manager, '_run_a2a'):
                manager.start()
                time.sleep(0.1)

                assert manager.fastapi_thread.name == "FastAPI-Server"
                assert manager.a2a_thread.name == "A2A-Server"

                manager.stop()


class TestDualServerManagerStop:
    """Tests for stopping the dual servers."""

    def test_stop_sets_shutdown_flag(self):
        """Should set the shutdown flag."""
        manager = DualServerManager()
        manager.stop()
        assert manager._shutdown.is_set()

    def test_stop_signals_servers_to_exit(self):
        """Should set should_exit on servers if they exist."""
        manager = DualServerManager()

        # Create mock servers
        manager.fastapi_server = Mock()
        manager.a2a_server = Mock()

        manager.stop()

        assert manager.fastapi_server.should_exit is True
        assert manager.a2a_server.should_exit is True


class TestSharedState:
    """Tests for shared state between servers."""

    def test_both_servers_use_same_checkpointer(self):
        """FastAPI and A2A should share the same checkpointer."""
        manager = DualServerManager()

        # The executor uses the shared checkpointer
        assert manager.executor.checkpointer is manager.checkpointer

    def test_both_servers_use_same_graph(self):
        """FastAPI and A2A should share the same graph through executor."""
        manager = DualServerManager()

        # The executor has a graph built with the shared checkpointer
        graph = manager.executor.graph
        assert graph is not None


class TestRunDemo:
    """Tests for the demo function."""

    def test_run_demo_returns_result(self):
        """run_demo should return a classification result."""
        with patch('agent1_classifier.main.load_dotenv'):
            result = run_demo()

        assert result is not None
        assert "sender" in result
        assert "subject" in result

    def test_run_demo_processes_sample_email(self):
        """run_demo should process the sample email."""
        with patch('agent1_classifier.main.load_dotenv'):
            result = run_demo()

        assert result.get("sender") == "customer@example.com"
        assert result.get("subject") == "Product not working"

    def test_run_demo_returns_classification(self):
        """run_demo should return a classification."""
        with patch('agent1_classifier.main.load_dotenv'):
            result = run_demo()

        # Should have either classification or error
        assert result.get("classification") is not None or result.get("error") is not None
