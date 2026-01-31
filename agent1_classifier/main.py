"""Entry point for the Email Classifier agent.

Starts both FastAPI (port 8000) and A2A (port 8001) servers,
sharing the same LangGraph workflow and checkpointer for state persistence.
"""

import signal
import sys
import threading
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from .api_server import create_app as create_fastapi_app
from .a2a_server import create_a2a_app_with_shared_state
from .agent_executor import EmailClassifierExecutor


class DualServerManager:
    """Manages both FastAPI and A2A servers with shared state."""

    def __init__(
        self,
        fastapi_host: str = "0.0.0.0",
        fastapi_port: int = 8000,
        a2a_host: str = "0.0.0.0",
        a2a_port: int = 8001,
        checkpointer: Optional[MemorySaver] = None
    ):
        """Initialize the dual server manager.

        Args:
            fastapi_host: Host for FastAPI server
            fastapi_port: Port for FastAPI server
            a2a_host: Host for A2A server
            a2a_port: Port for A2A server
            checkpointer: Shared checkpointer for state persistence
        """
        self.fastapi_host = fastapi_host
        self.fastapi_port = fastapi_port
        self.a2a_host = a2a_host
        self.a2a_port = a2a_port

        # Create shared checkpointer
        self.checkpointer = checkpointer or MemorySaver()

        # Create shared executor (uses the same graph/checkpointer)
        self.executor = EmailClassifierExecutor(checkpointer=self.checkpointer)

        # Server instances
        self.fastapi_server: Optional[uvicorn.Server] = None
        self.a2a_server: Optional[uvicorn.Server] = None

        # Threads
        self.fastapi_thread: Optional[threading.Thread] = None
        self.a2a_thread: Optional[threading.Thread] = None

        # Shutdown flag
        self._shutdown = threading.Event()

    def _run_fastapi(self):
        """Run the FastAPI server in a thread."""
        # Create FastAPI app
        # Note: We need to inject the shared checkpointer into the app
        app = create_fastapi_app()

        # Override the app_state with our shared checkpointer
        from .api_server import AppState
        app_state = AppState()
        app_state.checkpointer = self.checkpointer
        app_state.graph = self.executor.graph

        # Store in app state
        import agent1_classifier.api_server as api_module
        api_module.app_state = app_state

        config = uvicorn.Config(
            app,
            host=self.fastapi_host,
            port=self.fastapi_port,
            log_level="info"
        )
        self.fastapi_server = uvicorn.Server(config)

        try:
            self.fastapi_server.run()
        except Exception as e:
            if not self._shutdown.is_set():
                print(f"FastAPI server error: {e}")

    def _run_a2a(self):
        """Run the A2A server in a thread."""
        # Create A2A app with shared executor
        app = create_a2a_app_with_shared_state(
            executor=self.executor,
            host="localhost",
            port=self.a2a_port
        )

        config = uvicorn.Config(
            app,
            host=self.a2a_host,
            port=self.a2a_port,
            log_level="info"
        )
        self.a2a_server = uvicorn.Server(config)

        try:
            self.a2a_server.run()
        except Exception as e:
            if not self._shutdown.is_set():
                print(f"A2A server error: {e}")

    def start(self):
        """Start both servers in background threads."""
        print("=" * 60)
        print("EMAIL CLASSIFIER AGENT - DUAL SERVER MODE")
        print("=" * 60)
        print(f"FastAPI Server: http://{self.fastapi_host}:{self.fastapi_port}")
        print(f"  - POST /process     - Process email")
        print(f"  - GET  /status/{{id}} - Check status")
        print(f"  - POST /resume/{{id}} - Resume paused workflow")
        print(f"  - GET  /health      - Health check")
        print("-" * 60)
        print(f"A2A Server:     http://{self.a2a_host}:{self.a2a_port}")
        print(f"  - GET  /.well-known/agent.json - Agent card")
        print(f"  - POST /                       - JSON-RPC endpoint")
        print("=" * 60)
        print("Press Ctrl+C to stop both servers")
        print()

        # Start servers in threads
        self.fastapi_thread = threading.Thread(
            target=self._run_fastapi,
            name="FastAPI-Server",
            daemon=True
        )
        self.a2a_thread = threading.Thread(
            target=self._run_a2a,
            name="A2A-Server",
            daemon=True
        )

        self.fastapi_thread.start()
        self.a2a_thread.start()

    def wait(self):
        """Wait for both servers to stop."""
        try:
            # Keep main thread alive
            while not self._shutdown.is_set():
                self._shutdown.wait(timeout=1.0)
        except KeyboardInterrupt:
            print("\nShutdown requested...")
            self.stop()

    def stop(self):
        """Stop both servers gracefully."""
        self._shutdown.set()

        if self.fastapi_server:
            self.fastapi_server.should_exit = True

        if self.a2a_server:
            self.a2a_server.should_exit = True

        # Wait for threads to finish
        if self.fastapi_thread and self.fastapi_thread.is_alive():
            self.fastapi_thread.join(timeout=5.0)

        if self.a2a_thread and self.a2a_thread.is_alive():
            self.a2a_thread.join(timeout=5.0)

        print("Servers stopped.")


def main():
    """Run the Email Classifier with both FastAPI and A2A servers."""
    # Load environment variables
    load_dotenv()

    # Create and start the dual server manager
    manager = DualServerManager(
        fastapi_port=8000,
        a2a_port=8001
    )

    # Handle signals for graceful shutdown
    def signal_handler(signum, frame):
        print("\nSignal received, shutting down...")
        manager.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start servers
    manager.start()

    # Wait for shutdown
    manager.wait()


def run_demo():
    """Run a quick demo of the classifier (original main function)."""
    from .graph import build_graph

    load_dotenv()
    graph = build_graph()

    result = graph.invoke({
        "raw_email": """
From: customer@example.com
Subject: Product not working

Hi,

I received my order yesterday but the product is defective.
Please help me get a replacement.

Thanks,
John
"""
    })

    print("=" * 50)
    print("EMAIL CLASSIFIER DEMO")
    print("=" * 50)
    print(f"Sender:  {result['sender']}")
    print(f"Subject: {result['subject']}")
    print("-" * 50)

    if result.get("error"):
        print(f"Error: {result['error']}")
    elif result.get("classification"):
        print("CLASSIFICATION:")
        print(f"  Category:   {result['classification']['category']}")
        print(f"  Priority:   {result['classification']['priority']}")
        print(f"  Confidence: {result['classification']['confidence']:.2f}")
    print("=" * 50)

    return result


if __name__ == "__main__":
    # Check for demo mode
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo()
    else:
        main()
