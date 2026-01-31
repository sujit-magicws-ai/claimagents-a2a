"""FastAPI server for the Email Classifier agent."""

import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langgraph.checkpoint.memory import MemorySaver

from .graph import build_graph


# Request/Response Models
class ProcessRequest(BaseModel):
    """Request body for /process endpoint."""
    raw_email: str


class ProcessResponse(BaseModel):
    """Response body for /process endpoint."""
    thread_id: str
    status: str
    result: Optional[dict] = None
    error: Optional[str] = None


class StatusResponse(BaseModel):
    """Response body for /status endpoint."""
    thread_id: str
    status: str  # "completed", "paused", "not_found"
    result: Optional[dict] = None
    interrupt_data: Optional[dict] = None
    error: Optional[str] = None


class ResumeRequest(BaseModel):
    """Request body for /resume endpoint."""
    decision: dict  # Human's decision (e.g., corrected classification)


class ResumeResponse(BaseModel):
    """Response body for /resume endpoint."""
    thread_id: str
    status: str
    result: Optional[dict] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response body for /health endpoint."""
    status: str
    service: str


# Global state for the app
class AppState:
    """Holds application state including graph and checkpointer."""
    def __init__(self):
        self.checkpointer = MemorySaver()
        self.graph = build_graph(checkpointer=self.checkpointer)


app_state: Optional[AppState] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize app state on startup.

    If app_state is already set (e.g., by DualServerManager for shared state),
    it will be preserved. Otherwise, creates a new AppState.
    """
    global app_state
    # Only create new app_state if not already set (allows external injection)
    if app_state is None:
        app_state = AppState()
        created_new = True
    else:
        created_new = False
    yield
    # Only cleanup if we created the state
    if created_new:
        app_state = None


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Email Classifier API",
        description="REST API for email classification with human-in-the-loop support",
        version="1.0.0",
        lifespan=lifespan
    )

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            service="email-classifier"
        )

    @app.post("/process", response_model=ProcessResponse)
    async def process_email(request: ProcessRequest):
        """Start processing an email.

        Returns a thread_id that can be used to check status or resume.
        """
        if not app_state:
            raise HTTPException(status_code=503, detail="Service not initialized")

        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        try:
            result = app_state.graph.invoke(
                {"raw_email": request.raw_email},
                config
            )

            # Check if workflow completed or is paused
            state = app_state.graph.get_state(config)

            if state.next:
                # Workflow is paused (waiting for human input)
                return ProcessResponse(
                    thread_id=thread_id,
                    status="paused",
                    result=dict(result) if result else None
                )
            else:
                # Workflow completed
                return ProcessResponse(
                    thread_id=thread_id,
                    status="completed",
                    result=dict(result) if result else None
                )

        except Exception as e:
            return ProcessResponse(
                thread_id=thread_id,
                status="failed",
                error=str(e)
            )

    @app.get("/status/{thread_id}", response_model=StatusResponse)
    async def get_status(thread_id: str):
        """Get the status of a processing job."""
        if not app_state:
            raise HTTPException(status_code=503, detail="Service not initialized")

        config = {"configurable": {"thread_id": thread_id}}

        try:
            state = app_state.graph.get_state(config)

            if not state.values:
                return StatusResponse(
                    thread_id=thread_id,
                    status="not_found"
                )

            if state.next:
                # Workflow is paused
                interrupt_data = None
                if state.tasks and hasattr(state.tasks[0], 'interrupts') and state.tasks[0].interrupts:
                    interrupt_data = state.tasks[0].interrupts[0].value

                return StatusResponse(
                    thread_id=thread_id,
                    status="paused",
                    result=dict(state.values),
                    interrupt_data=interrupt_data
                )
            else:
                # Workflow completed
                return StatusResponse(
                    thread_id=thread_id,
                    status="completed",
                    result=dict(state.values)
                )

        except Exception as e:
            return StatusResponse(
                thread_id=thread_id,
                status="error",
                error=str(e)
            )

    @app.post("/resume/{thread_id}", response_model=ResumeResponse)
    async def resume_workflow(thread_id: str, request: ResumeRequest):
        """Resume a paused workflow with human decision."""
        if not app_state:
            raise HTTPException(status_code=503, detail="Service not initialized")

        config = {"configurable": {"thread_id": thread_id}}

        try:
            # Check if workflow exists and is paused
            state = app_state.graph.get_state(config)

            if not state.values:
                raise HTTPException(status_code=404, detail="Thread not found")

            if not state.next:
                raise HTTPException(status_code=400, detail="Workflow is not paused")

            # Resume with human decision
            from langgraph.types import Command

            result = app_state.graph.invoke(
                Command(resume=request.decision),
                config
            )

            # Check final state
            final_state = app_state.graph.get_state(config)

            if final_state.next:
                return ResumeResponse(
                    thread_id=thread_id,
                    status="paused",
                    result=dict(result) if result else None
                )
            else:
                return ResumeResponse(
                    thread_id=thread_id,
                    status="completed",
                    result=dict(result) if result else None
                )

        except HTTPException:
            raise
        except Exception as e:
            return ResumeResponse(
                thread_id=thread_id,
                status="failed",
                error=str(e)
            )

    return app


# For running directly with uvicorn
app = create_app()
