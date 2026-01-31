# Email Processing Agents Project

## Project Overview
Building a multi-agent email processing system using LangGraph for orchestration, Azure OpenAI for LLM capabilities, and A2A protocol for agent-to-agent communication. Each agent is independently developed, deployed, and scaled on Azure AKS.

## Tech Stack
- Python 3.11+
- LangGraph 1.0+ (agent orchestration)
- Azure OpenAI (LLM)
- A2A Protocol + SDK (agent-to-agent communication)
- FastAPI + Uvicorn (HTTP server)
- Pydantic (validation)
- Docker (containerization)
- Kubernetes/AKS (orchestration & scaling)

---

## Documentation References

### LangGraph (Primary Framework)
- **Official Docs**: https://docs.langchain.com/oss/python/langgraph/overview
- **Quickstart**: https://docs.langchain.com/oss/python/langgraph/quickstart
- **Install**: https://docs.langchain.com/oss/python/langgraph/install
- **Workflows + Agents**: https://docs.langchain.com/oss/python/langgraph/workflows-agents
- **GitHub**: https://github.com/langchain-ai/langgraph

### Key LangGraph Concepts
- **Thinking in LangGraph**: https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph
- **Persistence**: https://docs.langchain.com/oss/python/langgraph/persistence
- **Durable Execution**: https://docs.langchain.com/oss/python/langgraph/durable-execution
- **Streaming**: https://docs.langchain.com/oss/python/langgraph/streaming
- **Interrupts (Human-in-the-Loop)**: https://docs.langchain.com/oss/python/langgraph/interrupts
- **Memory**: https://docs.langchain.com/oss/python/langgraph/add-memory
- **Subgraphs**: https://docs.langchain.com/oss/python/langgraph/use-subgraphs
- **Application Structure**: https://docs.langchain.com/oss/python/langgraph/application-structure
- **Testing**: https://docs.langchain.com/oss/python/langgraph/test

### Azure OpenAI (via Azure AI Foundry)
- **Official Docs**: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/
- **What's New**: https://learn.microsoft.com/en-us/azure/ai-services/openai/whats-new
- **Quickstart**: https://learn.microsoft.com/en-us/azure/ai-services/openai/quickstart
- **API Version Lifecycle**: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle
- **Python Samples**: https://learn.microsoft.com/en-us/samples/azure/azure-sdk-for-python/openai-samples/
- **Chat Completions**: https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/chatgpt

### Agent Communication Protocols
- **A2A Protocol Docs**: https://a2aprotocol.ai/
- **A2A Python SDK**: https://github.com/google/A2A
- **A2A + LangGraph Tutorial**: https://a2aprotocol.ai/blog/a2a-langraph-tutorial-20250513
- **A2A SDK Samples**: https://github.com/a2aproject/a2a-samples
- **MCP Protocol (Anthropic)**: https://modelcontextprotocol.io/

---

## Project Structure

```
/email-agents-project
│
├── CLAUDE.md                        # This file - shared project context
├── README.md
├── docker-compose.yaml              # Local multi-agent development
│
├── shared/                          # Shared utilities
│   ├── __init__.py
│   ├── state.py                     # Common state definitions
│   ├── llm_client.py                # Azure OpenAI client wrapper
│   └── constants.py                 # Shared constants
│
├── agent1_classifier/               # AGENT 1 - Email Classifier
│   ├── CLAUDE.md                    # Agent-specific context
│   ├── README.md
│   ├── main.py                      # Entry point (runs A2A server)
│   ├── graph.py                     # LangGraph definition
│   ├── state.py                     # Agent state definition
│   ├── a2a_server.py                # A2A server wrapper
│   ├── a2a_client.py                # A2A client (calls Agent 2)
│   ├── agent_card.py                # Agent capabilities definition
│   ├── agent_executor.py            # Bridges A2A ↔ LangGraph
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── read_email.py
│   │   ├── classify_email.py
│   │   └── handoff_to_responder.py  # A2A call to Agent 2
│   ├── requirements.txt
│   ├── Dockerfile
│   └── tests/
│       ├── __init__.py
│       ├── test_nodes.py
│       └── test_graph.py
│
├── agent2_responder/                # AGENT 2 - Email Responder
│   ├── CLAUDE.md                    # Agent-specific context
│   ├── README.md
│   ├── main.py                      # Entry point (runs A2A server)
│   ├── graph.py                     # LangGraph definition
│   ├── state.py
│   ├── a2a_server.py                # A2A server wrapper
│   ├── agent_card.py                # Agent capabilities definition
│   ├── agent_executor.py            # Bridges A2A ↔ LangGraph
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── generate_response.py
│   │   └── format_email.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── tests/
│       ├── __init__.py
│       ├── test_nodes.py
│       └── test_graph.py
│
└── k8s/                             # Kubernetes deployments
    ├── namespace.yaml
    ├── agent1-deployment.yaml
    ├── agent1-service.yaml
    ├── agent2-deployment.yaml
    ├── agent2-service.yaml
    └── configmap.yaml               # Shared configuration
```

---

## Agent Definitions

### Agent 1: Email Classifier (`agent1_classifier/`)
- **Purpose**: Parse email body, extract fields, classify by category/priority
- **Nodes**: `read_email` → `classify_email` → `handoff_to_responder`
- **Input**: Raw email string
- **Output**: `{sender, subject, body, classification: {category, priority, confidence}, generated_response}`
- **A2A Role**: Client (calls Agent 2)
- **Scales**: Based on incoming email volume

### Agent 2: Email Responder (`agent2_responder/`)
- **Purpose**: Generate appropriate email response based on classification
- **Nodes**: `generate_response` → `format_email`
- **Input**: Classification from Agent 1 (via A2A)
- **Output**: Formatted email response ready to send
- **A2A Role**: Server (receives calls from Agent 1)
- **Scales**: Based on response generation load

---

## Agent-to-Agent Communication (A2A)

Using **Google's A2A Python SDK** to wrap LangGraph agents for inter-agent communication on Azure AKS.

### Architecture
```
┌─────────────────────────────────────────────────────────────────┐
│                         AZURE AKS                               │
│                                                                 │
│  ┌──────────────────────┐  A2A Protocol  ┌──────────────────────┐
│  │  Agent 1 (Classifier)│◄──────────────►│  Agent 2 (Responder) │
│  │                      │  HTTP/JSON-RPC │                      │
│  │  ┌────────────────┐  │                │  ┌────────────────┐  │
│  │  │ LangGraph      │  │                │  │ LangGraph      │  │
│  │  │ (graph.py)     │  │                │  │ (graph.py)     │  │
│  │  └────────────────┘  │                │  └────────────────┘  │
│  │  ┌────────────────┐  │                │  ┌────────────────┐  │
│  │  │ A2A Executor   │  │                │  │ A2A Executor   │  │
│  │  │ (bridges A2A↔LG)│  │                │  │ (bridges A2A↔LG)│  │
│  │  └────────────────┘  │                │  └────────────────┘  │
│  │  ┌────────────────┐  │                │  ┌────────────────┐  │
│  │  │ FastAPI Server │  │                │  │ FastAPI Server │  │
│  │  │ :8000/a2a/     │  │                │  │ :8000/a2a/     │  │
│  │  └────────────────┘  │                │  └────────────────┘  │
│  └──────────────────────┘                └──────────────────────┘
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Key A2A Components
- **Agent Card**: JSON at `/.well-known/agent.json` describing capabilities, skills, endpoint URL
- **Agent Executor**: Bridges A2A protocol with LangGraph graph invocation
- **Task Lifecycle**: `submitted` → `working` → `completed` / `failed`
- **Context Tracking**: `contextId` (thread) and `taskId` (request) for conversation continuity

### A2A Flow
```
1. Email arrives at Agent 1
2. Agent 1 classifies email (LangGraph)
3. Agent 1 calls Agent 2 via A2A:
   - POST http://agent2:8000/a2a/
   - Body: {"method": "message/send", "params": {...}}
4. Agent 2 receives A2A request
5. Agent 2 generates response (LangGraph)
6. Agent 2 returns A2A response
7. Agent 1 receives response, returns to caller
```

---

## Code Conventions

### State Management
```python
# Always use TypedDict for LangGraph state
from typing import TypedDict, Literal, Optional

class ClassifierState(TypedDict):
    raw_email: str
    sender: Optional[str]
    subject: Optional[str]
    body: Optional[str]
    classification: Optional[dict]  # {category, priority, confidence}
    generated_response: Optional[str]  # From Agent 2 via A2A
    error: Optional[str]
```

### Node Functions
```python
# Nodes are pure functions: State in → dict out
# Place each node in its own file under nodes/

def read_email(state: ClassifierState) -> dict:
    """Parse raw email into components."""
    raw = state["raw_email"]
    # ... parsing logic ...
    return {
        "sender": sender,
        "subject": subject,
        "body": body
    }
```

### Graph Construction
```python
# graph.py - LangGraph definition
from langgraph.graph import StateGraph, END
from .state import ClassifierState
from .nodes.read_email import read_email
from .nodes.classify_email import classify_email

def build_graph():
    workflow = StateGraph(ClassifierState)
    
    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_email", classify_email)
    
    workflow.set_entry_point("read_email")
    workflow.add_edge("read_email", "classify_email")
    workflow.add_edge("classify_email", END)
    
    return workflow.compile()
```

### Azure OpenAI Usage
```python
# shared/llm_client.py or within each agent
# NEW v1 API (August 2025+) - uses standard OpenAI client
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    base_url=f"{os.getenv('AZURE_OPENAI_ENDPOINT')}openai/v1/"
)

def get_completion(prompt: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),  # e.g., "gpt-4o"
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ALTERNATIVE: Legacy API (if v1 not available in your region)
# from openai import AzureOpenAI
# client = AzureOpenAI(
#     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#     api_version="2024-10-21",
#     azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
# )
```

---

## A2A Implementation

### Agent Card Definition
```python
# agent_card.py - Describes agent capabilities
from a2a.types import AgentCard, AgentSkill

AGENT_CARD = AgentCard(
    name="EmailClassifier",
    description="Classifies emails by category and priority",
    version="1.0.0",
    skills=[
        AgentSkill(
            name="classify_email",
            description="Parse and classify incoming emails by category and priority"
        )
    ],
    url="http://agent1-classifier:8000/a2a"
)
```

### Agent Executor (Bridges A2A ↔ LangGraph)
```python
# agent_executor.py - Bridges A2A protocol with LangGraph
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState
from a2a.utils import new_agent_text_message, new_task
import json

from .graph import build_graph

class LangGraphAgentExecutor(AgentExecutor):
    """Bridges A2A protocol with LangGraph agent."""
    
    def __init__(self):
        self.graph = build_graph()
    
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        query = context.get_user_input()
        task = context.current_task
        
        if not task:
            task = new_task(context.message)
            event_queue.enqueue_event(task)
        
        updater = TaskUpdater(event_queue, task.id, task.contextId)
        updater.update_status(TaskState.WORKING)
        
        try:
            # Invoke LangGraph agent
            result = self.graph.invoke({
                "raw_email": query
            })
            
            # Update task with result
            updater.update_status(TaskState.COMPLETED)
            updater.add_artifact(
                new_agent_text_message(json.dumps(result["classification"]))
            )
        except Exception as e:
            updater.update_status(TaskState.FAILED)
            updater.set_error(str(e))
```

### A2A Server (Entry Point)
```python
# main.py - Runs the A2A server
from a2a.server import A2AServer
from .agent_card import AGENT_CARD
from .agent_executor import LangGraphAgentExecutor

def main():
    server = A2AServer(
        agent_card=AGENT_CARD,
        agent_executor=LangGraphAgentExecutor()
    )
    server.run(host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
```

### A2A Client (Calling Another Agent)
```python
# a2a_client.py - How Agent 1 calls Agent 2
import httpx
from a2a.client import A2AClient
from a2a.types import MessageSendParams, Message, TextPart

async def call_responder_agent(classification_result: dict) -> str:
    """Agent 1 calls Agent 2 via A2A protocol."""
    
    # Discover Agent 2's capabilities (optional - can cache)
    async with httpx.AsyncClient() as http_client:
        card_response = await http_client.get(
            "http://agent2-responder:8000/.well-known/agent.json"
        )
        agent_card = card_response.json()
    
    # Create A2A client for Agent 2
    client = A2AClient(
        base_url="http://agent2-responder:8000",
        agent_card=agent_card
    )
    
    # Send classification to Agent 2
    message = Message(
        role="user",
        parts=[
            TextPart(text=f"Generate response for: {classification_result}")
        ]
    )
    
    # Invoke Agent 2
    response = await client.send_message(
        MessageSendParams(message=message)
    )
    
    # Extract result from task artifacts
    if response.result and response.result.artifacts:
        return response.result.artifacts[0].parts[0].text
    
    return "No response generated"
```

### Handoff Node (Agent 1 → Agent 2)
```python
# nodes/handoff_to_responder.py
import asyncio
from ..a2a_client import call_responder_agent
from ..state import ClassifierState

def handoff_to_responder(state: ClassifierState) -> dict:
    """Node that hands off to Agent 2 via A2A."""
    classification = state["classification"]
    
    # Run async A2A call in sync context
    response = asyncio.run(call_responder_agent(classification))
    
    return {"generated_response": response}
```

---

## Dependencies

```
# requirements.txt (per agent)
langgraph>=1.0.0
openai>=1.0.0
pydantic>=2.0.0
python-dotenv>=1.0.0
a2a-sdk                    # Google's A2A Python SDK
fastapi>=0.100.0           # HTTP server for A2A endpoints
uvicorn>=0.23.0            # ASGI server
httpx>=0.24.0              # Async HTTP client for A2A calls
pytest>=7.0.0
pytest-asyncio>=0.21.0     # For testing async A2A calls
```

---

## Environment Variables

```bash
# .env file
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o

# A2A Configuration
AGENT2_URL=http://agent2-responder:8000

# Infrastructure (optional)
REDIS_HOST=localhost
REDIS_PORT=6379
```

---

## Docker Configuration

### Dockerfile (per agent)
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "-m", "main"]
```

### docker-compose.yaml (local development)
```yaml
version: '3.8'

services:
  agent1-classifier:
    build: ./agent1_classifier
    ports:
      - "8001:8000"
    environment:
      - AZURE_OPENAI_API_KEY=${AZURE_OPENAI_API_KEY}
      - AZURE_OPENAI_ENDPOINT=${AZURE_OPENAI_ENDPOINT}
      - AZURE_OPENAI_DEPLOYMENT_NAME=${AZURE_OPENAI_DEPLOYMENT_NAME}
      - AGENT2_URL=http://agent2-responder:8000
    depends_on:
      - agent2-responder

  agent2-responder:
    build: ./agent2_responder
    ports:
      - "8002:8000"
    environment:
      - AZURE_OPENAI_API_KEY=${AZURE_OPENAI_API_KEY}
      - AZURE_OPENAI_ENDPOINT=${AZURE_OPENAI_ENDPOINT}
      - AZURE_OPENAI_DEPLOYMENT_NAME=${AZURE_OPENAI_DEPLOYMENT_NAME}
```

---

## Kubernetes Deployment

### Agent Deployment
```yaml
# k8s/agent1-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: agent1-classifier
spec:
  replicas: 3
  selector:
    matchLabels:
      app: agent1-classifier
  template:
    metadata:
      labels:
        app: agent1-classifier
    spec:
      containers:
      - name: agent1-classifier
        image: your-registry/agent1-classifier:latest
        ports:
        - containerPort: 8000
        env:
        - name: AZURE_OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: azure-openai-secret
              key: api-key
        - name: AZURE_OPENAI_ENDPOINT
          valueFrom:
            configMapKeyRef:
              name: agent-config
              key: azure-openai-endpoint
        - name: AGENT2_URL
          value: "http://agent2-responder:8000"
```

### Agent Service
```yaml
# k8s/agent1-service.yaml
apiVersion: v1
kind: Service
metadata:
  name: agent1-classifier
spec:
  selector:
    app: agent1-classifier
  ports:
  - port: 8000
    targetPort: 8000
```

---

## Testing

### Test Individual Nodes
```python
# tests/test_nodes.py
import pytest
from ..nodes.read_email import read_email

def test_read_email_parses_sender():
    state = {
        "raw_email": "From: test@example.com\nSubject: Hello\n\nBody here"
    }
    result = read_email(state)
    assert result["sender"] == "test@example.com"
```

### Test A2A Integration
```python
# tests/test_a2a.py
import pytest
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_agent_card_endpoint():
    async with AsyncClient(base_url="http://localhost:8000") as client:
        response = await client.get("/.well-known/agent.json")
        assert response.status_code == 200
        card = response.json()
        assert card["name"] == "EmailClassifier"
```

### Run Tests
```bash
# Unit tests
pytest tests/ -v

# Integration tests (requires running agents)
docker-compose up -d
pytest tests/test_a2a.py -v
```

---

## Development Workflow

### Local Development
```bash
# Start both agents
docker-compose up

# Test Agent 1 directly
curl -X POST http://localhost:8001/a2a/ \
  -H "Content-Type: application/json" \
  -d '{"method": "message/send", "params": {"message": {"role": "user", "parts": [{"text": "From: test@example.com\nSubject: Help\n\nNeed assistance"}]}}}'
```

### Working on a Single Agent
```bash
cd agent1_classifier
claude   # Claude Code reads agent-specific CLAUDE.md
```

---

## Commands for Claude Code

When working on this project:

1. **Check which directory you're in** - root vs agent subdirectory
2. **Always check LangGraph docs** before implementing new patterns
3. **Use TypedDict** for all state definitions
4. **One node per file** under `nodes/` directory
5. **Include tests** for each node and the full graph
6. **Each agent is independent** - own Dockerfile, requirements, tests
7. **A2A Server** in main.py for each agent
8. **A2A Client** only in agents that call other agents (Agent 1)

### Quick Commands
```bash
# Run locally with Docker
docker-compose up

# Run single agent for development
cd agent1_classifier
python -m main

# Run tests
pytest tests/ -v

# Build images
docker build -t agent1-classifier ./agent1_classifier
docker build -t agent2-responder ./agent2_responder

# Deploy to AKS
kubectl apply -f k8s/
```
