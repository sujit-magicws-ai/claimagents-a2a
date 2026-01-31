# Email Processing Agents Project

## Project Overview
Building a multi-agent email processing system using LangGraph for orchestration and Azure OpenAI for LLM capabilities. Each agent is independently developed and tested.

## Tech Stack
- Python 3.11+
- LangGraph 1.0+ (agent orchestration)
- Azure OpenAI (LLM)
- Pydantic (validation)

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

---

## Project Structure

```
/email-agents-project
│
├── CLAUDE.md                        # This file - shared project context
├── README.md
│
├── shared/                          # Shared utilities (optional)
│   ├── __init__.py
│   ├── state.py                     # Common state definitions
│   ├── llm_client.py                # Azure OpenAI client wrapper
│   └── constants.py                 # Shared constants
│
├── agent1_classifier/               # AGENT 1 - Email Classifier
│   ├── CLAUDE.md                    # Agent-specific context
│   ├── README.md
│   ├── main.py                      # Entry point (runs graph.invoke())
│   ├── graph.py                     # LangGraph definition
│   ├── state.py                     # Agent state definition
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── read_email.py
│   │   └── classify_email.py
│   ├── requirements.txt
│   └── tests/
│       ├── __init__.py
│       ├── test_nodes.py
│       └── test_graph.py
│
├── agent2_responder/                # AGENT 2 - Email Responder
│   ├── CLAUDE.md                    # Agent-specific context
│   ├── README.md
│   ├── main.py                      # Entry point (runs graph.invoke())
│   ├── graph.py                     # LangGraph definition
│   ├── state.py
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── generate_response.py
│   │   └── format_email.py
│   ├── requirements.txt
│   └── tests/
│       ├── __init__.py
│       ├── test_nodes.py
│       └── test_graph.py
│
└── tests/                           # Integration tests
    └── test_integration.py
```

---

## Agent Definitions

### Agent 1: Email Classifier (`agent1_classifier/`)
- **Purpose**: Parse email body, extract fields, classify by category/priority
- **Nodes**: `read_email` → `classify_email`
- **Input**: Raw email string
- **Output**: `{sender, subject, body, classification: {category, priority, confidence}}`

### Agent 2: Email Responder (`agent2_responder/`)
- **Purpose**: Generate contextual email response based on classification and original email
- **Nodes**: `generate_response` → `format_email`
- **Input**: Full context from Agent 1: `{sender, subject, body, classification}`
- **Output**: `{response_text, formatted_email, error}`
- **Config**: `max_body_length=1000` (truncates long emails to control token usage)
- **Response Tones**:
  - `complaint` → apologetic, solution-focused, references specific issue
  - `inquiry` → helpful, directly answers their question
  - `feedback` → thankful, acknowledges their specific points
  - `spam` → no response generated (skipped)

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

def classify_email(state: ClassifierState) -> dict:
    """Classify email using LLM."""
    # ... LLM call ...
    return {
        "classification": {
            "category": "complaint",
            "priority": "high",
            "confidence": 0.95
        }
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

### Entry Point
```python
# main.py - Simple entry point
from dotenv import load_dotenv
from .graph import build_graph

load_dotenv()

def main():
    graph = build_graph()
    
    # Test with sample input
    result = graph.invoke({
        "raw_email": """
        From: customer@example.com
        Subject: Product not working
        
        Hi, I received my order but the product is defective.
        Please help.
        """
    })
    
    print("Classification:", result["classification"])
    return result

if __name__ == "__main__":
    main()
```

### Azure OpenAI Usage
```python
# shared/llm_client.py or within each agent
# Azure OpenAI v1 API - uses standard OpenAI client
import os
from openai import OpenAI

# AZURE_OPENAI_ENDPOINT should include /openai/v1/ path
# Example: https://your-resource.openai.azure.com/openai/v1/
client = OpenAI(
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY")
)

def get_completion(prompt: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),  # e.g., "gpt-4o-mini"
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content
```

### Conditional Edges (Optional)
```python
# For more complex flows with branching logic
from langgraph.graph import StateGraph, END

def route_by_confidence(state: ClassifierState) -> str:
    """Route based on classification confidence."""
    confidence = state["classification"]["confidence"]
    if confidence >= 0.8:
        return "high_confidence"
    else:
        return "needs_review"

def build_graph():
    workflow = StateGraph(ClassifierState)
    
    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_email", classify_email)
    workflow.add_node("auto_process", auto_process)
    workflow.add_node("human_review", human_review)
    
    workflow.set_entry_point("read_email")
    workflow.add_edge("read_email", "classify_email")
    
    # Conditional routing after classification
    workflow.add_conditional_edges(
        "classify_email",
        route_by_confidence,
        {
            "high_confidence": "auto_process",
            "needs_review": "human_review"
        }
    )
    
    workflow.add_edge("auto_process", END)
    workflow.add_edge("human_review", END)
    
    return workflow.compile()
```

---

## Dependencies

```
# requirements.txt (per agent)
langgraph>=1.0.0
openai>=1.0.0
pydantic>=2.0.0
python-dotenv>=1.0.0
pytest>=7.0.0
```

---

## Environment Variables

```bash
# .env file
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/openai/v1/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
```

**Note**: `AZURE_OPENAI_ENDPOINT` must include the full path `/openai/v1/` at the end.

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
    assert result["subject"] == "Hello"
    assert result["body"] == "Body here"
```

### Test Full Graph
```python
# tests/test_graph.py
import pytest
from ..graph import build_graph

def test_graph_classifies_complaint():
    graph = build_graph()
    result = graph.invoke({
        "raw_email": "From: angry@customer.com\nSubject: Broken!\n\nThis is terrible!"
    })
    assert result["classification"]["category"] == "complaint"
    assert result["classification"]["confidence"] >= 0.5
```

### Run Tests
```bash
cd agent1_classifier
pytest tests/ -v
```

---

## Development Workflow

### Working on a Single Agent
```bash
cd agent1_classifier
claude   # Claude Code reads agent-specific CLAUDE.md
```

### Working on Full Project
```bash
cd email-agents-project
claude   # Claude Code reads root CLAUDE.md
```

---

## Commands for Claude Code

When working on this project:

1. **Check which directory you're in** - root vs agent subdirectory
2. **Always check LangGraph docs** before implementing new patterns
3. **Use TypedDict** for all state definitions
4. **One node per file** under `nodes/` directory
5. **Include tests** for each node and the full graph
6. **Each agent is independent** - own requirements.txt, tests
7. **Test with `graph.invoke()`** directly
8. **Use structured outputs** from LLM for classification (JSON mode)
9. **NEVER install packages directly with pip** - Always add to requirements.txt first, then install via `pip install -r requirements.txt`

### Quick Commands
```bash
# Run agent
cd agent1_classifier
python -m main

# Run tests
pytest tests/ -v

# Install dependencies (ALWAYS use requirements.txt)
pip install -r requirements.txt
```