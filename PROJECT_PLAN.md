# Email Processing Agents - Project Architecture & Plan

## Project Overview

A multi-agent email processing system using LangGraph for orchestration, Azure OpenAI for LLM capabilities, with FastAPI for external access and A2A protocol for agent-to-agent communication.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           EMAIL PROCESSING SYSTEM                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   EXTERNAL CLIENTS                                                           │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                      │
│   │  Your Apps   │  │   Webhooks   │  │  Dashboard   │                      │
│   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘                      │
│          │                 │                 │                               │
│          └─────────────────┼─────────────────┘                               │
│                            │                                                 │
│                            ▼                                                 │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                      AGENT 1: CLASSIFIER                             │   │
│   │                                                                      │   │
│   │   ┌────────────────────────────────────────────────────────────┐    │   │
│   │   │                    SHARED CORE                              │    │   │
│   │   │                                                             │    │   │
│   │   │   ┌─────────────┐    ┌──────────────────┐    ┌─────────┐   │    │   │
│   │   │   │ read_email  │───▶│ classify_email   │───▶│   END   │   │    │   │
│   │   │   └─────────────┘    └──────────────────┘    └─────────┘   │    │   │
│   │   │                              │                              │    │   │
│   │   │                              ▼                              │    │   │
│   │   │                    [confidence < 0.8?]                      │    │   │
│   │   │                        │         │                          │    │   │
│   │   │                       YES        NO                         │    │   │
│   │   │                        │         │                          │    │   │
│   │   │                        ▼         ▼                          │    │   │
│   │   │               human_review   auto_complete                  │    │   │
│   │   │                                                             │    │   │
│   │   └─────────────────────────────────────────────────────────────┘    │   │
│   │                            ▲                                         │   │
│   │                            │                                         │   │
│   │              ┌─────────────┴─────────────┐                          │   │
│   │              │                           │                          │   │
│   │   ┌─────────────────────┐     ┌─────────────────────┐              │   │
│   │   │   FastAPI (:8000)   │     │    A2A (:8001)      │              │   │
│   │   │                     │     │                     │              │   │
│   │   │ POST /process       │     │ /.well-known/       │              │   │
│   │   │ POST /resume/{id}   │     │    agent.json       │              │   │
│   │   │ GET  /status/{id}   │     │ POST /a2a/          │              │   │
│   │   │ GET  /health        │     │                     │              │   │
│   │   └─────────────────────┘     └─────────────────────┘              │   │
│   │                                          ▲                          │   │
│   └──────────────────────────────────────────┼──────────────────────────┘   │
│                                              │                               │
│                                              │ A2A Protocol                  │
│                                              │                               │
│   ┌──────────────────────────────────────────┼──────────────────────────┐   │
│   │                      AGENT 2: RESPONDER  │                           │   │
│   │                                          ▼                           │   │
│   │   ┌─────────────────────────────────────────────────────────────┐   │   │
│   │   │                    SHARED CORE                               │   │   │
│   │   │                                                              │   │   │
│   │   │   ┌──────────────────┐    ┌──────────────┐    ┌─────────┐   │   │   │
│   │   │   │ generate_response│───▶│ format_email │───▶│   END   │   │   │   │
│   │   │   └──────────────────┘    └──────────────┘    └─────────┘   │   │   │
│   │   │                                                              │   │   │
│   │   └─────────────────────────────────────────────────────────────┘   │   │
│   │                                                                      │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Agent Orchestration | LangGraph 1.0+ |
| LLM | Azure OpenAI (gpt-4o-mini) |
| REST API | FastAPI + Uvicorn |
| Agent Protocol | A2A (Google) |
| Validation | Pydantic |
| Testing | pytest |
| State Persistence | SQLite/PostgreSQL (checkpointer) |

---

## Project Structure

```
agent-email-parse/
│
├── CLAUDE.md                        # AI assistant context
├── PROJECT_PLAN.md                  # This file
├── .env                             # Environment variables
│
├── agent1_classifier/               # AGENT 1 - Email Classifier
│   ├── __init__.py
│   ├── state.py                     # ✅ COMPLETE
│   ├── graph.py                     # ✅ COMPLETE (with human review flow)
│   ├── main.py                      # ✅ COMPLETE (dual server startup)
│   │
│   ├── nodes/
│   │   ├── __init__.py              # ✅ COMPLETE
│   │   ├── read_email.py            # ✅ COMPLETE
│   │   ├── classify_email.py        # ✅ COMPLETE
│   │   └── human_review.py          # ✅ COMPLETE (Phase 5)
│   │
│   ├── api_server.py                # ✅ COMPLETE (Phase 1)
│   ├── agent_card.py                # ✅ COMPLETE (Phase 2)
│   ├── agent_executor.py            # ✅ COMPLETE (Phase 2)
│   ├── a2a_server.py                # ✅ COMPLETE (Phase 3)
│   │
│   ├── requirements.txt             # ✅ COMPLETE (has A2A deps)
│   └── tests/
│       ├── __init__.py              # ✅ COMPLETE
│       ├── test_nodes.py            # ✅ COMPLETE
│       ├── test_graph.py            # ✅ COMPLETE
│       ├── test_api.py              # ✅ COMPLETE (Phase 1)
│       ├── test_agent_card.py       # ✅ COMPLETE (Phase 2)
│       ├── test_agent_executor.py   # ✅ COMPLETE (Phase 2)
│       ├── test_a2a.py              # ✅ COMPLETE (Phase 3)
│       ├── test_main.py             # ✅ COMPLETE (Phase 4)
│       └── test_human_review.py     # ✅ COMPLETE (Phase 5)
│
├── agent2_responder/                # AGENT 2 - Email Responder
│   ├── __init__.py                  # ✅ COMPLETE
│   ├── state.py                     # ✅ COMPLETE
│   ├── graph.py                     # ✅ COMPLETE
│   ├── main.py                      # ✅ COMPLETE
│   │
│   ├── nodes/
│   │   ├── __init__.py              # ✅ COMPLETE
│   │   ├── generate_response.py     # ✅ COMPLETE
│   │   └── format_email.py          # ✅ COMPLETE
│   │
│   ├── requirements.txt             # ✅ COMPLETE
│   └── tests/
│       ├── __init__.py              # ✅ COMPLETE
│       ├── test_nodes.py            # ✅ COMPLETE
│       └── test_graph.py            # ✅ COMPLETE
│
└── shared/                          # 📋 FUTURE - Shared utilities
    ├── __init__.py
    ├── llm_client.py
    └── constants.py
```

**Legend:**
- ✅ COMPLETE - Done and tested
- 🔄 MODIFY - Exists, needs changes
- 📋 PLANNED - Not yet started

---

## Agent Specifications

### Agent 1: Email Classifier

| Attribute | Value |
|-----------|-------|
| **Purpose** | Parse and classify emails by category/priority |
| **Input** | Raw email string |
| **Output** | `{sender, subject, body, classification, error}` |
| **Categories** | complaint, inquiry, feedback, spam, other |
| **Priorities** | high, medium, low |
| **Ports** | FastAPI :8000, A2A :8001 |

**Workflow:**
```
read_email → classify_email → [confidence check] → human_review / auto_complete → END
```

### Agent 2: Email Responder

| Attribute | Value |
|-----------|-------|
| **Purpose** | Generate contextual email responses |
| **Input** | `{sender, subject, body, classification}` from Agent 1 |
| **Output** | `{response_text, formatted_email, error}` |
| **Config** | `max_body_length=1000` (truncation) |
| **Tones** | complaint→apologetic, inquiry→helpful, feedback→thankful, spam→skip |

**Workflow:**
```
generate_response → format_email → END
```

---

## Implementation Phases

### Completed Work

| Phase | Description | Status | Tests |
|-------|-------------|--------|-------|
| Agent 1 Core | state.py, nodes, graph.py | ✅ Complete | 33 passing |
| Agent 2 Core | state.py, nodes, graph.py, main.py | ✅ Complete | 42 passing |

**Total Tests: 75 passing**

---

### Phase 1: FastAPI Server (Agent 1)

**Goal:** REST API for external apps and human review

**Files to Create:**
| File | Purpose |
|------|---------|
| `api_server.py` | FastAPI application |
| `tests/test_api.py` | API endpoint tests |

**Endpoints:**
| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `/process` | Start email classification |
| GET | `/status/{thread_id}` | Check processing status |
| POST | `/resume/{thread_id}` | Resume after human review |
| GET | `/health` | Health check |

**Dependencies to Add:**
```
fastapi>=0.100.0
uvicorn>=0.23.0
```

**Acceptance Criteria:**
- [ ] FastAPI server starts on port 8000
- [ ] `/process` accepts email and returns thread_id
- [ ] `/status` returns current state
- [ ] `/health` returns 200 OK
- [ ] All tests pass

---

### Phase 2: A2A Card & Executor (Agent 1)

**Goal:** Define agent capabilities and bridge A2A ↔ LangGraph

**Files to Create:**
| File | Purpose |
|------|---------|
| `agent_card.py` | Agent capabilities definition |
| `agent_executor.py` | Bridges A2A requests to graph.invoke() |

**Agent Card Fields:**
| Field | Value |
|-------|-------|
| name | EmailClassifier |
| description | Classifies emails by category and priority |
| version | 1.0.0 |
| skills | classify_email |
| url | http://localhost:8001/a2a |

**Executor Responsibilities:**
- Receive A2A message
- Extract email content
- Call `graph.invoke()`
- Map LangGraph states to A2A task states
- Return A2A response

**Acceptance Criteria:**
- [ ] AgentCard defined with skills
- [ ] AgentExecutor bridges A2A → LangGraph
- [ ] Task states mapped correctly
- [ ] Unit tests pass

---

### Phase 3: A2A Server (Agent 1)

**Goal:** A2A protocol server on port 8001

**Files to Create:**
| File | Purpose |
|------|---------|
| `a2a_server.py` | A2A server setup |
| `tests/test_a2a.py` | A2A protocol tests |

**Endpoints (A2A Standard):**
| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/.well-known/agent.json` | Agent discovery |
| POST | `/a2a/` | Message send/receive |

**Dependencies to Add:**
```
a2a-sdk
httpx>=0.24.0
```

**Acceptance Criteria:**
- [ ] A2A server starts on port 8001
- [ ] `/.well-known/agent.json` returns agent card
- [ ] `/a2a/` processes messages
- [ ] Task states work correctly
- [ ] All tests pass

---

### Phase 4: Dual Server Startup (Agent 1)

**Goal:** Single main.py starts both servers

**Files to Modify:**
| File | Changes |
|------|---------|
| `main.py` | Start FastAPI + A2A in threads |
| `requirements.txt` | Add all dependencies |

**Architecture:**
```
main.py
   │
   ├── Thread 1: FastAPI (:8000)
   │      └── api_server.create_app()
   │
   └── Thread 2: A2A (:8001)
          └── a2a_server.create_app()
```

**Startup Command:**
```bash
python -m agent1_classifier.main
```

**Acceptance Criteria:**
- [ ] Single command starts both servers
- [ ] FastAPI responds on :8000
- [ ] A2A responds on :8001
- [ ] Both share same graph instance
- [ ] Graceful shutdown works

---

### Phase 5: Human Review Flow (Agent 1)

**Goal:** Implement interrupt/resume with persistent state

**Components:**
| Component | Purpose |
|-----------|---------|
| Checkpointer | Persist workflow state |
| Conditional routing | Route low confidence to human review |
| Resume handling | Continue workflow after human input |

**Checkpointer Options:**
| Type | Use Case |
|------|----------|
| `MemorySaver` | Development/testing |
| `SqliteSaver` | Local persistence |
| `PostgresSaver` | Production |

**Flow:**
```
classify_email
      │
      ▼
confidence >= 0.8? ──YES──▶ auto_complete ──▶ END
      │
      NO
      │
      ▼
human_review (interrupt)
      │
      ▼
[Human provides input]
      │
      ▼
resume ──▶ END
```

**API Behavior:**
| Server | Pause Response | Resume Method |
|--------|----------------|---------------|
| FastAPI | `{"status": "paused", "thread_id": "..."}` | `POST /resume/{thread_id}` |
| A2A | `{"state": "input-required", "contextId": "..."}` | `POST /a2a/` with same contextId |

**Acceptance Criteria:**
- [x] Low confidence emails pause for review
- [x] State persists across restarts
- [x] FastAPI resume works
- [x] A2A resume works
- [x] High confidence emails complete automatically

---

## Progress Tracker

### Overall Progress

| Component | Status | Progress |
|-----------|--------|----------|
| Agent 1 Core | ✅ Complete | 100% |
| Agent 2 Core | ✅ Complete | 100% |
| Phase 1: FastAPI | ✅ Complete | 100% |
| Phase 2: A2A Card/Executor | ✅ Complete | 100% |
| Phase 3: A2A Server | ✅ Complete | 100% |
| Phase 4: Dual Startup | ✅ Complete | 100% |
| Phase 5: Human Review | ✅ Complete | 100% |

### Test Coverage

| Component | Tests | Status |
|-----------|-------|--------|
| Agent 1 nodes | 26 | ✅ Passing |
| Agent 1 graph | 7 | ✅ Passing |
| Agent 1 API | 15 | ✅ Passing |
| Agent 1 A2A Card | 17 | ✅ Passing |
| Agent 1 A2A Executor | 14 | ✅ Passing |
| Agent 1 A2A Server | 22 | ✅ Passing |
| Agent 1 Main/Dual Startup | 20 | ✅ Passing |
| Agent 1 Human Review | 21 | ✅ Passing |
| Agent 1 Graph (updated) | 11 | ✅ Passing |
| Agent 2 nodes | 32 | ✅ Passing |
| Agent 2 graph | 10 | ✅ Passing |
| **Total** | **188** | ✅ Passing |

---

## Commands Reference

### Development

```bash
# Run Agent 1 (current)
python -m agent1_classifier.main

# Run Agent 2 (current)
python -m agent2_responder.main

# Run tests
python -m pytest agent1_classifier/tests/ -v
python -m pytest agent2_responder/tests/ -v

# Run all tests
python -m pytest -v
```

### Future (After Phase 4)

```bash
# Start Agent 1 (both servers)
python -m agent1_classifier.main
# FastAPI: http://localhost:8000
# A2A:     http://localhost:8001

# Test FastAPI
curl http://localhost:8000/health
curl -X POST http://localhost:8000/process -d '{"raw_email": "..."}'

# Test A2A
curl http://localhost:8001/.well-known/agent.json
```

---

## Environment Variables

```bash
# .env file
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/openai/v1/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini

# Future: A2A Configuration
FASTAPI_PORT=8000
A2A_PORT=8001
```

---

## Notes & Decisions

| Date | Decision | Rationale |
|------|----------|-----------|
| 2025-01-29 | Agent 2 takes full context from Agent 1 | Better response generation with sender, subject, body |
| 2025-01-29 | max_body_length=1000 for Agent 2 | Control token usage and cost |
| 2025-01-29 | Run FastAPI + A2A in single process | Simpler deployment, shared graph |
| 2025-01-29 | Human review for confidence < 0.8 | Balance automation with accuracy |

---

## References

- [LangGraph Docs](https://docs.langchain.com/oss/python/langgraph/overview)
- [A2A Protocol](https://a2aprotocol.ai/)
- [A2A Python SDK](https://github.com/google/A2A)
- [FastAPI Docs](https://fastapi.tiangolo.com/)
- [Azure OpenAI](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
