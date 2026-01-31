# How to Test the Email Classifier Agent

This guide covers testing the Email Classifier agent with different scenarios.

## Prerequisites

1. Install dependencies:
```bash
pip install -r agent1_classifier/requirements.txt
```

2. Set up environment variables in `.env`:
```bash
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/openai/v1/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-mini
```

3. Start the servers:
```bash
python -m agent1_classifier.main
```

This starts:
- **FastAPI Server**: http://localhost:8000
- **A2A Server**: http://localhost:8001

---

## Test Scenarios

### 1. FastAPI - High Confidence (No Human Review)

High confidence emails (>= 0.8) complete automatically without human review.

**Request:**
```bash
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{
    "raw_email": "From: angry@customer.com\nSubject: Product is broken!\n\nThis is terrible! I bought your product yesterday and it already stopped working. I demand a full refund immediately!"
  }'
```

**Expected Response:**
```json
{
  "thread_id": "uuid-here",
  "status": "completed",
  "result": {
    "sender": "angry@customer.com",
    "subject": "Product is broken!",
    "body": "This is terrible! I bought your product yesterday...",
    "classification": {
      "category": "complaint",
      "priority": "high",
      "confidence": 0.95
    }
  }
}
```

---

### 2. FastAPI - Low Confidence (With Human Review)

Low confidence emails (< 0.8) pause for human review.

**Step 1: Submit email that triggers low confidence**
```bash
curl -X POST http://localhost:8000/process \
  -H "Content-Type: application/json" \
  -d '{
    "raw_email": "From: user@example.com\nSubject: Hello\n\nJust wanted to reach out about something."
  }'
```

**Expected Response (Paused):**
```json
{
  "thread_id": "abc-123-thread-id",
  "status": "paused",
  "result": {
    "sender": "user@example.com",
    "subject": "Hello",
    "body": "Just wanted to reach out about something.",
    "classification": {
      "category": "other",
      "priority": "medium",
      "confidence": 0.5
    }
  }
}
```

**Step 2: Check status (optional)**
```bash
curl http://localhost:8000/status/abc-123-thread-id
```

**Expected Response:**
```json
{
  "thread_id": "abc-123-thread-id",
  "status": "paused",
  "result": {...},
  "interrupt_data": {
    "message": "Classification confidence is below threshold. Please review.",
    "threshold": 0.8,
    "proposed_classification": {...}
  }
}
```

**Step 3a: Resume with approval**
```bash
curl -X POST http://localhost:8000/resume/abc-123-thread-id \
  -H "Content-Type: application/json" \
  -d '{
    "decision": {
      "approved": true,
      "notes": "Classification looks correct"
    }
  }'
```

**Step 3b: Resume with corrections**
```bash
curl -X POST http://localhost:8000/resume/abc-123-thread-id \
  -H "Content-Type: application/json" \
  -d '{
    "decision": {
      "approved": false,
      "corrected_category": "inquiry",
      "corrected_priority": "low",
      "notes": "This is actually an inquiry"
    }
  }'
```

**Expected Response (Completed):**
```json
{
  "thread_id": "abc-123-thread-id",
  "status": "completed",
  "result": {
    "classification": {
      "category": "inquiry",
      "priority": "low",
      "confidence": 1.0
    },
    "review_completed": true,
    "human_review": {
      "approved": false,
      "corrected_category": "inquiry",
      "corrected_priority": "low"
    }
  }
}
```

---

### 3. A2A Protocol - High Confidence (No Human Review)

**Get Agent Card:**
```bash
curl http://localhost:8001/.well-known/agent.json
```

**Send Message (High Confidence Email):**
```bash
curl -X POST http://localhost:8001/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "id": "test-001",
    "params": {
      "message": {
        "role": "user",
        "parts": [{
          "kind": "text",
          "text": "From: happy@customer.com\nSubject: Great product!\n\nI love your product! It works perfectly and exceeded my expectations. Thank you!"
        }]
      }
    }
  }'
```

**Expected Response:**
```json
{
  "jsonrpc": "2.0",
  "id": "test-001",
  "result": {
    "id": "task-id",
    "contextId": "context-id",
    "status": {
      "state": "completed"
    },
    "artifacts": [{
      "parts": [{
        "kind": "text",
        "text": "{\"status\": \"completed\", \"classification\": {\"category\": \"feedback\", \"priority\": \"low\", \"confidence\": 0.92}}"
      }]
    }]
  }
}
```

---

### 4. A2A Protocol - Low Confidence (With Human Review)

**Step 1: Send ambiguous email**
```bash
curl -X POST http://localhost:8001/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "id": "test-002",
    "params": {
      "message": {
        "role": "user",
        "parts": [{
          "kind": "text",
          "text": "From: someone@example.com\nSubject: FYI\n\nSharing this with you."
        }]
      }
    }
  }'
```

**Expected Response (Input Required):**
```json
{
  "jsonrpc": "2.0",
  "id": "test-002",
  "result": {
    "id": "task-id",
    "contextId": "context-id-to-use",
    "status": {
      "state": "input_required"
    },
    "artifacts": [{
      "parts": [{
        "kind": "text",
        "text": "{\"status\": \"paused\", \"message\": \"Low confidence classification. Human review required.\"}"
      }]
    }]
  }
}
```

**Step 2: Resume with same contextId**
```bash
curl -X POST http://localhost:8001/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "message/send",
    "id": "test-003",
    "params": {
      "contextId": "context-id-to-use",
      "message": {
        "role": "user",
        "parts": [{
          "kind": "text",
          "text": "{\"approved\": false, \"corrected_category\": \"other\", \"corrected_priority\": \"low\"}"
        }]
      }
    }
  }'
```

---

## Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "service": "email-classifier"
}
```

---

## Running Tests

```bash
# Run all tests
python -m pytest -v

# Run only agent1 tests
python -m pytest agent1_classifier/tests/ -v

# Run specific test file
python -m pytest agent1_classifier/tests/test_human_review.py -v
```

---

## Email Categories

| Category | Description | Example |
|----------|-------------|---------|
| `complaint` | Customer complaints, issues | "Product broken", "Bad service" |
| `inquiry` | Questions, requests for info | "What are your prices?", "How do I..." |
| `feedback` | Positive feedback, suggestions | "Great product!", "You should add..." |
| `spam` | Promotional, unsolicited | Marketing emails, newsletters |
| `other` | Doesn't fit above categories | General messages |

## Priority Levels

| Priority | Description |
|----------|-------------|
| `high` | Urgent, needs immediate attention |
| `medium` | Normal priority |
| `low` | Can be addressed later |

---

## Confidence Threshold

- **>= 0.8**: Auto-completes without human review
- **< 0.8**: Pauses for human review

The threshold is configured in `agent1_classifier/state.py`:
```python
CONFIDENCE_THRESHOLD = 0.8
```
