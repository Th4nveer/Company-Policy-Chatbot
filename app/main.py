"""
RAG Chatbot API using Agno framework.

Provides a FastAPI server with:
- POST /chat          — send a message, get an AI response (Agentic RAG)
- GET  /sessions      — list all chat sessions
- GET  /sessions/{id} — get full message history for a session
- DELETE /sessions    — delete all sessions
- DELETE /sessions/{id} — delete a single session
"""

import os
import uuid
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from agno.agent import Agent
from agno.models.huggingface import HuggingFace
from agno.db.sqlite import SqliteDb

# Import the shared knowledge base factory
from app.ingest import get_knowledge_base

# --- Configuration ---
HF_MODEL = "Qwen/Qwen2.5-72B-Instruct"
DB_FILE = "agent_sessions.db"

SYSTEM_INSTRUCTION = (
    "You are an HR and Company Policy assistant. "
    "Answer questions based ONLY on the provided context from the knowledge base. "
    "If the answer is missing, state that you cannot find it in the policies. "
    "IMPORTANT: Always provide COMPLETE answers. "
    "Never truncate or summarize numbered steps. "
    "Use markdown formatting."
)

# --- Initialize Agno components ---
knowledge_base = get_knowledge_base()

db = SqliteDb(
    db_file=DB_FILE,
    session_table="chat_sessions",
)

agent = Agent(
    name="Company Policy Assistant",
    model=HuggingFace(
        id=HF_MODEL,
        max_tokens=1500,
        temperature=0.2,
    ),
    db=db,
    add_history_to_context=True,
    num_history_runs=10,
    instructions=[SYSTEM_INSTRUCTION],
    markdown=True,
    add_datetime_to_context=True,
)

# --- FastAPI app ---
app = FastAPI(title="Agno RAG Chatbot")

# Serve frontend
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


# --- Helpers ---
def _format_timestamp(ts) -> str:
    """Convert a unix timestamp (int/float) or string to ISO format."""
    if ts is None:
        return datetime.now().isoformat()
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts).isoformat()
    return str(ts)


def _clean_user_message(content: str) -> str:
    """Strip the injected context from the user message if present."""
    if not content:
        return ""
    if content.startswith("Context from knowledge base:") and "\n\nQuestion: " in content:
        parts = content.split("\n\nQuestion: ", 1)
        if len(parts) > 1:
            return parts[1]
    return content


# --- Session management endpoints ---

@app.get("/sessions")
async def list_sessions():
    """Return all chat sessions sorted by most recent first."""
    try:
        all_sessions = db.get_sessions()
    except Exception:
        all_sessions = []

    sessions = []
    for session in all_sessions:
        # Handle both AgentSession objects and dicts
        if isinstance(session, dict):
            session_id = session.get("session_id", "")
            created_at = session.get("created_at")
        else:
            session_id = getattr(session, "session_id", "")
            created_at = getattr(session, "created_at", None)

        if not session_id:
            continue

        # Build title from the first user message
        title = "New Chat"
        try:
            if hasattr(session, "get_chat_history"):
                messages = session.get_chat_history()
                for msg in messages:
                    if msg.role == "user":
                        content = msg.get_content_string()
                        if content.strip():
                            clean_content = _clean_user_message(content)
                            title = clean_content[:60] + ("..." if len(clean_content) > 60 else "")
                            break
        except Exception:
            pass

        sessions.append({
            "session_id": session_id,
            "title": title,
            "created_at": _format_timestamp(created_at),
        })

    # Sort by created_at descending
    sessions.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    return sessions


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Return full message history for a specific session."""
    try:
        session = db.get_session(session_id=session_id)
    except Exception:
        session = None

    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Get messages from the session
    messages = []
    title = "New Chat"
    try:
        chat_history = session.get_chat_history()
        for msg in chat_history:
            role = msg.role
            if role in ("user", "assistant"):
                content = msg.get_content_string()
                if role == "user":
                    content = _clean_user_message(content)
                if content.strip():
                    messages.append({"role": role, "content": content})
    except Exception:
        pass

    # Extract title from first user message
    for msg in messages:
        if msg["role"] == "user":
            title = msg["content"][:60] + ("..." if len(msg["content"]) > 60 else "")
            break

    return {
        "session_id": session_id,
        "title": title,
        "created_at": _format_timestamp(getattr(session, "created_at", None)),
        "messages": messages,
    }


@app.delete("/sessions")
async def delete_all_sessions():
    """Delete all chat sessions."""
    try:
        all_sessions = db.get_sessions()
        for session in all_sessions:
            if isinstance(session, dict):
                sid = session.get("session_id", "")
            else:
                sid = getattr(session, "session_id", "")
            if sid:
                db.delete_session(session_id=sid)
    except Exception:
        pass
    return {"status": "all_deleted"}


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a single chat session."""
    try:
        db.delete_session(session_id=session_id)
        return {"status": "deleted", "session_id": session_id}
    except Exception:
        raise HTTPException(status_code=404, detail="Session not found.")


# --- Chat endpoint ---

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # Resolve or create session
        session_id = request.session_id or str(uuid.uuid4())

        # Search knowledge base manually and build context (like the old code)
        context_text = ""
        try:
            results = knowledge_base.search(query=request.message, max_results=10)
            if results:
                context_text = "\n\n".join(doc.content for doc in results if doc.content)
        except Exception as e:
            print(f"Knowledge search error: {e}")

        # Build the user message with explicit context — same pattern as pre-Agno code
        if context_text:
            user_message = (
                f"Context from knowledge base:\n{context_text}\n\n"
                f"Question: {request.message}"
            )
        else:
            user_message = request.message

        # Run the Agno agent — handles history and LLM call
        response = agent.run(
            user_message,
            session_id=session_id,
        )

        assistant_text = response.content or "No response generated."

        return ChatResponse(response=assistant_text, session_id=session_id)

    except Exception as e:
        print(f"Error handling request: {e}")
        raise HTTPException(status_code=500, detail=str(e))