"""Minimal FastAPI proxy for a deployed A2A agent (Agent Runtime, agents-cli 1.1.0+).

The browser talks ONLY to this proxy (same origin, no CORS, no GCP creds in the
browser). The proxy authenticates with Application Default Credentials and
forwards chat to the deployed agent over the A2A protocol, returning replies as
structured parts the chat UI knows how to show:

  * {"kind": "text", "text": ...}  -> a normal chat bubble
  * {"kind": "a2ui", "data": ...}  -> one A2UI message (beginRendering /
    surfaceUpdate); static/index.html renders these as a card.
"""

import os
import uuid

import google.auth
import google.auth.transport.requests
import httpx
import a2a.client
from a2a.client import ClientConfig, ClientFactory
from a2a.types import (
    AgentCard,
    Message,
    Part,
    Role,
    SendMessageRequest,
    TaskArtifactUpdateEvent,
)
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from google.protobuf.json_format import MessageToDict

RESOURCE = os.environ.get(
    "AGENT_ENGINE_RESOURCE_NAME",
    "projects/517589332519/locations/us-east1/reasoningEngines/5095207251858161664",
)
AGENT_DIRECTORY = os.environ.get("AGENT_DIRECTORY", "app")
LOCATION = RESOURCE.split("/locations/")[1].split("/")[0]

A2A_BASE = (
    f"https://{LOCATION}-aiplatform.googleapis.com/reasoningEngines/v1/"
    f"{RESOURCE}/api/a2a/{AGENT_DIRECTORY}"
)

_A2UI_MIME = "application/json+a2ui"

_creds, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)


def _auth_headers() -> dict[str, str]:
    _creds.refresh(google.auth.transport.requests.Request())
    return {
        "Authorization": f"Bearer {_creds.token}",
        "Content-Type": "application/json",
    }


app = FastAPI()


@app.exception_handler(Exception)
async def _json_errors(request: Request, exc: Exception):
    return JSONResponse(
        status_code=200,
        content={
            "parts": [{"kind": "text", "text": f"Error: {type(exc).__name__}: {exc}"}]
        },
    )


_contexts: dict[str, str] = {}


def _extract_parts(parts: list) -> list[dict]:
    """Turn A2A response parts into structured parts for the chat UI."""
    out: list[dict] = []
    for p in parts:
        root = getattr(p, "root", p)
        text = getattr(root, "text", None)
        if text:
            text_str = str(text).strip()
            if "Cannot add session to memory" in text_str or "memory service is not available" in text_str:
                continue
            out.append({"kind": "text", "text": text_str})
            continue

        has_data = False
        if hasattr(root, "HasField"):
            has_data = root.HasField("data")
        elif getattr(root, "data", None) is not None:
            has_data = True

        if has_data:
            data_val = root.data
            data_dict = MessageToDict(data_val) if hasattr(data_val, "DESCRIPTOR") else (data_val if isinstance(data_val, dict) else {})
            
            meta_dict = {}
            if hasattr(root, "HasField") and root.HasField("metadata"):
                meta_dict = MessageToDict(root.metadata)
            elif getattr(root, "metadata", None):
                meta_val = root.metadata
                meta_dict = MessageToDict(meta_val) if hasattr(meta_val, "DESCRIPTOR") else (meta_val if isinstance(meta_val, dict) else {})

            mime = str(meta_dict.get("mimeType") or meta_dict.get("mime_type") or "")
            
            if "a2ui" in mime or "surfaceUpdate" in data_dict or "beginRendering" in data_dict or "a2ui" in str(data_dict):
                a2ui_payload = data_dict.get("data") if ("data" in data_dict and isinstance(data_dict["data"], dict)) else data_dict
                out.append({"kind": "a2ui", "data": a2ui_payload})
    return out


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    message = body.get("message", "")
    user_id = body.get("user_id") or "web-user"
    parts: list[dict] = []

    async with httpx.AsyncClient(headers=_auth_headers(), timeout=httpx.Timeout(120.0, connect=30.0)) as client:
        card = a2a.client.minimal_agent_card(A2A_BASE, transports=["JSONRPC"])
        factory = ClientFactory(ClientConfig(httpx_client=client))
        a2a_client = factory.create(card)

        msg = Message(
            message_id=str(uuid.uuid4()),
            role=Role.ROLE_USER,
            parts=[Part(text=message)],
        )
        if _contexts.get(user_id):
            msg.context_id = _contexts[user_id]

        request_msg = SendMessageRequest(message=msg)

        last_task = None
        async for event in a2a_client.send_message(request_msg):
            if isinstance(event, tuple):
                task, update = event
                if task is not None:
                    last_task = task
                    if getattr(task, "context_id", None):
                        _contexts[user_id] = task.context_id
                if isinstance(update, TaskArtifactUpdateEvent):
                    parts.extend(_extract_parts(getattr(getattr(update, "artifact", None), "parts", [])))
            elif hasattr(event, "HasField"):
                if event.HasField("task"):
                    last_task = event.task
                    if event.task.context_id:
                        _contexts[user_id] = event.task.context_id
                elif event.HasField("artifact_update"):
                    parts.extend(_extract_parts(event.artifact_update.artifact.parts))

        # Fallback: pull parts from final task artifacts and history
        if not parts and last_task is not None:
            for artifact in getattr(last_task, "artifacts", None) or []:
                parts.extend(_extract_parts(getattr(artifact, "parts", [])))
            for history_msg in getattr(last_task, "history", None) or []:
                r_val = getattr(history_msg, "role", None)
                if r_val in [Role.ROLE_AGENT, "ROLE_AGENT", "agent"]:
                    parts.extend(_extract_parts(getattr(history_msg, "parts", [])))

    if not parts:
        parts = [{"kind": "text", "text": "(The agent didn't return a reply.)"}]
    return JSONResponse({"parts": parts})


_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
