from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from backend import chain_builder
from backend.service_factory import build_query_service
from backend.query_service import PLATFORM_WHATSAPP, PLATFORM_CHAT_API
from backend.utils.analytics import get_query_logger
from whatsapp.whatsapp_sender import WhatsAppSender, extract_incoming_text_message
import config
from typing import Optional

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None   # the caller makes up a random id and keeps sending it

app = FastAPI()

query_logger = get_query_logger()
VERIFY_TOKEN = config.WHATSAPP_VERIFY_TOKEN

query_service = build_query_service(chain_builder.build_rag_chain())
whatsapp_sender = WhatsAppSender(config.WHATSAPP_TOKEN, config.WHATSAPP_PHONE_NUMBER_ID)

@app.get("/webhook")
async def verify_webhook(request: Request):
    """
    Description: Handles Meta's webhook verification handshake - Meta calls
        this once when the webhook URL is first configured, to confirm we
        own it.
    Inputs: request (FastAPI Request - its query params are read). Reads
        global VERIFY_TOKEN.
    Outputs: returns the challenge string (200) on success, or
        "Verification failed" (403) otherwise.
    Dependencies: none.
    Utilities: registered as the GET /webhook FastAPI route.
    """
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN:
        return PlainTextResponse(challenge, status_code=200)
    return PlainTextResponse("Verification failed", status_code=403)


@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    """
    Description: Handles an incoming WhatsApp message - answers it using
        the RAG chain and sends the reply back. Always returns a success
        status to Meta (even on internal errors) so Meta doesn't keep
        retrying the same webhook delivery. Runs async end-to-end: the
        LLM call and the WhatsApp send both happen with `await`, so this
        request doesn't block other incoming webhook calls while it waits.
    Inputs: request (FastAPI Request - its JSON body is read). Reads
        global rag_chain, _whatsapp_sender.
    Outputs: returns a dict (FastAPI turns it into JSON automatically).
    Dependencies: calls _extract_incoming_text_message(), rag_chain.ainvoke(),
        clean_llm_response(), _whatsapp_sender.send_text().
    Utilities: registered as the POST /webhook FastAPI route.
    """
    try:
        body = await request.json()
        incoming = extract_incoming_text_message(body)
        if incoming is None:
            return {"status": "success"}

        message_body, sender_phone = incoming
        # /chat: the session id comes from the caller (None = no memory)
        result = await query_service.answer_question_async(payload.message, PLATFORM_CHAT_API, payload.session_id)
        await whatsapp_sender.send_text(sender_phone, result.answer)
        return {"status": "success"}
    except Exception as e:
        print(f"Error handling webhook payload: {e}")
        return {"status": "ignored"}


@app.post("/chat")
async def call_chat_loop(payload: ChatRequest):
    try:
        result = await query_service.answer_question_async(payload.message, PLATFORM_CHAT_API)
        return {"status": "success", "answer": result.answer, "cached": result.cache_hit}
    except Exception as e:
        print(f"Error handling chat request: {e}")
        return {"status": "error", "message": str(e)}
class ChatRequest(BaseModel):
    message: str


@app.get("/analytics")
async def get_analytics():
    """
    Description: Returns basic analytics stats and recent queries.
    """
    stats = query_logger.get_stats()
    recent = query_logger.get_recent_queries(limit=10)
    return {
        "status": "success",
        "stats": stats,
        "recent_queries": recent
    }