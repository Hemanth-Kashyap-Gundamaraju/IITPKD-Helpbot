from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

import config
from backend import chain_builder
from backend.query_service import PLATFORM_CHAT_API, PLATFORM_WHATSAPP
from backend.service_factory import build_query_service
from backend.utils.analytics import get_query_logger
from whatsapp.whatsapp_sender import WhatsAppSender, extract_incoming_text_message

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
STATUS_SUCCESS = "success"
STATUS_ERROR = "error"
STATUS_IGNORED = "ignored"

VERIFY_SUBSCRIBE_MODE = "subscribe"
VERIFICATION_FAILED_MESSAGE = "Verification failed"
HTTP_OK = 200
HTTP_FORBIDDEN = 403

ANALYTICS_RECENT_LIMIT = 10


class ChatRequest(BaseModel):
    """
    Description: The JSON body that /chat expects. The caller makes up a
        random session_id and keeps sending it, so the bot can remember
        the conversation. Defined only ONCE in this file.
    Inputs (constructor): message (string), session_id (string, optional).
    Utilities: used by call_chat_loop().
    """
    message: str
    session_id: Optional[str] = None


app = FastAPI()

query_logger = get_query_logger()
VERIFY_TOKEN = config.WHATSAPP_VERIFY_TOKEN

query_service = build_query_service(chain_builder.build_rag_chain())
whatsapp_sender = WhatsAppSender(config.WHATSAPP_TOKEN, config.WHATSAPP_PHONE_NUMBER_ID)


def _is_valid_verification(mode, token):
    """
    Description: Checks that Meta's verification request is the real one.
    Inputs: mode (string), token (string). Reads globals
        VERIFY_SUBSCRIBE_MODE, VERIFY_TOKEN.
    Outputs: returns True/False.
    Dependencies: none.
    Utilities: called by verify_webhook().
    """
    return mode == VERIFY_SUBSCRIBE_MODE and token == VERIFY_TOKEN


def _success_response():
    """
    Description: Builds the small "all good" reply that Meta expects.
    Inputs: none. Reads global STATUS_SUCCESS.
    Outputs: returns a dict.
    Dependencies: none.
    Utilities: called by whatsapp_webhook().
    """
    return {"status": STATUS_SUCCESS}


def _ignored_response():
    """
    Description: Builds the reply for a webhook call that failed inside.
        We still return a normal reply so Meta does not keep retrying.
    Inputs: none. Reads global STATUS_IGNORED.
    Outputs: returns a dict.
    Dependencies: none.
    Utilities: called by whatsapp_webhook().
    """
    return {"status": STATUS_IGNORED}


def _chat_success_response(result):
    """
    Description: Builds the /chat reply when the question was answered.
    Inputs: result (QueryResult). Reads global STATUS_SUCCESS.
    Outputs: returns a dict with status, answer and cached.
    Dependencies: none.
    Utilities: called by call_chat_loop().
    """
    return {"status": STATUS_SUCCESS, "answer": result.answer, "cached": result.cache_hit}


def _chat_error_response(error):
    """
    Description: Builds the /chat reply when something went wrong.
    Inputs: error (an exception). Reads global STATUS_ERROR.
    Outputs: returns a dict with status and message.
    Dependencies: none.
    Utilities: called by call_chat_loop().
    """
    return {"status": STATUS_ERROR, "message": str(error)}


async def _answer_and_reply(sender_phone, message_body):
    """
    Description: Answers one WhatsApp message and sends the answer back.
        The sender's phone number is the session id, so every phone
        number gets its own chat memory.
    Inputs: sender_phone (string), message_body (string). Reads global
        PLATFORM_WHATSAPP.
    Outputs: no return value.
    Dependencies: calls query_service.answer_question_async(),
        whatsapp_sender.send_text().
    Utilities: called by whatsapp_webhook().
    """
    result = await query_service.answer_question_async(
        message_body, PLATFORM_WHATSAPP, sender_phone
    )
    await whatsapp_sender.send_text(sender_phone, result.answer)


@app.get("/webhook")
async def verify_webhook(request: Request):
    """
    Description: Handles Meta's webhook verification handshake - Meta calls
        this once when the webhook URL is first configured.
    Inputs: request (FastAPI Request). Reads globals HTTP_OK, HTTP_FORBIDDEN,
        VERIFICATION_FAILED_MESSAGE.
    Outputs: returns the challenge string (200) or a failure text (403).
    Dependencies: calls _is_valid_verification().
    Utilities: registered as the GET /webhook route.
    """
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")

    if _is_valid_verification(mode, token):
        return PlainTextResponse(challenge, status_code=HTTP_OK)
    return PlainTextResponse(VERIFICATION_FAILED_MESSAGE, status_code=HTTP_FORBIDDEN)


@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    """
    Description: Handles an incoming WhatsApp message. Always returns a
        normal reply to Meta (even on internal errors) so Meta does not
        retry the same message again and again.
    Inputs: request (FastAPI Request - its JSON body is read).
    Outputs: returns a dict.
    Dependencies: calls extract_incoming_text_message(), _answer_and_reply(),
        _success_response(), _ignored_response().
    Utilities: registered as the POST /webhook route.
    """
    try:
        body = await request.json()
        incoming = extract_incoming_text_message(body)
        if incoming is None:
            return _success_response()

        message_body, sender_phone = incoming
        await _answer_and_reply(sender_phone, message_body)
        return _success_response()
    except Exception as error:
        print(f"Error handling webhook payload: {error}")
        return _ignored_response()


@app.post("/chat")
async def call_chat_loop(payload: ChatRequest):
    """
    Description: Answers one question sent to the API. The session id from
        the caller is passed on, so the bot remembers the conversation.
    Inputs: payload (ChatRequest). Reads global PLATFORM_CHAT_API.
    Outputs: returns a dict.
    Dependencies: calls query_service.answer_question_async(),
        _chat_success_response(), _chat_error_response().
    Utilities: registered as the POST /chat route.
    """
    try:
        result = await query_service.answer_question_async(
            payload.message, PLATFORM_CHAT_API, payload.session_id
        )
        return _chat_success_response(result)
    except Exception as error:
        print(f"Error handling chat request: {error}")
        return _chat_error_response(error)


@app.get("/analytics")
async def get_analytics():
    """
    Description: Returns basic analytics stats and the most recent queries.
    Inputs: none. Reads global ANALYTICS_RECENT_LIMIT.
    Outputs: returns a dict.
    Dependencies: calls query_logger.get_stats(), get_recent_queries().
    Utilities: registered as the GET /analytics route.
    """
    stats = query_logger.get_stats()
    recent = query_logger.get_recent_queries(limit=ANALYTICS_RECENT_LIMIT)
    return {"status": STATUS_SUCCESS, "stats": stats, "recent_queries": recent}