import json
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from backend.chain_builder import get_corpus_size
from backend.pipeline import HelpbotPipeline
from backend.utils.analytics import get_query_logger
from backend.utils.cache_utils import get_response_cache
from backend.utils.rate_limiter import SlidingWindowRateLimiter
from whatsapp.whatsapp_sender import WhatsAppSender, extract_incoming_text_message
from whatsapp.whatsapp_utils import verify_webhook_signature

# ---------------------------------------------------------------------------
# GLOBAL SETTINGS
# ---------------------------------------------------------------------------
FRONTEND_FOLDER = config.PROJECT_ROOT / "frontend"
FRONTEND_INDEX = FRONTEND_FOLDER / "index.html"
STATIC_URL_PATH = "/static"
STATIC_ROUTE_NAME = "static"

app = FastAPI(title="IITPKD Helpbot API", version="1.0.0")



(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
def _mount_static_files(app_instance):
    """
    Description: Lets the browser download the css and js files from the
        frontend folder at /static/... (skipped if the folder is missing).
    Inputs: app_instance (the FastAPI app). Reads globals FRONTEND_FOLDER,
        STATIC_URL_PATH, STATIC_ROUTE_NAME.
    Outputs: no return value.
    Dependencies: uses fastapi.staticfiles.StaticFiles.
    Utilities: called once when asgi.py loads.
    """
    if FRONTEND_FOLDER.exists():
        app_instance.mount(
            STATIC_URL_PATH,
            StaticFiles(directory=FRONTEND_FOLDER),
            name=STATIC_ROUTE_NAME,
        )

_mount_static_files(app)

_pipeline: Optional[HelpbotPipeline] = None
_pipeline_lock = threading.Lock()

rate_limiter = SlidingWindowRateLimiter(
    max_requests=config.RATE_LIMIT_MAX_REQUESTS,
    window_seconds=config.RATE_LIMIT_WINDOW_SECONDS,
)
whatsapp_sender = WhatsAppSender(config.WHATSAPP_TOKEN, config.WHATSAPP_PHONE_NUMBER_ID)


def get_pipeline() -> HelpbotPipeline:
    """Lazily initializes the shared HelpbotPipeline so module import stays network-free."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = HelpbotPipeline()
    return _pipeline


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "web_default"
    force_web: bool = False


class FeedbackRequest(BaseModel):
    query_id: Optional[int] = None
    rating: int
    comment: str = ""
    platform: str = "web"


class SessionClearRequest(BaseModel):
    session_id: str = "web_default"


@app.get("/")
async def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return JSONResponse({"status": "ok", "message": "IITPKD Helpbot API running"})


@app.get("/health")
async def health_check():
    cache_stats = _pipeline.cache.stats() if _pipeline else get_response_cache().stats()
    return {
        "status": "ok",
        "llm_model": config.LLM_MODEL_NAME,
        "corpus_chunks": get_corpus_size(),
        "cache": cache_stats,
        "whatsapp_configured": whatsapp_sender.is_configured,
    }


@app.get("/webhook")
async def verify_webhook(request: Request):
    """Handles Meta's WhatsApp webhook verification handshake."""
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")

    if mode == "subscribe" and config.WHATSAPP_VERIFY_TOKEN and token == config.WHATSAPP_VERIFY_TOKEN:
        return PlainTextResponse(challenge or "", status_code=200)
    return PlainTextResponse("Verification failed", status_code=403)


@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    """Handles incoming WhatsApp messages with signature verification, rate limiting, and HelpbotPipeline."""
    raw_body = await request.body()
    sig_header = request.headers.get("X-Hub-Signature-256", "")
    if not verify_webhook_signature(raw_body, sig_header, config.WHATSAPP_APP_SECRET):
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    try:
        body = json.loads(raw_body.decode("utf-8"))
        incoming = extract_incoming_text_message(body)
        if incoming is None:
            return {"status": "success"}

        message_body, sender_phone = incoming
        allowed, _, retry_after = rate_limiter.check(f"wa:{sender_phone}")
        if not allowed:
            await whatsapp_sender.send_text(
                sender_phone,
                f"Rate limit reached. Please try again in {retry_after} seconds.",
            )
            return {"status": "rate_limited"}

        pipe = get_pipeline()
        result = await pipe.arun(
            message_body,
            session_id=f"wa:{sender_phone}",
            platform="whatsapp",
        )
        reply_text = result["answer"]
        if result["sources"]:
            reply_text += "\n\nSources:\n" + "\n".join(result["sources"][:3])
        await whatsapp_sender.send_text(sender_phone, reply_text)
        return {"status": "success", "cached": result["cached"]}
    except Exception as e:
        print(f"[ERROR] Webhook processing failed: {e}")
        return {"status": "ignored"}


@app.post("/chat")
async def chat_endpoint(payload: ChatRequest, request: Request):
    """Processes web/API chat queries through HelpbotPipeline with session memory and rate limiting."""
    msg = payload.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    client_host = request.client.host if request.client else "unknown"
    session_id = payload.session_id or "web_default"
    rate_key = f"web:{payload.session_id or client_host}"
    allowed, remaining, retry_after = rate_limiter.check(rate_key)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry in {retry_after}s.",
        )

    try:
        pipe = get_pipeline()
        result = await pipe.arun(
            msg,
            session_id=session_id,
            platform="web",
            force_web=payload.force_web,
        )
        return {
            "status": "success",
            "remaining_quota": remaining,
            **result,
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(e)},
        )


@app.post("/feedback")
async def submit_feedback(payload: FeedbackRequest):
    logger = _pipeline.logger if _pipeline else get_query_logger()
    logger.log_feedback(
        query_id=payload.query_id,
        rating=payload.rating,
        comment=payload.comment,
        platform=payload.platform,
    )
    return {"status": "success"}


@app.post("/session/clear")
async def clear_session(payload: SessionClearRequest):
    if _pipeline is not None:
        _pipeline.memory.clear_session(payload.session_id)
    return {"status": "success"}


@app.post("/cache/clear")
async def clear_cache():
    cache = _pipeline.cache if _pipeline else get_response_cache()
    cache.clear()
    return {"status": "success"}


@app.get("/analytics")
async def get_analytics():
    logger = _pipeline.logger if _pipeline else get_query_logger()
    cache = _pipeline.cache if _pipeline else get_response_cache()
    return {
        "status": "success",
        "stats": logger.get_stats(),
        "cache_stats": cache.stats(),
        "corpus_chunks": get_corpus_size(),
        "recent_queries": logger.get_recent_queries(limit=15),
    }
