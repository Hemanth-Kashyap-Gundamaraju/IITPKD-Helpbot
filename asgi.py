import json
import threading
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from backend.chain_builder import get_corpus_size
from backend.pipeline import HelpbotPipeline
from backend.utils.analytics import get_query_logger
from backend.utils.cache_utils import get_response_cache
from backend.utils.rate_limiter import SlidingWindowRateLimiter
from whatsapp.whatsapp_sender import WhatsAppSender, extract_incoming_text_message
from whatsapp.whatsapp_utils import verify_webhook_signature
import asyncio

from backend.utils.auth_utils import build_user_id, is_allowed_login
from backend.utils.google_login import verify_google_credential
from backend.utils.user_store import get_user_store
from backend.utils.moodle import (
    MoodleClient,
    MoodleServiceError,
    get_moodle_token_store,
)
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
    use_moodle: bool = False


class MoodleConnectRequest(BaseModel):
    token: str = Field(min_length=1, max_length=2000)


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
        moodle_context = ""
        moodle_sources = []
        user = _get_current_user(request)
        pipeline_session_id = session_id
        if user:
            pipeline_session_id = f"web:{user['user_id']}:{session_id}"
        if payload.use_moodle:
            if not user:
                raise HTTPException(status_code=401, detail="Sign in to use Moodle course materials.")
            if not _moodle_is_enabled():
                raise HTTPException(status_code=503, detail="Moodle integration is not configured.")
            linked = get_moodle_token_store().get(user["user_id"])
            if not linked:
                raise HTTPException(status_code=409, detail="Connect your Moodle account first.")
            moodle_context, moodle_sources = await asyncio.to_thread(
                MoodleClient().get_study_context, linked["token"], msg
            )
            if not moodle_context:
                moodle_context = "No matching materials were found in the linked Moodle courses."

        pipe = get_pipeline()
        result = await pipe.arun(
            msg,
            session_id=pipeline_session_id,
            platform="web",
            force_web=payload.force_web,
            additional_context=moodle_context,
            additional_sources=moodle_sources,
            use_personal_context=payload.use_moodle,
        )
        return {
            "status": "success",
            "remaining_quota": remaining,
            **result,
        }
    except HTTPException:
        raise
    except MoodleServiceError as error:
        raise HTTPException(status_code=502, detail=str(error))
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
# ---------------------------------------------------------------------------
# LOGIN SETTINGS
# ---------------------------------------------------------------------------
AUTH_STATUS_OK = "success"
AUTH_CLAIM_EMAIL = "email"
AUTH_CLAIM_NAME = "name"
AUTH_COOKIE_SAMESITE = "lax"
AUTH_COOKIE_PATH = "/"
AUTH_HTTP_BAD_PROOF = 401
AUTH_HTTP_REFUSED = 403
AUTH_HTTP_UNAVAILABLE = 503
LOGIN_NOT_SET_UP_TEXT = "Login is not set up on this server."
LOGIN_BAD_PROOF_TEXT = "Could not verify the Google login."
LOGIN_GOOGLE_DOWN_TEXT = "Could not reach Google. Please try again."
LOGIN_REFUSED_TEMPLATE = "Please sign in with your {domains} account."


class GoogleLoginRequest(BaseModel):
    """
    Description: The JSON body of /auth/google: the proof that the Google
        button gave to the browser.
    Inputs (constructor): credential (string).
    Utilities: used by auth_google().
    """
    credential: str


def _get_login_token(request):
    """
    Description: Reads the login ticket from the browser's cookie.
    Inputs: request (FastAPI Request). Reads global config.AUTH_COOKIE_NAME.
    Outputs: returns a string, or None if there is no cookie.
    Dependencies: none.
    Utilities: called by _get_current_user() and auth_logout().
    """
    return request.cookies.get(config.AUTH_COOKIE_NAME)


def _get_current_user(request):
    """
    Description: Finds who is logged in for this request.
    Inputs: request (FastAPI Request).
    Outputs: returns a user dict, or None for a guest.
    Dependencies: calls _get_login_token(), get_user_store().
    Utilities: called by auth_me().
    """
    return get_user_store().get_user_by_token(_get_login_token(request))


def _build_user_payload(user):
    """
    Description: Picks the user fields that are safe to send to the browser.
    Inputs: user (dict).
    Outputs: returns a dict with user_id, email and name.
    Dependencies: none.
    Utilities: called by auth_me() and auth_google().
    """
    return {"user_id": user["user_id"], "email": user["email"], "name": user["name"]}


def _build_refused_message():
    """
    Description: Builds the "wrong account" message from the allowed domains.
    Inputs: none. Reads global LOGIN_REFUSED_TEMPLATE, config.AUTH_ALLOWED_EMAIL_DOMAINS.
    Outputs: returns a string.
    Dependencies: none.
    Utilities: called by auth_google().
    """
    return LOGIN_REFUSED_TEMPLATE.format(domains=" or ".join(config.AUTH_ALLOWED_EMAIL_DOMAINS))


def _set_login_cookie(response, token):
    """
    Description: Puts the login ticket in the browser's cookie. JavaScript
        cannot read this cookie (httponly), which protects it.
    Inputs: response (a response object), token (string). Reads globals
        AUTH_COOKIE_SAMESITE, AUTH_COOKIE_PATH and the config.AUTH_* settings.
    Outputs: no return value.
    Dependencies: none.
    Utilities: called by auth_google().
    """
    response.set_cookie(
        key=config.AUTH_COOKIE_NAME,
        value=token,
        max_age=config.AUTH_TOKEN_TTL_SECONDS,
        httponly=True,
        secure=config.AUTH_COOKIE_SECURE,
        samesite=AUTH_COOKIE_SAMESITE,
        path=AUTH_COOKIE_PATH,
    )


def _clear_login_cookie(response):
    """
    Description: Removes the login cookie from the browser.
    Inputs: response (a response object). Reads global AUTH_COOKIE_PATH.
    Outputs: no return value.
    Dependencies: none.
    Utilities: called by auth_logout().
    """
    response.delete_cookie(key=config.AUTH_COOKIE_NAME, path=AUTH_COOKIE_PATH)


async def _verify_google_proof(credential):
    """
    Description: Checks the Google proof without blocking other requests.
        A bad proof gives 401. If Google cannot be reached it gives 503.
    Inputs: credential (string). Reads the LOGIN_* texts and AUTH_HTTP_* codes.
    Outputs: returns the claims (dict). Raises HTTPException on failure.
    Dependencies: calls verify_google_credential() in a thread.
    Utilities: called by auth_google().
    """
    try:
        return await asyncio.to_thread(verify_google_credential, credential)
    except ValueError as error:
        print(f"[WARN] Google proof rejected: {error}")
        raise HTTPException(status_code=AUTH_HTTP_BAD_PROOF, detail=LOGIN_BAD_PROOF_TEXT)
    except Exception as error:
        print(f"[WARN] Google verification failed: {error}")
        raise HTTPException(status_code=AUTH_HTTP_UNAVAILABLE, detail=LOGIN_GOOGLE_DOWN_TEXT)


def _save_logged_in_user(claims):
    """
    Description: Saves (or updates) the user who just logged in.
    Inputs: claims (dict). Reads globals AUTH_CLAIM_EMAIL, AUTH_CLAIM_NAME.
    Outputs: returns a user dict {user_id, email, name}.
    Dependencies: calls build_user_id(), get_user_store().
    Utilities: called by auth_google().
    """
    user = {
        "user_id": build_user_id(claims),
        "email": str(claims[AUTH_CLAIM_EMAIL]).strip().lower(),
        "name": claims.get(AUTH_CLAIM_NAME) or "",
    }
    get_user_store().save_user(user["user_id"], user["email"], user["name"])
    return user


@app.get("/auth/config")
async def auth_config():
    """Tells the browser if login is set up, and which client id the Google button must use."""
    return {"enabled": bool(config.GOOGLE_CLIENT_ID), "client_id": config.GOOGLE_CLIENT_ID}


@app.get("/auth/me")
async def auth_me(request: Request):
    """Tells the browser who is logged in ({"user": null} for a guest)."""
    user = _get_current_user(request)
    return {"user": _build_user_payload(user) if user else None}


@app.post("/auth/google")
async def auth_google(payload: GoogleLoginRequest):
    """Checks the Google proof, allows only the right email domains, and starts a login."""
    if not config.GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=AUTH_HTTP_UNAVAILABLE, detail=LOGIN_NOT_SET_UP_TEXT)

    claims = await _verify_google_proof(payload.credential)
    if not is_allowed_login(claims):
        raise HTTPException(status_code=AUTH_HTTP_REFUSED, detail=_build_refused_message())

    user = _save_logged_in_user(claims)
    token = get_user_store().create_login_token(user["user_id"])
    response = JSONResponse({"user": _build_user_payload(user)})
    _set_login_cookie(response, token)
    return response


@app.post("/auth/logout")
async def auth_logout(request: Request):
    """Ends the login: removes the ticket from the database and the cookie from the browser."""
    get_user_store().delete_token(_get_login_token(request))
    response = JSONResponse({"status": AUTH_STATUS_OK})
    _clear_login_cookie(response)
    return response


def _moodle_is_enabled():
    return bool(config.MOODLE_BASE_URL and config.MOODLE_TOKEN_ENCRYPTION_KEY)


@app.get("/moodle/status")
async def moodle_status(request: Request):
    user = _get_current_user(request)
    if not _moodle_is_enabled():
        return {"enabled": False, "connected": False}
    if not user:
        return {"enabled": True, "connected": False}
    linked = get_moodle_token_store().get(user["user_id"])
    return {
        "enabled": True,
        "connected": linked is not None,
        "username": linked["username"] if linked else None,
    }


@app.post("/moodle/connect")
async def moodle_connect(payload: MoodleConnectRequest, request: Request):
    user = _get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in before connecting Moodle.")
    if not _moodle_is_enabled():
        raise HTTPException(status_code=503, detail="Moodle integration is not configured.")
    token = payload.token.strip()
    if not token:
        raise HTTPException(status_code=422, detail="Enter a Moodle web-service token.")
    try:
        account = await asyncio.to_thread(MoodleClient().verify_token, token)
    except MoodleServiceError as error:
        raise HTTPException(status_code=502, detail=str(error))
    get_moodle_token_store().save(user["user_id"], token, account["username"])
    return {"connected": True, "username": account["username"]}


@app.post("/moodle/disconnect")
async def moodle_disconnect(request: Request):
    user = _get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in before disconnecting Moodle.")
    if _moodle_is_enabled():
        get_moodle_token_store().delete(user["user_id"])
    return {"connected": False}