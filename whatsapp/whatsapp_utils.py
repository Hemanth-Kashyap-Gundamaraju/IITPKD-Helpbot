import hashlib
import hmac
import re
from typing import List

import config


def build_whatsapp_send_url(phone_number_id: str) -> str:
    return f"{config.WHATSAPP_GRAPH_BASE_URL}/{config.WHATSAPP_GRAPH_API_VERSION}/{phone_number_id}/messages"


def build_whatsapp_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def build_whatsapp_payload(to: str, text: str) -> dict:
    return {
        "messaging_product": "whatsapp",
        "to": to,
        "type": config.WHATSAPP_MESSAGE_TYPE,
        "text": {"body": text},
    }


def format_for_whatsapp(text: str) -> str:
    """Adapts standard Markdown output to WhatsApp formatting conventions."""
    formatted = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    formatted = re.sub(r"^#{1,6}\s+(.+)$", r"*\1*", formatted, flags=re.MULTILINE)
    formatted = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", formatted)
    return formatted.strip()


def split_whatsapp_message(text: str, max_length: int = 3800) -> List[str]:
    """Splits responses exceeding WhatsApp's 4096-character limit cleanly at line boundaries."""
    if len(text) <= max_length:
        return [text]

    chunks: List[str] = []
    remaining = text.strip()
    while len(remaining) > max_length:
        split_at = remaining.rfind("\n", 0, max_length)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at <= 0:
            split_at = max_length
        chunks.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def verify_webhook_signature(raw_body: bytes, signature_header: str, app_secret: str) -> bool:
    """Validates Meta X-Hub-Signature-256 HMAC header against app secret."""
    if not app_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected_sig = "sha256=" + hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_sig, signature_header)
