from typing import List, Optional, Tuple
import httpx

from .whatsapp_utils import (
    build_whatsapp_headers,
    build_whatsapp_payload,
    build_whatsapp_send_url,
    format_for_whatsapp,
    split_whatsapp_message,
)


class WhatsAppSender:
    """Sends formatted text messages via Meta WhatsApp Cloud API with safe chunking."""

    def __init__(self, token: Optional[str], phone_number_id: Optional[str]):
        self.token = token
        self.phone_number_id = phone_number_id

    @property
    def is_configured(self) -> bool:
        return bool(self.token and self.phone_number_id)

    async def send_text(self, to: str, text: str) -> Optional[httpx.Response]:
        if not self.is_configured:
            print("[WARN] WhatsApp credentials not configured; skipped outbound message.")
            return None

        url = build_whatsapp_send_url(self.phone_number_id)
        headers = build_whatsapp_headers(self.token)
        chunks: List[str] = split_whatsapp_message(format_for_whatsapp(text))

        last_res = None
        async with httpx.AsyncClient(timeout=15.0) as client:
            for chunk in chunks:
                payload = build_whatsapp_payload(to, chunk)
                last_res = await client.post(url, json=payload, headers=headers)
        return last_res


def extract_incoming_text_message(payload: dict) -> Optional[Tuple[str, str]]:
    """Extracts text body and sender phone number from webhook payload."""
    try:
        message_value = payload["entry"][0]["changes"][0]["value"]
        if "messages" not in message_value:
            return None

        message_body = message_value["messages"][0]["text"]["body"]
        sender_phone = message_value["messages"][0]["from"]
        return message_body, sender_phone
    except (KeyError, IndexError, TypeError):
        return None
