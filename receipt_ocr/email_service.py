"""
email_service.py — Brevo (formerly Sendinblue) transactional email for SmartBiz AI.
Used to notify vendors of purchase orders when a PO is advanced to SENT.

API docs: https://developers.brevo.com/reference/sendtransacemail

SETUP (one-time):
  1. Create account at app.brevo.com
  2. Settings → SMTP & API → API Keys → Generate a new API key → copy it
  3. Add BREVO_API_KEY to receipt_ocr/.env
  4. Add BREVO_SENDER_EMAIL to .env (must be a verified sender in Brevo)
  5. Restart uvicorn

Design: send_po_email() NEVER raises — it returns a result dict so the caller can
persist success/failure on the PO and continue. Mirrors the retired whatsapp_service
contract so scm_service only had to swap the import.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
_BREVO_API_KEY: str = os.environ.get("BREVO_API_KEY", "").strip()
_BREVO_SENDER_EMAIL: str = os.environ.get("BREVO_SENDER_EMAIL", "").strip()
_BREVO_SENDER_NAME: str = os.environ.get("BUSINESS_NAME", "SmartBiz AI").strip() or "SmartBiz AI"
_BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"
_TIMEOUT = 10.0

# Placeholder value shipped in .env — treat as "not configured".
_PLACEHOLDER_KEYS = {"", "your_brevo_api_key_here"}


def is_configured() -> bool:
    """True when a real Brevo API key AND a sender email are set."""
    return bool(
        _BREVO_API_KEY
        and _BREVO_API_KEY not in _PLACEHOLDER_KEYS
        and _BREVO_SENDER_EMAIL
        and "@" in _BREVO_SENDER_EMAIL
    )


def send_po_email(
    vendor_email: str,
    vendor_name: str,
    item_name: str,
    item_sku: str,
    quantity_ordered: int,
    unit: str = "pcs",
    expected_delivery: Optional[date] = None,
    notes: Optional[str] = None,
    po_id: Optional[int] = None,
) -> dict:
    """
    Send a purchase-order email to a vendor via the Brevo API.

    Returns {"success": True, "message_id": "..."} on success,
            {"success": False, "error": "..."} on any failure.
    Never raises — the caller records the result and continues.
    """
    if not is_configured():
        logger.warning(
            "email_service: BREVO not configured — skipping email to %s. "
            "Add BREVO_API_KEY + BREVO_SENDER_EMAIL to .env to enable.", vendor_name
        )
        return {
            "success": False,
            "error": (
                "Email not configured. Add BREVO_API_KEY and BREVO_SENDER_EMAIL "
                "to the .env file."
            ),
        }

    if not vendor_email or "@" not in vendor_email:
        return {"success": False, "error": f"Invalid vendor email: {vendor_email!r}"}

    delivery_str = (
        expected_delivery.strftime("%d %B %Y")
        if isinstance(expected_delivery, date)
        else "as soon as possible"
    )

    po_ref = f"PO#{po_id}" if po_id else "Purchase Order"
    subject = f"{po_ref} — {item_name} × {quantity_ordered} {unit} | {_BREVO_SENDER_NAME}"

    notes_row = (
        "<tr style='background:#f4f3ff;'>"
        "<td style='padding:12px 16px;font-weight:bold;color:#534AB7;"
        "border-left:4px solid #534AB7;'>Notes</td>"
        f"<td style='padding:12px 16px;color:#555;'>{notes}</td></tr>"
        if notes else ""
    )

    html_body = f"""
    <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;
                background: #f9f9f9; border-radius: 8px; overflow: hidden;">
      <div style="background: #534AB7; padding: 24px 32px;">
        <h1 style="color: white; margin: 0; font-size: 22px;">
          Purchase Order — {_BREVO_SENDER_NAME}
        </h1>
        <p style="color: rgba(255,255,255,0.8); margin: 6px 0 0; font-size: 14px;">
          {po_ref}
        </p>
      </div>
      <div style="padding: 32px; background: white;">
        <p style="color: #333; font-size: 16px; margin: 0 0 24px;">
          Dear <strong>{vendor_name}</strong>,
        </p>
        <p style="color: #555; margin: 0 0 24px;">
          Please process the following purchase order at your earliest convenience:
        </p>
        <table style="width: 100%; border-collapse: collapse; margin-bottom: 24px;">
          <tr style="background: #f4f3ff;">
            <td style="padding: 12px 16px; font-weight: bold; color: #534AB7;
                       border-left: 4px solid #534AB7; width: 40%;">Item Name</td>
            <td style="padding: 12px 16px; color: #333;">{item_name}</td>
          </tr>
          <tr>
            <td style="padding: 12px 16px; font-weight: bold; color: #555;
                       background: #fafafa;">SKU / Code</td>
            <td style="padding: 12px 16px; color: #333; font-family: monospace;">
              {item_sku or "—"}
            </td>
          </tr>
          <tr style="background: #f4f3ff;">
            <td style="padding: 12px 16px; font-weight: bold; color: #534AB7;
                       border-left: 4px solid #534AB7;">Quantity Required</td>
            <td style="padding: 12px 16px; color: #333; font-size: 18px;
                       font-weight: bold;">
              {quantity_ordered} {unit}
            </td>
          </tr>
          <tr>
            <td style="padding: 12px 16px; font-weight: bold; color: #555;
                       background: #fafafa;">Delivery Required By</td>
            <td style="padding: 12px 16px; color: #E05B5B; font-weight: bold;">
              {delivery_str}
            </td>
          </tr>
          {notes_row}
        </table>
        <div style="background: #f0eefd; border-radius: 6px; padding: 16px;
                    border-left: 4px solid #534AB7; margin-bottom: 24px;">
          <p style="margin: 0; color: #534AB7; font-weight: bold;">⚡ Action Required</p>
          <p style="margin: 6px 0 0; color: #555; font-size: 14px;">
            Please confirm receipt of this order by replying to this email,
            and let us know your estimated delivery date.
          </p>
        </div>
        <p style="color: #555; font-size: 14px;">Thank you for your continued partnership.</p>
        <p style="color: #333; font-weight: bold; margin-top: 4px;">{_BREVO_SENDER_NAME}</p>
      </div>
      <div style="padding: 16px 32px; background: #f4f4f4; text-align: center;">
        <p style="color: #999; font-size: 12px; margin: 0;">
          This is an automated purchase order from {_BREVO_SENDER_NAME} ERP System.
        </p>
      </div>
    </div>
    """

    text_body = (
        f"Purchase Order — {_BREVO_SENDER_NAME}\n"
        f"{po_ref}\n\n"
        f"Dear {vendor_name},\n\n"
        f"Item: {item_name}\n"
        f"SKU: {item_sku or '—'}\n"
        f"Quantity: {quantity_ordered} {unit}\n"
        f"Deliver by: {delivery_str}\n"
        + (f"Notes: {notes}\n" if notes else "")
        + "\nPlease confirm receipt and delivery timeline.\n\n"
        f"Thank you,\n{_BREVO_SENDER_NAME}"
    )

    payload = {
        "sender": {"name": _BREVO_SENDER_NAME, "email": _BREVO_SENDER_EMAIL},
        "to": [{"email": vendor_email, "name": vendor_name}],
        "subject": subject,
        "htmlContent": html_body,
        "textContent": text_body,
    }
    headers = {
        "api-key": _BREVO_API_KEY,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    try:
        resp = httpx.post(_BREVO_API_URL, json=payload, headers=headers, timeout=_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        message_id = data.get("messageId", "")
        logger.info(
            "email_service: ✓ PO email sent — vendor='%s' email=%s item='%s' qty=%d messageId=%s",
            vendor_name, vendor_email, item_name, quantity_ordered, message_id,
        )
        return {"success": True, "message_id": message_id}

    except httpx.HTTPStatusError as exc:
        try:
            err = exc.response.json().get("message", exc.response.text)
        except Exception:
            err = exc.response.text
        logger.error(
            "email_service: HTTP %d sending to %s — %s",
            exc.response.status_code, vendor_email, err,
        )
        return {"success": False, "error": f"HTTP {exc.response.status_code}: {err}"}

    except httpx.TimeoutException:
        logger.error("email_service: request timed out after %.1fs", _TIMEOUT)
        return {"success": False, "error": f"Brevo API timed out after {_TIMEOUT}s"}

    except Exception as exc:  # noqa: BLE001
        logger.error("email_service: unexpected error — %s", exc, exc_info=True)
        return {"success": False, "error": str(exc)}


def send_test_email(to_email: str, to_name: str = "Test") -> dict:
    """Send a sample email to verify the Brevo integration end-to-end."""
    return send_po_email(
        vendor_email=to_email,
        vendor_name=to_name,
        item_name="Test Item",
        item_sku="TEST-001",
        quantity_ordered=1,
        unit="pcs",
        expected_delivery=None,
        notes="This is a test email from SmartBiz AI to verify email integration. You can ignore it.",
        po_id=0,
    )
