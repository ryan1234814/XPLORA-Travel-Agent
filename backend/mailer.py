"""Itinerary-ready email notifications.

A single centralized sender (``MAIL_FROM``) emails the traveller whenever a new
itinerary is saved for their account. Callable from a FastAPI ``BackgroundTasks``
queue: it never raises, never blocks the HTTP response and never fails itinerary
generation.

Transports: SMTP, Resend, or a console logger used automatically when no
credentials are configured (see ``config/mail_config.py``).
"""

import html
import json
import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr
from typing import Any, Dict, List, Optional, Tuple

import requests

from config.mail_config import MailConfig, get_mail_config
from db.database import (
    create_email_notification,
    mark_email_failed,
    mark_email_sent,
)

RESEND_ENDPOINT = "https://api.resend.com/emails"


def _is_production() -> bool:
    env = (os.getenv("ENVIRONMENT") or os.getenv("NODE_ENV") or "").strip().lower()
    if env in ("production", "prod"):
        return True
    # Render sets RENDER=true on deployed services; treat any non-local deploy
    # as production even when ENVIRONMENT was never configured.
    if (os.getenv("RENDER") or "").strip().lower() == "true":
        return True
    return bool(os.getenv("RENDER_SERVICE_ID") or os.getenv("VERCEL"))


# ───────────────────────────── content helpers ─────────────────────────────

def _clean_text(value: Any, limit: int = 600) -> str:
    text = " ".join(str(value).split())
    if len(text) > limit:
        text = text[: max(limit - 1, 0)].rstrip() + "…"
    return text


def _planner_payload(itinerary_data: Any) -> Dict[str, Any]:
    """Return the itinerary_planner dict from the stored agent_outputs map."""
    if not isinstance(itinerary_data, dict):
        return {}
    planner = itinerary_data.get("itinerary_planner")
    if isinstance(planner, str):
        try:
            planner = json.loads(planner)
        except (ValueError, TypeError):
            return {}
    return planner if isinstance(planner, dict) else {}


def _extract_overview(payload: Dict[str, Any]) -> str:
    overview = payload.get("overview")
    return _clean_text(overview, 600) if isinstance(overview, str) else ""


def _extract_highlights(payload: Dict[str, Any], limit: int = 3) -> List[str]:
    days = payload.get("days")
    if not isinstance(days, list):
        return []
    highlights: List[str] = []
    for day in days:
        if not isinstance(day, dict):
            continue
        activities = day.get("activities")
        if not isinstance(activities, list):
            continue
        for activity in activities:
            if not isinstance(activity, dict):
                continue
            title = activity.get("title") or activity.get("place_name")
            if title and str(title).strip():
                highlights.append(_clean_text(title, 120))
            if len(highlights) >= limit:
                return highlights
    return highlights


def _summary_rows(summary: Dict[str, Any]) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []

    def add(label: str, value: Any) -> None:
        if value is None:
            return
        text = str(value).strip()
        if text:
            rows.append((label, text))

    add("From", summary.get("origin"))
    add("Travel dates", summary.get("travel_dates"))

    duration = summary.get("duration")
    if duration:
        try:
            days = int(duration)
            add("Duration", f"{days} day{'s' if days != 1 else ''}")
        except (TypeError, ValueError):
            add("Duration", duration)

    add("Budget", summary.get("budget"))

    group_type = summary.get("group_type")
    group_size = summary.get("group_size")
    if group_type or group_size:
        parts = []
        if group_size:
            parts.append(str(group_size))
        if group_type:
            parts.append(str(group_type))
        add("Travellers", " · ".join(parts))

    interests = summary.get("interests")
    if isinstance(interests, list) and interests:
        add("Interests", ", ".join(str(item) for item in interests))

    return rows


def build_itinerary_email(
    user_name: Optional[str],
    itinerary_id: int,
    summary: Dict[str, Any],
    config: Optional[MailConfig] = None,
) -> Tuple[str, str, str]:
    """Return ``(subject, text_body, html_body)`` for one itinerary."""
    cfg = config or get_mail_config()
    summary = summary or {}

    destination = _clean_text(summary.get("destination") or "your trip", 120)
    name = _clean_text(user_name or "traveller", 80)

    payload = _planner_payload(summary.get("itinerary_data"))
    overview = _extract_overview(payload)
    highlights = _extract_highlights(payload)
    rows = _summary_rows(summary)

    dashboard_url = f"{cfg.frontend_url}/dashboard"
    subject = f"Your {cfg.app_name} itinerary to {destination} is ready"

    # ── plain-text fallback ──
    text_lines = [
        f"Hi {name},",
        "",
        f"Your {cfg.app_name} itinerary to {destination} is ready.",
        "",
    ]
    for label, value in rows:
        text_lines.append(f"{label}: {value}")
    if overview:
        text_lines.extend(["", overview])
    if highlights:
        text_lines.append("")
        text_lines.append("Highlights:")
        text_lines.extend(f"- {item}" for item in highlights)
    text_lines.extend(
        [
            "",
            f"View your itinerary: {dashboard_url}",
            "",
            f"— {cfg.app_name}",
        ]
    )
    text_body = "\n".join(text_lines)

    # ── HTML body (escaped up front, inline styles for email clients) ──
    safe_app = html.escape(cfg.app_name)
    safe_name = html.escape(name)
    safe_destination = html.escape(destination)
    safe_dashboard_url = html.escape(dashboard_url, quote=True)

    rows_html = "".join(
        '<tr>'
        f'<td style="padding:6px 0;color:#64748b;font-size:13px;">{html.escape(label)}</td>'
        f'<td style="padding:6px 0;color:#0f172a;font-size:13px;font-weight:600;'
        f'text-align:right;">{html.escape(value)}</td>'
        "</tr>"
        for label, value in rows
    )
    if rows_html:
        summary_block = (
            '<tr><td style="padding:22px 30px 0 30px;">'
            '<table role="presentation" width="100%" cellpadding="0" cellspacing="0">'
            f"{rows_html}</table></td></tr>"
        )
    else:
        summary_block = ""

    if overview:
        overview_block = (
            '<tr><td style="padding:22px 30px 0 30px;">'
            '<p style="margin:0;color:#334155;font-size:14px;line-height:1.65;">'
            f"{html.escape(overview)}</p></td></tr>"
        )
    else:
        overview_block = ""

    if highlights:
        items_html = "".join(
            '<li style="margin:0 0 6px 0;color:#334155;font-size:13.5px;line-height:1.55;">'
            f"{html.escape(item)}</li>"
            for item in highlights
        )
        highlights_block = (
            '<tr><td style="padding:22px 30px 0 30px;">'
            '<p style="margin:0 0 8px 0;color:#0f172a;font-size:13px;font-weight:700;">'
            "A few highlights</p>"
            f'<ul style="margin:0;padding-left:18px;">{items_html}</ul></td></tr>'
        )
    else:
        highlights_block = ""

    html_body = (
        '<!DOCTYPE html><html><body style="margin:0;padding:0;background:#f1f5f9;'
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;\">"
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="background:#f1f5f9;padding:28px 12px;"><tr><td align="center">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="max-width:600px;background:#ffffff;border-radius:16px;overflow:hidden;'
        'border:1px solid #e2e8f0;">'
        '<tr><td style="background:#0f172a;padding:22px 30px;">'
        f'<span style="color:#ffffff;font-size:18px;font-weight:700;'
        f'letter-spacing:0.14em;">{safe_app}</span></td></tr>'
        '<tr><td style="padding:32px 30px 6px 30px;">'
        '<p style="margin:0 0 8px 0;color:#0284c7;font-size:11px;letter-spacing:0.14em;'
        'text-transform:uppercase;font-weight:700;">Itinerary ready</p>'
        '<h1 style="margin:0 0 14px 0;color:#0f172a;font-size:24px;line-height:1.25;">'
        f"Hi {safe_name}, your trip to {safe_destination} is ready</h1>"
        '<p style="margin:0;color:#475569;font-size:14px;line-height:1.6;">'
        "Our travel agents have finished planning your journey. Here is a quick "
        "snapshot — open your dashboard to explore the full day-by-day itinerary."
        "</p></td></tr>"
        f"{summary_block}{overview_block}{highlights_block}"
        '<tr><td style="padding:26px 30px 34px 30px;">'
        f'<a href="{safe_dashboard_url}" style="display:inline-block;background:#0284c7;'
        'color:#ffffff;text-decoration:none;font-size:14px;font-weight:600;'
        'padding:12px 22px;border-radius:10px;">View your itinerary</a></td></tr>'
        '<tr><td style="padding:18px 30px;background:#f8fafc;border-top:1px solid #e2e8f0;">'
        '<p style="margin:0;color:#94a3b8;font-size:11px;line-height:1.6;">'
        f"You received this email because an itinerary was generated on {safe_app} "
        "for this address. If this wasn't you, you can ignore this message."
        "</p></td></tr></table></td></tr></table></body></html>"
    )

    return subject, text_body, html_body


# ───────────────────────────── transports ─────────────────────────────

def _build_message(
    cfg: MailConfig, to_email: str, subject: str, text_body: str, html_body: str
) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = formataddr((cfg.from_name, cfg.from_email))
    message["To"] = to_email
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")
    return message


def _send_via_smtp(
    cfg: MailConfig, to_email: str, subject: str, text_body: str, html_body: str
) -> None:
    if not cfg.smtp_host:
        raise RuntimeError("SMTP_HOST is not configured")

    message = _build_message(cfg, to_email, subject, text_body, html_body)
    context = ssl.create_default_context()

    if cfg.smtp_use_ssl:
        server: smtplib.SMTP = smtplib.SMTP_SSL(
            cfg.smtp_host, cfg.smtp_port, timeout=20, context=context
        )
    else:
        server = smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=20)

    try:
        if not cfg.smtp_use_ssl:
            server.ehlo()
            if cfg.smtp_use_tls:
                server.starttls(context=context)
                server.ehlo()
        if cfg.smtp_user:
            server.login(cfg.smtp_user, cfg.smtp_password)
        server.send_message(message)
    finally:
        try:
            server.quit()
        except Exception:
            try:
                server.close()
            except Exception:
                pass


def _send_via_resend(
    cfg: MailConfig, to_email: str, subject: str, text_body: str, html_body: str
) -> None:
    if not cfg.resend_api_key:
        raise RuntimeError("RESEND_API_KEY is not configured")

    response = requests.post(
        RESEND_ENDPOINT,
        headers={
            "Authorization": f"Bearer {cfg.resend_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "from": formataddr((cfg.from_name, cfg.from_email)),
            "to": [to_email],
            "subject": subject,
            "text": text_body,
            "html": html_body,
        },
        timeout=20,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Resend API error {response.status_code}: {response.text[:300]}"
        )


def _send_via_console(cfg: MailConfig, to_email: str, subject: str) -> None:
    print(
        f"[mail:console] EMAIL_PROVIDER not configured — would send "
        f"'{subject}' to {to_email} from {cfg.from_email}. "
        "Set EMAIL_PROVIDER + credentials to deliver for real."
    )


def _send_via_console_with_body(cfg: MailConfig, to_email: str, subject: str, text_body: str) -> None:
    """Console transport for OTPs: logs the message so local development works."""
    print(
        f"[mail:console] to={to_email} subject={subject!r} from={cfg.from_email}\n{text_body}"
    )


def _dispatch(
    cfg: MailConfig, to_email: str, subject: str, text_body: str, html_body: str
) -> None:
    if cfg.provider == "resend":
        _send_via_resend(cfg, to_email, subject, text_body, html_body)
    elif cfg.provider == "smtp":
        _send_via_smtp(cfg, to_email, subject, text_body, html_body)
    else:
        _send_via_console(cfg, to_email, subject)


# ───────────────────────────── entry point ─────────────────────────────

def send_itinerary_email(
    to_email: str,
    user_name: Optional[str],
    itinerary_id: int,
    summary: Optional[Dict[str, Any]] = None,
) -> bool:
    """Email the traveller that their itinerary is ready.

    Safe to use as a FastAPI background task: never raises. Returns True when
    the message was accepted by the provider (or logged in console mode).
    """
    summary = summary or {}
    to_email = (to_email or "").strip()

    if not itinerary_id:
        print("[mail] skipping notification: missing itinerary id")
        return False
    if not to_email or "@" not in to_email:
        print(f"[mail] skipping itinerary {itinerary_id}: invalid recipient address")
        return False

    try:
        cfg = get_mail_config()
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[mail] configuration error: {exc}")
        return False

    try:
        subject, text_body, html_body = build_itinerary_email(
            user_name, itinerary_id, summary, cfg
        )
    except Exception as exc:
        print(f"[mail] template error for itinerary {itinerary_id}: {exc}")
        return False

    # Console mode: log only, no database row (nothing was actually delivered).
    if cfg.provider == "console":
        _send_via_console(cfg, to_email, subject)
        return True

    notification = None
    try:
        notification = create_email_notification(
            itinerary_id, summary.get("user_id"), to_email, cfg.provider
        )
    except Exception as exc:
        print(f"[mail] could not record notification for itinerary {itinerary_id}: {exc}")

    if notification and notification.get("status") == "sent":
        print(
            f"[mail] itinerary {itinerary_id} already emailed to {to_email}; "
            "skipping duplicate"
        )
        return True

    notification_id = notification.get("id") if notification else None

    try:
        _dispatch(cfg, to_email, subject, text_body, html_body)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"[mail] failed to email itinerary {itinerary_id} to {to_email}: {error}")
        if notification_id:
            try:
                mark_email_failed(notification_id, error)
            except Exception as db_exc:
                print(f"[mail] could not record failure: {db_exc}")
        return False

    if notification_id:
        try:
            mark_email_sent(notification_id, cfg.provider)
        except Exception as db_exc:
            print(f"[mail] could not record success: {db_exc}")

    print(f"[mail] itinerary {itinerary_id} emailed to {to_email} via {cfg.provider}")
    return True


# ───────────────────────── password reset OTP ─────────────────────────

def build_password_reset_email(
    user_name: Optional[str],
    otp: str,
    ttl_minutes: int,
    config: Optional[MailConfig] = None,
) -> Tuple[str, str, str]:
    """Return ``(subject, text_body, html_body)`` for a one-time reset code."""
    cfg = config or get_mail_config()
    name = _clean_text(user_name or "traveller", 80)
    safe_app = html.escape(cfg.app_name)
    safe_name = html.escape(name)
    subject = f"Your {cfg.app_name} password reset code"

    text_body = "\n".join(
        [
            f"Hi {name},",
            "",
            f"Use this code to reset your {cfg.app_name} password:",
            "",
            f"    {otp}",
            "",
            f"The code expires in {ttl_minutes} minutes and can only be used once.",
            "If you didn't ask to reset your password, you can ignore this email —",
            "your password will stay the same.",
            "",
            f"— {cfg.app_name}",
        ]
    )

    html_body = (
        '<!DOCTYPE html><html><body style="margin:0;padding:0;background:#f7f4ee;'
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;\">"
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="background:#f7f4ee;padding:28px 12px;"><tr><td align="center">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        'style="max-width:560px;background:#fdfbf7;border-radius:14px;overflow:hidden;'
        'border:1px solid #e1d8cb;">'
        '<tr><td style="padding:24px 30px 0 30px;">'
        f'<span style="color:#a8461f;font-size:13px;font-weight:600;letter-spacing:0.04em;">'
        f"{safe_app}</span></td></tr>"
        '<tr><td style="padding:18px 30px 0 30px;">'
        '<h1 style="margin:0 0 12px 0;color:#1f1b16;font-size:24px;line-height:1.25;font-weight:500;">'
        f"Hi {safe_name}, reset your password</h1>"
        '<p style="margin:0;color:#5e554a;font-size:14px;line-height:1.6;">'
        "Enter this code in XPLORA to choose a new password. It expires in "
        f"{ttl_minutes} minutes and can only be used once.</p></td></tr>"
        '<tr><td style="padding:24px 30px 0 30px;">'
        '<div style="background:#f7f4ee;border:1px solid #e1d8cb;border-radius:10px;'
        'padding:18px 20px;text-align:center;">'
        '<span style="font-family:\'IBM Plex Mono\',Menlo,Consolas,monospace;color:#1f1b16;'
        f'font-size:30px;font-weight:500;letter-spacing:0.22em;">{html.escape(otp)}</span>'
        "</div></td></tr>"
        '<tr><td style="padding:20px 30px 0 30px;">'
        '<p style="margin:0;color:#74695d;font-size:12.5px;line-height:1.6;">'
        "If you didn't ask to reset your password, you can ignore this email — your "
        "password will stay the same. Never share this code with anyone.</p></td></tr>"
        '<tr><td style="padding:22px 30px 26px 30px;">'
        '<p style="margin:0;color:#74695d;font-size:12px;line-height:1.6;">'
        f"— {safe_app}</p></td></tr>"
        "</table></td></tr></table></body></html>"
    )
    return subject, text_body, html_body


def send_password_reset_otp(
    to_email: str,
    user_name: Optional[str],
    otp: str,
) -> bool:
    """Send a 6-digit password reset code. Never raises; returns delivery success."""
    to_email = (to_email or "").strip()
    if not to_email or "@" not in to_email:
        return False
    try:
        cfg = get_mail_config()
        from backend.auth import RESET_OTP_TTL_MINUTES

        subject, text_body, html_body = build_password_reset_email(
            user_name, otp, RESET_OTP_TTL_MINUTES, cfg
        )
    except Exception as exc:
        print(f"[mail] could not prepare password reset email: {exc}")
        return False

    if cfg.provider == "console":
        # Console transport writes the code into the server log. In production
        # that would put live reset codes in Render's log stream, so fail closed
        # there instead of delivering them to nobody (and to log readers).
        if _is_production():
            print("[mail] refusing to send a password reset code via console "
                  "transport in production — configure EMAIL_PROVIDER + credentials.")
            return False
        _send_via_console_with_body(cfg, to_email, subject, text_body)
        return True

    try:
        _dispatch(cfg, to_email, subject, text_body, html_body)
    except Exception as exc:
        # Do not include the exception text: provider errors can echo the
        # request (and for SMTP, credentials).
        print(f"[mail] failed to send password reset email to {to_email}: "
              f"{type(exc).__name__}")
        return False

    print(f"[mail] password reset code sent to {to_email} via {cfg.provider}")
    return True
