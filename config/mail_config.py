"""Email delivery configuration.

The centralized sender is configured entirely from environment variables. Three
transports are supported:

* ``smtp``    — any SMTP server (Gmail app password, Postmark, SES, Mailgun, ...)
* ``resend``  — Resend's HTTPS API (best choice for production deliverability)
* ``console`` — logs the email to the server console instead of sending it.
                This is the default when no credentials are configured, so
                local development never fails and never sends real mail.

Set ``EMAIL_PROVIDER`` to pin a transport. When it is unset the provider is
inferred from whichever credentials are present:

    RESEND_API_KEY -> resend
    SMTP_HOST      -> smtp
    otherwise      -> console
"""

import os
from dataclasses import dataclass

DEFAULT_FRONTEND_URL = "https://xplora-travel-agent.vercel.app"
_VALID_PROVIDERS = {"smtp", "resend", "console"}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _flag(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def resolve_provider() -> str:
    explicit = _env("EMAIL_PROVIDER").lower()
    if explicit in _VALID_PROVIDERS:
        return explicit
    if _env("RESEND_API_KEY"):
        return "resend"
    if _env("SMTP_HOST"):
        return "smtp"
    return "console"


@dataclass(frozen=True)
class MailConfig:
    provider: str
    from_email: str
    from_name: str
    frontend_url: str
    app_name: str

    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str
    smtp_use_tls: bool
    smtp_use_ssl: bool

    resend_api_key: str

    @property
    def can_send(self) -> bool:
        """Whether the selected transport has the credentials it needs."""
        if self.provider == "resend":
            return bool(self.resend_api_key and self.from_email)
        if self.provider == "smtp":
            return bool(self.smtp_host and self.from_email)
        return True


def get_mail_config() -> MailConfig:
    provider = resolve_provider()

    smtp_use_ssl = _flag("SMTP_USE_SSL", False)
    smtp_port = _int_env("SMTP_PORT", 465 if smtp_use_ssl else 587)
    # Infer implicit TLS from the port when the explicit flag is absent.
    smtp_use_ssl = _flag("SMTP_USE_SSL", smtp_port == 465)
    smtp_use_tls = _flag("SMTP_USE_TLS", not smtp_use_ssl)

    from_email = _env("MAIL_FROM") or _env("SMTP_USER") or "no-reply@xplora.local"

    return MailConfig(
        provider=provider,
        from_email=from_email,
        from_name=_env("MAIL_FROM_NAME", "XPLORA Travel"),
        frontend_url=(_env("FRONTEND_URL") or DEFAULT_FRONTEND_URL).rstrip("/"),
        app_name=_env("APP_DISPLAY_NAME", "XPLORA"),
        smtp_host=_env("SMTP_HOST"),
        smtp_port=smtp_port,
        smtp_user=_env("SMTP_USER"),
        # Passwords are read raw (no strip) so leading/trailing spaces survive.
        smtp_password=os.getenv("SMTP_PASSWORD", ""),
        smtp_use_tls=smtp_use_tls,
        smtp_use_ssl=smtp_use_ssl,
        resend_api_key=_env("RESEND_API_KEY"),
    )
