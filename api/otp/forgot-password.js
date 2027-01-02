/**
 * Production password-reset request handler (Vercel Serverless Function).
 *
 * The Render backend runs with its mail transport set to "console", so on the
 * deployed site this route creates the OTP in Neon and delivers it through
 * Resend itself. The verification/update step stays on the Render backend
 * (`POST /api/auth/reset-password`), which reads the same
 * `password_reset_otps` table.
 *
 * Local development keeps using the backend's `/api/auth/forgot-password`
 * endpoint, which logs the code when EMAIL_PROVIDER=console.
 */
import crypto from 'node:crypto';
import bcrypt from 'bcryptjs';
import { Pool } from 'pg';

const RESEND_ENDPOINT = 'https://api.resend.com/emails';
const OTP_TTL_MINUTES = 10;
const REQUEST_COOLDOWN_SECONDS = 30;
// Shared (Postgres-backed) limits so they hold across serverless instances.
const WINDOW_SECONDS = 900;
const EMAIL_MAX_REQUESTS = 5;
const IP_MAX_REQUESTS = 20;

const RESET_SENT_MESSAGE =
  "If an account exists for that email, we've sent a 6-digit code. " +
  `It expires in ${OTP_TTL_MINUTES} minutes.`;

let pool;
let rateTableReady = false;

function clientIp(req) {
  // Vercel sets x-real-ip; x-forwarded-for is append-only so only the rightmost
  // entry is trustworthy, the leftmost can be spoofed by the caller.
  const real = String(req.headers?.['x-real-ip'] || '').trim();
  if (real) return real;
  const parts = String(req.headers?.['x-forwarded-for'] || '')
    .split(',')
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length) return parts[parts.length - 1];
  return req.socket?.remoteAddress || 'unknown';
}

async function ensureRateTable() {
  if (rateTableReady) return;
  await getPool().query(
    'CREATE TABLE IF NOT EXISTS rate_limit_hits (' +
      'id BIGSERIAL PRIMARY KEY, bucket TEXT NOT NULL, ' +
      'hit_at TIMESTAMPTZ NOT NULL DEFAULT now())',
  );
  await getPool().query(
    'CREATE INDEX IF NOT EXISTS idx_rate_limit_bucket ON rate_limit_hits (bucket, hit_at)',
  );
  rateTableReady = true;
}

/**
 * Returns true when the caller is over a limit for this bucket. Records the
 * hit at the same time so every path (known email, unknown email, misconfigured
 * mail) counts, keeping the response pattern identical for both.
 */
async function hitAndCheckLimit(bucket, windowSeconds, maxHits) {
  try {
    await ensureRateTable();
    const recent = await getPool().query(
      "SELECT 1 FROM rate_limit_hits WHERE bucket = $1 " +
        "AND hit_at > now() - ($2 * interval '1 second') LIMIT $3",
      [bucket, windowSeconds, maxHits],
    );
    if (recent.rowCount >= maxHits) return true;
    // Only allowed requests extend the window, so blocked attempts cannot
    // keep a bucket locked out forever.
    await getPool().query('INSERT INTO rate_limit_hits (bucket) VALUES ($1)', [bucket]);
    return false;
  } catch (err) {
    console.error('[otp] rate-limit check failed:', err?.message || err);
    return false;
  }
}

function getPool() {
  if (!pool) {
    const connectionString = (process.env.DATABASE_URL || '').trim();
    if (!connectionString) throw new Error('DATABASE_URL is not configured');
    pool = new Pool({
      connectionString,
      ssl: { rejectUnauthorized: false },
      max: 1,
      idleTimeoutMillis: 10000,
      connectionTimeoutMillis: 10000,
    });
  }
  return pool;
}

function escapeHtml(value) {
  return String(value ?? '').replace(
    /[&<>"']/g,
    (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch],
  );
}

function buildResetEmail(name, otp) {
  const safeName = escapeHtml(name || 'traveller');
  const subject = 'Your XPLORA password reset code';
  const text = [
    `Hi ${name || 'traveller'},`,
    '',
    'Use this code to reset your XPLORA password:',
    '',
    `    ${otp}`,
    '',
    `The code expires in ${OTP_TTL_MINUTES} minutes and can only be used once.`,
    "If you didn't ask to reset your password, you can ignore this email —",
    'your password will stay the same.',
    '',
    '— XPLORA',
  ].join('\n');

  const html =
    '<!DOCTYPE html><html><body style="margin:0;padding:0;background:#f7f4ee;' +
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;\">" +
    '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" ' +
    'style="background:#f7f4ee;padding:28px 12px;"><tr><td align="center">' +
    '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" ' +
    'style="max-width:560px;background:#fdfbf7;border-radius:14px;overflow:hidden;' +
    'border:1px solid #e1d8cb;">' +
    '<tr><td style="padding:24px 30px 0 30px;">' +
    '<span style="color:#a8461f;font-size:13px;font-weight:600;letter-spacing:0.04em;">' +
    'XPLORA</span></td></tr>' +
    '<tr><td style="padding:18px 30px 0 30px;">' +
    '<h1 style="margin:0 0 12px 0;color:#1f1b16;font-size:24px;line-height:1.25;font-weight:500;">' +
    `Hi ${safeName}, reset your password</h1>` +
    '<p style="margin:0;color:#5e554a;font-size:14px;line-height:1.6;">' +
    'Enter this code in XPLORA to choose a new password. It expires in ' +
    `${OTP_TTL_MINUTES} minutes and can only be used once.</p></td></tr>` +
    '<tr><td style="padding:24px 30px 0 30px;">' +
    '<div style="background:#f7f4ee;border:1px solid #e1d8cb;border-radius:10px;' +
    'padding:18px 20px;text-align:center;">' +
    '<span style="font-family:\'IBM Plex Mono\',Menlo,Consolas,monospace;color:#1f1b16;' +
    `font-size:30px;font-weight:500;letter-spacing:0.22em;">${otp}</span>` +
    '</div></td></tr>' +
    '<tr><td style="padding:20px 30px 0 30px;">' +
    '<p style="margin:0;color:#74695d;font-size:12.5px;line-height:1.6;">' +
    "If you didn't ask to reset your password, you can ignore this email — your " +
    'password will stay the same. Never share this code with anyone.</p></td></tr>' +
    '<tr><td style="padding:22px 30px 26px 30px;">' +
    '<p style="margin:0;color:#74695d;font-size:12px;line-height:1.6;">— XPLORA</p>' +
    '</td></tr></table></td></tr></table></body></html>';

  return { subject, text, html };
}

async function sendResetEmail(user, otp) {
  const apiKey = (process.env.RESEND_API_KEY || '').trim();
  if (!apiKey) {
    console.error('[otp] RESEND_API_KEY is not configured');
    return false;
  }
  const fromEmail = (process.env.MAIL_FROM || 'onboarding@resend.dev').trim();
  const fromName = (process.env.MAIL_FROM_NAME || 'XPLORA Travel').trim();
  const { subject, text, html } = buildResetEmail(user.display_name || '', otp);

  try {
    const response = await fetch(RESEND_ENDPOINT, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        from: `${fromName} <${fromEmail}>`,
        to: [user.email],
        subject,
        text,
        html,
      }),
      signal: AbortSignal.timeout(20000),
    });
    if (!response.ok) {
      const body = await response.text();
      console.error(`[otp] Resend error ${response.status}: ${body.slice(0, 300)}`);
      return false;
    }
    return true;
  } catch (err) {
    console.error('[otp] Resend request failed:', err?.message || err);
    return false;
  }
}

export default async function handler(req, res) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ detail: 'Method not allowed' });
  }

  let body = req.body;
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch {
      body = {};
    }
  }
  const email = typeof body?.email === 'string' ? body.email.trim() : '';
  if (!email || email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    return res.status(422).json({ detail: 'Enter a valid email address.' });
  }

  // Shared per-email and per-IP limits, applied before any account lookup so
  // the 429 response cannot reveal whether an account exists.
  const emailBucket = `forgot:email:${email.toLowerCase()}`;
  const ipBucket = `forgot:ip:${clientIp(req)}`;
  const emailLimited = await hitAndCheckLimit(emailBucket, WINDOW_SECONDS, EMAIL_MAX_REQUESTS);
  const ipLimited = await hitAndCheckLimit(ipBucket, WINDOW_SECONDS, IP_MAX_REQUESTS);
  if (emailLimited || ipLimited) {
    return res.status(429).json({ detail: 'Please wait a moment before requesting another code.' });
  }

  let user;
  try {
    const found = await getPool().query(
      'SELECT id, email, display_name FROM users WHERE email_lower = lower($1)',
      [email],
    );
    user = found.rows[0];
  } catch (err) {
    console.error('[otp] user lookup failed:', err?.message || err);
    return res.status(503).json({ detail: 'Database unavailable. Please retry.' });
  }

  // Same response for unknown addresses so the endpoint never reveals whether
  // an account exists.
  if (!user) {
    return res.status(200).json({ message: RESET_SENT_MESSAGE });
  }

  let connection;
  try {
    connection = await getPool().connect();
  } catch (err) {
    console.error('[otp] database connection failed:', err?.message || err);
    return res.status(503).json({ detail: 'Database unavailable. Please retry.' });
  }

  let otp;
  let otpId;
  try {
    const recent = await connection.query(
      "SELECT 1 FROM password_reset_otps WHERE user_id = $1 " +
        "AND created_at > now() - ($2 * interval '1 second') LIMIT 1",
      [user.id, REQUEST_COOLDOWN_SECONDS],
    );
    if (recent.rowCount) {
      return res.status(429).json({ detail: 'Please wait a moment before requesting another code.' });
    }

    otp = String(crypto.randomInt(0, 1_000_000)).padStart(6, '0');
    const codeHash = await bcrypt.hash(otp, 10);
    const expiresAt = new Date(Date.now() + OTP_TTL_MINUTES * 60 * 1000);

    await connection.query('BEGIN');
    await connection.query(
      'UPDATE password_reset_otps SET consumed_at = now() WHERE user_id = $1 AND consumed_at IS NULL',
      [user.id],
    );
    const inserted = await connection.query(
      'INSERT INTO password_reset_otps (user_id, code_hash, expires_at) VALUES ($1, $2, $3) RETURNING id',
      [user.id, codeHash, expiresAt],
    );
    await connection.query('COMMIT');
    otpId = inserted.rows[0]?.id;
  } catch (err) {
    await connection.query('ROLLBACK').catch(() => {});
    console.error('[otp] could not store reset code:', err?.message || err);
    return res.status(503).json({ detail: 'Could not create a reset code. Please retry.' });
  } finally {
    connection.release();
  }

  const sent = await sendResetEmail(user, otp);
  if (!sent) {
    if (otpId) {
      await getPool()
        .query('UPDATE password_reset_otps SET consumed_at = now() WHERE id = $1', [otpId])
        .catch(() => {});
    }
    return res
      .status(503)
      .json({ detail: "We couldn't send the email right now. Please try again in a moment." });
  }

  return res.status(200).json({ message: RESET_SENT_MESSAGE });
}
