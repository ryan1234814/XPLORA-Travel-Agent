import { useEffect, useState, type FormEvent } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { ArrowLeft, KeyRound, Loader2, Lock, Mail, ShieldCheck } from 'lucide-react';
import AuthShell, { Field, FormError, inputClass } from '../components/AuthShell';
import {
  apiError, requestPasswordReset, resetPassword, safeNextPath, useAuth,
} from '../utils/auth';

const MIN_PASSWORD = 8;
const RESEND_COOLDOWN_SECONDS = 60;

export default function ForgotPassword() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const next = safeNextPath(searchParams.get('next'));
  const { user } = useAuth();

  const [step, setStep] = useState<'email' | 'reset'>('email');
  const [email, setEmail] = useState('');
  const [otp, setOtp] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const [resending, setResending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [resendIn, setResendIn] = useState(0);

  useEffect(() => {
    if (user) navigate(next, { replace: true });
  }, [user, navigate, next]);

  useEffect(() => {
    if (resendIn <= 0) return;
    const timer = window.setTimeout(() => setResendIn((s) => Math.max(0, s - 1)), 1000);
    return () => window.clearTimeout(timer);
  }, [resendIn]);

  let passwordIssue: string | null = null;
  if (!password) passwordIssue = 'At least 8 characters.';
  else if (password.length < MIN_PASSWORD) {
    passwordIssue = `${MIN_PASSWORD - password.length} more character(s) needed.`;
  } else if (!confirm) passwordIssue = 'Re-type the password to confirm.';
  else if (password !== confirm) passwordIssue = 'Passwords do not match.';

  const loginHref = next !== '/app' ? `/login?next=${encodeURIComponent(next)}` : '/login';

  const sendCode = async (e: FormEvent) => {
    e.preventDefault();
    if (busy || !email.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const message = await requestPasswordReset(email.trim());
      setInfo(message);
      setStep('reset');
      setOtp('');
      setPassword('');
      setConfirm('');
      setResendIn(RESEND_COOLDOWN_SECONDS);
    } catch (err) {
      setError(apiError(err));
    } finally {
      setBusy(false);
    }
  };

  const resendCode = async () => {
    if (resending || resendIn > 0) return;
    setResending(true);
    setError(null);
    try {
      const message = await requestPasswordReset(email.trim());
      setInfo(message);
      setResendIn(RESEND_COOLDOWN_SECONDS);
    } catch (err) {
      setError(apiError(err));
    } finally {
      setResending(false);
    }
  };

  const updatePassword = async (e: FormEvent) => {
    e.preventDefault();
    if (busy || otp.length !== 6 || passwordIssue) return;
    setBusy(true);
    setError(null);
    try {
      await resetPassword({
        email: email.trim(),
        otp,
        newPassword: password,
        confirmPassword: confirm,
      });
      navigate(loginHref, {
        replace: true,
        state: { email: email.trim(), reset: true },
      });
    } catch (err) {
      setError(apiError(err));
      setBusy(false);
    }
  };

  const changeEmail = () => {
    setStep('email');
    setOtp('');
    setPassword('');
    setConfirm('');
    setError(null);
    setInfo(null);
    setResendIn(0);
  };

  return (
    <AuthShell
      title={step === 'email' ? 'Reset your password' : 'Choose a new password'}
      subtitle={
        step === 'email'
          ? "Enter the email on your account and we'll send you a 6-digit code."
          : `Enter the 6-digit code we sent to ${email}, then choose a new password.`
      }
      footer={
        <>
          Remembered your password?{' '}
          <Link to={loginHref} className="font-medium text-accent hover:text-accent-hover">
            Sign in
          </Link>
        </>
      }
    >
      <FormError message={error} />

      {step === 'email' ? (
        <form onSubmit={sendCode}>
          <Field label="Email" hint="Use the address you signed up with.">
            <div className="relative">
              <Mail className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
              <input
                type="email"
                required
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className={`${inputClass} pl-10`}
              />
            </div>
          </Field>

          <button
            type="submit"
            disabled={busy || !email.trim()}
            className="btn-accent flex h-11 w-full items-center justify-center gap-2 rounded-lg text-[14px] font-medium disabled:cursor-not-allowed"
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <KeyRound className="h-4 w-4" />}
            {busy ? 'Sending code' : 'Send code'}
          </button>
        </form>
      ) : (
        <>
          {info && (
            <div
              role="status"
              className="mb-5 flex items-start gap-2 rounded-lg border border-line bg-raised px-3.5 py-3 text-[13px] text-ink-soft"
            >
              <Mail className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
              <span>
                {info} If it doesn&apos;t arrive, check your spam folder.
              </span>
            </div>
          )}

          <form onSubmit={updatePassword}>
            <Field label="6-digit code">
              <div className="relative">
                <ShieldCheck className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                <input
                  type="text"
                  required
                  inputMode="numeric"
                  pattern="[0-9]*"
                  maxLength={6}
                  autoComplete="one-time-code"
                  autoFocus
                  value={otp}
                  onChange={(e) => setOtp(e.target.value.replace(/\D/g, '').slice(0, 6))}
                  placeholder="000000"
                  className={`${inputClass} pl-10 font-mono text-[16px] tracking-[0.28em]`}
                />
              </div>
            </Field>

            <Field
              label="New password"
              hint={password.length >= MIN_PASSWORD ? 'Long enough.' : 'Use at least 8 characters.'}
            >
              <div className="relative">
                <Lock className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                <input
                  type="password"
                  required
                  minLength={MIN_PASSWORD}
                  autoComplete="new-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className={`${inputClass} pl-10`}
                />
              </div>
            </Field>

            <Field
              label="Confirm new password"
              hint={confirm && password !== confirm ? 'Passwords do not match.' : undefined}
            >
              <div className="relative">
                <Lock className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                <input
                  type="password"
                  required
                  minLength={MIN_PASSWORD}
                  autoComplete="new-password"
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  placeholder="••••••••"
                  className={`${inputClass} pl-10`}
                />
              </div>
            </Field>

            <button
              type="submit"
              disabled={busy || otp.length !== 6 || !!passwordIssue}
              className="btn-accent flex h-11 w-full items-center justify-center gap-2 rounded-lg text-[14px] font-medium disabled:cursor-not-allowed"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Lock className="h-4 w-4" />}
              {busy ? 'Updating password' : 'Update password'}
            </button>
          </form>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 text-[13px]">
            <button
              type="button"
              onClick={changeEmail}
              className="inline-flex items-center gap-1.5 text-ink-soft transition-colors hover:text-ink"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Use a different email
            </button>
            <button
              type="button"
              onClick={resendCode}
              disabled={resendIn > 0 || resending}
              className="font-medium text-accent transition-colors hover:text-accent-hover disabled:cursor-not-allowed disabled:text-ink-muted"
            >
              {resending
                ? 'Sending…'
                : resendIn > 0
                  ? `Send a new code (${resendIn}s)`
                  : 'Send a new code'}
            </button>
          </div>
        </>
      )}
    </AuthShell>
  );
}
