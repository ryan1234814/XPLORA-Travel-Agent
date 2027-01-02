import { useEffect, useState, type FormEvent } from 'react';
import { Link, useLocation, useNavigate, useSearchParams } from 'react-router-dom';
import { CheckCircle2, Loader2, LogIn, Mail, Lock } from 'lucide-react';
import AuthShell, { Field, FormError, inputClass } from '../components/AuthShell';
import { apiError, safeNextPath, signIn, useAuth } from '../utils/auth';

interface ResetNoticeState {
  email?: string;
  reset?: boolean;
}

export default function Login() {
  const navigate = useNavigate();
  const location = useLocation();
  const resetNotice = (location.state as ResetNoticeState | null) ?? null;
  const [searchParams] = useSearchParams();
  const next = safeNextPath(searchParams.get('next'));
  const { user } = useAuth();
  const [email, setEmail] = useState(resetNotice?.email || '');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(
    resetNotice?.reset ? 'Your password has been updated. Sign in with your new password.' : null,
  );

  // Already signed in (or just signed in): land on the page they asked for.
  useEffect(() => {
    if (user) navigate(next, { replace: true });
  }, [user, navigate, next]);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await signIn(email.trim(), password);
    } catch (err) {
      setError(apiError(err));
      setBusy(false);
    }
  };

  const signupHref = next !== '/app' ? `/signup?next=${encodeURIComponent(next)}` : '/signup';
  const forgotHref = next !== '/app' ? `/forgot-password?next=${encodeURIComponent(next)}` : '/forgot-password';

  return (
    <AuthShell
      title="Sign in to XPLORA"
      subtitle="Your account keeps every itinerary you have generated, so you can reopen a trip whenever you want."
      footer={
        <>
          New here?{' '}
          <Link to={signupHref} className="font-medium text-accent hover:text-accent-hover">
            Create an account
          </Link>
        </>
      }
    >
      {notice && (
        <div
          role="status"
          className="mb-5 flex items-start gap-2 rounded-lg border border-positive/25 bg-positive/[0.06] px-3.5 py-3 text-[13px] text-ink"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-positive" aria-hidden="true" />
          <span>{notice}</span>
        </div>
      )}
      <FormError message={error} />
      <form onSubmit={onSubmit}>
        <Field label="Email">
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

        <Field
          label="Password"
          action={
            <Link
              to={forgotHref}
              className="text-[12px] font-medium text-accent transition-colors hover:text-accent-hover"
            >
              Forgot password?
            </Link>
          }
        >
          <div className="relative">
            <Lock className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              className={`${inputClass} pl-10`}
            />
          </div>
        </Field>

        <button
          type="submit"
          disabled={busy || !email || !password}
          className="btn-accent flex h-11 w-full items-center justify-center gap-2 rounded-lg text-[14px] font-medium disabled:cursor-not-allowed"
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <LogIn className="h-4 w-4" />}
          {busy ? 'Signing in' : 'Sign in'}
        </button>
      </form>
    </AuthShell>
  );
}
