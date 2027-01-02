import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { Loader2, Mail, Lock, UserPlus, User } from 'lucide-react';
import AuthShell, { Field, FormError, inputClass } from '../components/AuthShell';
import { apiError, safeNextPath, signUp, useAuth } from '../utils/auth';

const MIN_PASSWORD = 8;

export default function Signup() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const next = safeNextPath(searchParams.get('next'));
  const { user } = useAuth();
  const [displayName, setDisplayName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (user) navigate(next, { replace: true });
  }, [user, navigate, next]);

  const passwordIssue = useMemo(() => {
    if (!password) return 'At least 8 characters.';
    if (password.length < MIN_PASSWORD) return `${MIN_PASSWORD - password.length} more character(s) needed.`;
    if (!confirm) return 'Re-type the password to confirm.';
    if (password !== confirm) return 'Passwords do not match.';
    return null;
  }, [password, confirm]);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (busy || passwordIssue) return;
    setBusy(true);
    setError(null);
    try {
      await signUp({ email: email.trim(), password, confirmPassword: confirm, displayName: displayName.trim() });
    } catch (err) {
      setError(apiError(err));
      setBusy(false);
    }
  };

  const loginHref = next !== '/app' ? `/login?next=${encodeURIComponent(next)}` : '/login';

  return (
    <AuthShell
      title="Create your account"
      subtitle="Sign up once and every itinerary the agents build for you is saved to your own dashboard."
      footer={
        <>
          Already have an account?{' '}
          <Link to={loginHref} className="font-medium text-accent hover:text-accent-hover">
            Sign in
          </Link>
        </>
      }
    >
      <FormError message={error} />
      <form onSubmit={onSubmit}>
        <Field label="Name (optional)">
          <div className="relative">
            <User className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
            <input
              type="text"
              maxLength={80}
              autoComplete="name"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="What should we call you?"
              className={`${inputClass} pl-10`}
            />
          </div>
        </Field>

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

        <Field label="Password" hint={password && !passwordIssue ? 'Strong enough' : 'Use at least 8 characters'}>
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

        <Field label="Confirm password">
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
          disabled={busy || !email || !!passwordIssue}
          className="btn-accent flex h-11 w-full items-center justify-center gap-2 rounded-lg text-[14px] font-medium disabled:cursor-not-allowed"
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <UserPlus className="h-4 w-4" />}
          {busy ? 'Creating account' : 'Create account'}
        </button>
      </form>
    </AuthShell>
  );
}
