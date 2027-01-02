import type { ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowLeft, AlertCircle } from 'lucide-react';
import BrandMark from './BrandMark';
import ThemeToggle from './ThemeToggle';

interface Props {
  title: string;
  subtitle: string;
  children: ReactNode;
  footer: ReactNode;
}

/** Shared chrome for the sign-in and sign-up screens. */
export default function AuthShell({ title, subtitle, children, footer }: Props) {
  const navigate = useNavigate();
  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      <div className="flex items-center justify-between px-6 py-5">
        <button
          type="button"
          onClick={() => navigate('/')}
          className="inline-flex items-center gap-1.5 text-[13px] text-ink-soft transition-colors duration-150 hover:text-ink"
        >
          <ArrowLeft className="h-4 w-4" />
          Home
        </button>
        <ThemeToggle />
      </div>

      <main className="flex flex-1 items-start justify-center px-6 pb-16 pt-6 sm:items-center sm:pt-0">
        <div className="w-full max-w-[400px]">
          <div className="mb-8 flex items-center justify-center gap-2.5">
            <BrandMark className="h-5 w-5 text-accent" />
            <span className="text-[18px] font-semibold tracking-[-0.01em] text-ink">XPLORA</span>
          </div>

          <div className="rounded-2xl border border-line bg-surface p-6 shadow-soft sm:p-8">
            <h1 className="text-[24px] font-medium leading-snug text-ink">{title}</h1>
            <p className="mb-6 mt-2 text-[14px] leading-relaxed text-ink-soft">{subtitle}</p>
            {children}
          </div>

          <div className="mt-6 text-center text-[13px] text-ink-muted">{footer}</div>
        </div>
      </main>
    </div>
  );
}

export function FormError({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div
      role="alert"
      aria-live="assertive"
      className="mb-5 flex items-start gap-2 rounded-lg border border-negative/25 bg-negative/[0.06] px-3.5 py-3 text-[13px] text-negative"
    >
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}

export function Field({
  label,
  hint,
  action,
  children,
}: {
  label: string;
  hint?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="mb-5 space-y-1.5">
      <div className="flex items-baseline justify-between gap-3">
        <label className="block text-[13px] font-medium text-ink-soft">{label}</label>
        {action}
      </div>
      {children}
      {hint && <p className="text-[12px] text-ink-muted">{hint}</p>}
    </div>
  );
}

export const inputClass = 'field w-full h-11 px-3.5 text-[14px] outline-none';
