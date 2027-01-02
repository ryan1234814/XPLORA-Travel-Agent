import { useState, useEffect, type FormEvent, type KeyboardEvent } from 'react';
import {
  MapPin,
  Search,
  ExternalLink,
  Copy,
  Check,
  ChevronRight,
  ArrowRight,
  Navigation,
  Globe,
  MessageSquare,
  AlertCircle,
  Loader2,
  Info,
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';

import { API_BASE_URL } from '../utils/apiBase';

interface AskPlaceResult {
  place: string;
  question: string;
  conversation_id: string;
  answer_markdown: string;
  location: {
    display_name: string;
    lat: number;
    lng: number;
    address: string;
    type: string;
    google_maps_url: string;
    directions_url: string;
  };
  facts: Array<{ label: string; value: string }>;
  sources: Array<{ title: string; url: string; snippet: string }>;
  followup_suggestions: string[];
}

interface InlineErrorProps {
  message: string;
}

function InlineError({ message }: InlineErrorProps) {
  return (
    <p className="mt-1.5 flex items-center gap-1 text-[12px] text-negative">
      <AlertCircle className="h-3.5 w-3.5 shrink-0" /> {message}
    </p>
  );
}

/** Lightweight markdown-to-HTML for the answer display. Escapes HTML, then applies simple rules. */
function renderMarkdown(md: string): string {
  if (!md) return '';
  let escaped = md
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');

  // Headers
  escaped = escaped.replace(/^### (.+)$/gm, '<h3 class="mb-2 mt-5 text-[16px] font-medium text-ink">$1</h3>');
  escaped = escaped.replace(/^## (.+)$/gm, '<h2 class="mb-2 mt-6 text-[18px] font-medium text-ink">$1</h2>');
  escaped = escaped.replace(/^# (.+)$/gm, '<h1 class="mb-3 mt-6 text-[20px] font-medium text-ink">$1</h1>');

  // Bold, italic (secondary tone, not italic per interface rules), inline code
  escaped = escaped.replace(/\*\*(.+?)\*\*/g, '<strong class="font-medium text-ink">$1</strong>');
  escaped = escaped.replace(/\*(.+?)\*/g, '<em class="not-italic text-ink">$1</em>');
  escaped = escaped.replace(/`(.+?)`/g, '<code class="rounded bg-raised px-1.5 py-0.5 font-mono text-[12px] text-ink">$1</code>');

  // List items
  escaped = escaped.replace(/^[•-] (.+)$/gm, '<li class="ml-5 list-disc text-ink-soft marker:text-ink-muted">$1</li>');

  // Horizontal rules
  escaped = escaped.replace(/^---$/gm, '<hr class="my-5 border-line" />');

  // Paragraphs
  escaped = escaped.replace(/\n\n/g, '</p><p class="mb-3 text-[14px] leading-[1.75] text-ink-soft">');
  escaped = escaped.replace(/\n/g, '<br/>');
  escaped = `<p class="mb-3 text-[14px] leading-[1.75] text-ink-soft">${escaped}</p>`;
  escaped = escaped.replace(/<p class="mb-3 text-\[14px\] leading-\[1\.75\] text-ink-soft"><\/p>/g, '');

  return escaped;
}

export default function AskPlace() {
  const [place, setPlace] = useState('');
  const [question, setQuestion] = useState('');
  const [conversationId, setConversationId] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState(0);
  const [result, setResult] = useState<AskPlaceResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [followupInput, setFollowupInput] = useState('');
  const [copiedCoords, setCopiedCoords] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  const validate = (): boolean => {
    const errors: Record<string, string> = {};
    if (!place.trim()) {
      errors.place = 'Place is required.';
    } else if (place.trim().length > 120) {
      errors.place = 'Place must be 120 characters or less.';
    }
    if (!question.trim()) {
      errors.question = 'Question is required.';
    } else if (question.trim().length < 3) {
      errors.question = 'Question must be at least 3 characters.';
    } else if (question.trim().length > 500) {
      errors.question = 'Question must be 500 characters or less.';
    }
    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const loadingSteps = [
    'Geocoding location',
    'Searching the web',
    'Analysing results',
    'Writing the answer',
  ];

  // Advance loading step timer
  useEffect(() => {
    if (!isLoading || loadingStep >= loadingSteps.length - 1) return;
    const stepTimer = setTimeout(() => setLoadingStep(s => Math.min(s + 1, loadingSteps.length - 1)), 2500);
    return () => clearTimeout(stepTimer);
  }, [isLoading, loadingStep, loadingSteps.length]);

  const handleSubmit = async (submitPlace?: string, submitQuestion?: string) => {
    const p = (submitPlace || place).trim();
    const q = (submitQuestion || question).trim();
    if (!p || q.length < 3) return;

    setIsLoading(true);
    setLoadingStep(0);
    setError(null);
    setFieldErrors({});
    setResult(null);

    try {
      const response = await axios.post(`${API_BASE_URL}/api/ask-place`, {
        place: p,
        question: q,
        conversation_id: conversationId || undefined,
      }, { timeout: 180000, withCredentials: true });

      const data: AskPlaceResult = response.data;
      setResult(data);
      setConversationId(data.conversation_id);
      setPlace(p);
      setQuestion(q);
    } catch (err: unknown) {
      console.error(err);
      const axiosErr = err as { response?: { data?: { detail?: string } }; code?: string };
      const detail = axiosErr.response?.data?.detail || '';
      if (detail) {
        setError(detail);
      } else if (axiosErr.code === 'ECONNREFUSED' || axiosErr.code === 'ERR_NETWORK') {
        setError('Cannot reach the server. Check your connection and try again.');
      } else {
        setError('Something went wrong. Try again.');
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleFollowupSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!followupInput.trim() || followupInput.trim().length < 3) return;
    const q = followupInput.trim();
    setFollowupInput('');
    await handleSubmit(place, q);
  };

  const handleFollowupKeyDown = (e: KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleFollowupSubmit(e as unknown as FormEvent);
    }
  };

  const handleSuggestionClick = (suggestion: string) => {
    setQuestion(suggestion);
    handleSubmit(place, suggestion);
  };

  const copyCoords = () => {
    if (result?.location) {
      navigator.clipboard.writeText(`${result.location.lat}, ${result.location.lng}`);
      setCopiedCoords(true);
      setTimeout(() => setCopiedCoords(false), 2000);
    }
  };

  return (
    <div className="flex flex-col md:h-full md:overflow-hidden">
      {/* Header area with inputs */}
      <div className="shrink-0 border-b border-line px-6 pb-6 pt-6 md:px-8 md:pb-7 md:pt-8">
        <div className="mb-5">
          <h2 className="text-[20px] font-medium text-ink">Ask XPLORA</h2>
          <p className="mt-1 text-[13px] text-ink-soft">
            Place-specific questions answered from live web research, with sources.
          </p>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (validate()) handleSubmit();
          }}
          className="space-y-4"
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {/* Place input */}
            <div>
              <label htmlFor="ask-place" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                Place
              </label>
              <div className="relative">
                <MapPin className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                <input
                  id="ask-place"
                  type="text"
                  value={place}
                  onChange={(e) => {
                    setPlace(e.target.value);
                    if (fieldErrors.place) setFieldErrors(prev => { const n = { ...prev }; delete n.place; return n; });
                  }}
                  placeholder="Fushimi Inari, Kyoto"
                  maxLength={120}
                  className={`field h-11 w-full pl-10 pr-3 text-[14px] outline-none ${fieldErrors.place ? 'border-negative' : ''}`}
                />
              </div>
              {fieldErrors.place && <InlineError message={fieldErrors.place} />}
            </div>

            {/* Question input */}
            <div>
              <label htmlFor="ask-question" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                Question
              </label>
              <div className="relative">
                <MessageSquare className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                <input
                  id="ask-question"
                  type="text"
                  value={question}
                  onChange={(e) => {
                    setQuestion(e.target.value);
                    if (fieldErrors.question) setFieldErrors(prev => { const n = { ...prev }; delete n.question; return n; });
                  }}
                  placeholder="Best time to visit? Is it crowded?"
                  maxLength={500}
                  className={`field h-11 w-full pl-10 pr-3 text-[14px] outline-none ${fieldErrors.question ? 'border-negative' : ''}`}
                />
              </div>
              {fieldErrors.question && <InlineError message={fieldErrors.question} />}
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="submit"
              disabled={isLoading || !place.trim() || question.trim().length < 3}
              className="btn-accent inline-flex h-11 items-center justify-center gap-2 rounded-lg px-5 text-[14px] font-medium disabled:cursor-not-allowed"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Researching
                </>
              ) : (
                <>
                  <Search className="h-4 w-4" />
                  Ask XPLORA
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* Results area */}
      <div className="flex-1 px-6 py-6 md:overflow-y-auto md:px-8">
        <AnimatePresence mode="wait">
          {/* Loading state */}
          {isLoading && !result && (
            <motion.div
              key="loading"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.2 }}
              className="flex flex-col items-center justify-center py-20"
            >
              <Loader2 className="mb-4 h-5 w-5 animate-spin text-ink-muted" />
              <p className="text-[14px] text-ink-soft">
                Researching <span className="font-medium text-ink">{place}</span>
              </p>
              <div className="mt-6 w-full max-w-xs space-y-2.5">
                {loadingSteps.map((step, i) => (
                  <div
                    key={i}
                    className={`flex items-center gap-2.5 text-[13px] transition-colors duration-200 ${
                      i < loadingStep ? 'text-ink-muted' : i === loadingStep ? 'text-ink' : 'text-ink-muted/70'
                    }`}
                  >
                    {i < loadingStep ? (
                      <Check className="h-4 w-4 shrink-0 text-ink-muted" />
                    ) : i === loadingStep ? (
                      <Loader2 className="h-4 w-4 shrink-0 animate-spin text-ink" />
                    ) : (
                      <span className="h-4 w-4 shrink-0 rounded-full border border-line" />
                    )}
                    <span>{step}</span>
                  </div>
                ))}
              </div>
            </motion.div>
          )}

          {/* Error state */}
          {error && (
            <motion.div
              key="error"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }}
              className="rounded-xl border border-negative/25 bg-negative/[0.05] p-4 text-center"
            >
              <p className="text-[13px] text-negative">{error}</p>
            </motion.div>
          )}

          {/* Result */}
          {result && !isLoading && (
            <motion.div
              key="result"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
              className="grid grid-cols-1 gap-6 xl:grid-cols-3"
            >
              {/* Left 2/3 — Answer */}
              <div className="space-y-6 xl:col-span-2">
                <div className="flat-card p-6 sm:p-8">
                  <div
                    className="max-w-none"
                    dangerouslySetInnerHTML={{ __html: renderMarkdown(result.answer_markdown) }}
                  />
                </div>

                {/* Sources */}
                {result.sources.length > 0 && (
                  <div className="flat-card p-6">
                    <h3 className="mb-4 flex items-center gap-2 text-[15px] font-medium text-ink">
                      <Globe className="h-4 w-4 text-ink-muted" />
                      Sources
                    </h3>
                    <ol className="space-y-3">
                      {result.sources.map((src, i) => (
                        <li key={i} className="flex items-start gap-3 text-[13px]">
                          <span className="mt-0.5 shrink-0 font-mono text-[12px] tabular-nums text-ink-muted">
                            [{i + 1}]
                          </span>
                          {src.url ? (
                            <a
                              href={src.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-ink-soft font-medium transition-colors hover:text-accent"
                            >
                              {src.title}
                              <ExternalLink className="ml-1 inline h-3.5 w-3.5 text-ink-muted" />
                            </a>
                          ) : (
                            <span className="text-ink-soft">{src.title}</span>
                          )}
                        </li>
                      ))}
                    </ol>
                  </div>
                )}

                {/* Follow-up suggestions */}
                {result.followup_suggestions.length > 0 && (
                  <div className="space-y-3">
                    <p className="text-[13px] font-medium text-ink-soft">Follow-up questions</p>
                    <div className="flex flex-wrap gap-2">
                      {result.followup_suggestions.map((s, i) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => handleSuggestionClick(s)}
                          className="choice inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-left text-[13px]"
                        >
                          <ChevronRight className="h-3.5 w-3.5 text-ink-muted" />
                          {s}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Follow-up input */}
                <form onSubmit={handleFollowupSubmit} className="flex items-center gap-2 pt-1">
                  <input
                    type="text"
                    value={followupInput}
                    onChange={(e) => setFollowupInput(e.target.value)}
                    onKeyDown={handleFollowupKeyDown}
                    placeholder="Ask a follow-up question"
                    aria-label="Ask a follow-up question"
                    className="field h-11 flex-1 px-3.5 text-[14px] outline-none"
                  />
                  <button
                    type="submit"
                    disabled={!followupInput.trim() || followupInput.trim().length < 3}
                    aria-label="Send follow-up"
                    className="btn-accent flex h-11 w-11 items-center justify-center rounded-lg disabled:cursor-not-allowed"
                  >
                    <ArrowRight className="h-4 w-4" />
                  </button>
                </form>
              </div>

              {/* Right 1/3 — Location Card + Facts */}
              <div className="space-y-4">
                {/* Location Card */}
                <div className="flat-card space-y-5 p-6">
                  <h3 className="flex items-center gap-2 text-[15px] font-medium text-ink">
                    <MapPin className="h-4 w-4 text-ink-muted" />
                    Location
                  </h3>

                  <div className="space-y-2">
                    <p className="text-[15px] font-medium text-ink">{result.location.display_name}</p>
                    <div className="flex items-center gap-2">
                      <span className="rounded-md bg-raised px-2 py-1 font-mono text-[12px] tabular-nums text-ink-soft">
                        {result.location.lat.toFixed(4)}, {result.location.lng.toFixed(4)}
                      </span>
                      <button
                        type="button"
                        onClick={copyCoords}
                        className="flex h-8 w-8 items-center justify-center rounded-lg border border-line text-ink-muted transition-colors hover:bg-raised hover:text-ink"
                        title="Copy coordinates"
                        aria-label="Copy coordinates"
                      >
                        {copiedCoords ? <Check className="h-4 w-4 text-positive" /> : <Copy className="h-4 w-4" />}
                      </button>
                    </div>
                    <p className="text-[13px] text-ink-muted">Type: {result.location.type}</p>
                  </div>

                  <div className="flex flex-col gap-2">
                    {result.location.google_maps_url && (
                      <a
                        href={result.location.google_maps_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex h-10 items-center gap-2.5 rounded-lg border border-line px-3.5 text-[13px] text-ink-soft transition-colors hover:bg-raised hover:text-ink"
                      >
                        <Globe className="h-4 w-4 text-ink-muted" />
                        View on Google Maps
                        <ExternalLink className="ml-auto h-3.5 w-3.5 text-ink-muted" />
                      </a>
                    )}
                    {result.location.directions_url && (
                      <a
                        href={result.location.directions_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex h-10 items-center gap-2.5 rounded-lg border border-line px-3.5 text-[13px] text-ink-soft transition-colors hover:bg-raised hover:text-ink"
                      >
                        <Navigation className="h-4 w-4 text-ink-muted" />
                        Get directions
                        <ExternalLink className="ml-auto h-3.5 w-3.5 text-ink-muted" />
                      </a>
                    )}
                  </div>

                  {/* Mini map embed */}
                  {result.location.lat !== 0 && result.location.lng !== 0 && (
                    <div className="overflow-hidden rounded-xl border border-line">
                      <iframe
                        src={`https://www.openstreetmap.org/export/embed.html?bbox=${result.location.lng - 0.01}%2C${result.location.lat - 0.01}%2C${result.location.lng + 0.01}%2C${result.location.lat + 0.01}&layer=mapnik&marker=${result.location.lat}%2C${result.location.lng}`}
                        width="100%"
                        height="180"
                        style={{ border: 0 }}
                        loading="lazy"
                        title="Location map"
                      />
                    </div>
                  )}
                </div>

                {/* Facts */}
                {result.facts.length > 0 && (
                  <div className="flat-card space-y-4 p-6">
                    <h3 className="flex items-center gap-2 text-[15px] font-medium text-ink">
                      <Info className="h-4 w-4 text-ink-muted" />
                      Key facts
                    </h3>
                    <dl className="divide-y divide-line-soft">
                      {result.facts.map((fact, i) => (
                        <div key={i} className="py-3 first:pt-0 last:pb-0">
                          <dt className="text-[12px] text-ink-muted">{fact.label}</dt>
                          <dd className="mt-0.5 text-[13px] leading-relaxed text-ink-soft">{fact.value}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                )}
              </div>
            </motion.div>
          )}

          {/* Empty state */}
          {!result && !isLoading && !error && (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.2 }}
              className="flex flex-col items-center justify-center py-20 text-center"
            >
              <Search className="mb-4 h-5 w-5 text-ink-muted" />
              <h3 className="text-[22px] font-medium text-ink">Ask about any place</h3>
              <p className="mt-2 max-w-md text-[14px] leading-relaxed text-ink-soft">
                Enter a place and a question above. XPLORA researches the web and returns an answer
                with sources, location details and key facts.
              </p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
