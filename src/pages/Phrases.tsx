import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  Bookmark,
  BookmarkCheck,
  Check,
  Copy,
  Info,
  Languages,
  Printer,
  Square,
  ThumbsDown,
  ThumbsUp,
  Volume2,
  Wallet,
} from 'lucide-react';
import SectionHeader from '../components/SectionHeader';
import { PHRASE_PACKS, type Phrase, type PhrasePack } from '../data/phrases';
import {
  CATEGORY_LABELS,
  PHRASE_CATEGORY_ORDER,
  cheatSheetPath,
  countBookmarks,
  filterPhrases,
  isBookmarked,
  loadBookmarks,
  parseCheatSheetMode,
  resolvePack,
  saveBookmarks,
  toggleBookmark,
  type BookmarkMap,
  type PhraseFilter,
} from '../utils/phrases';
import { isSpeechSupported, speakPhrase, stopSpeech } from '../utils/speech';

/** Drop alternatives after " / " so speech reads one clean phrase. */
function speechTextFor(phrase: Phrase): string {
  return phrase.native.split(' / ')[0].trim() || phrase.native;
}

function CheatSheetRow({
  phrase,
  pack,
  speakingId,
  onPlay,
}: {
  phrase: Phrase;
  pack: PhrasePack;
  speakingId: string | null;
  onPlay: (phrase: Phrase, pack: PhrasePack) => void;
}) {
  const speaking = speakingId === phrase.id;
  return (
    <li className="flex items-start justify-between gap-3 rounded-xl border border-line bg-paper px-4 py-3">
      <div className="min-w-0">
        <p className="font-display text-[22px] leading-tight text-ink">{phrase.native}</p>
        <p className="mt-0.5 font-mono text-[12px] text-accent">{phrase.phonetic}</p>
        <p className="mt-1 text-[13px] text-ink-soft">{phrase.english}</p>
      </div>
      <button
        type="button"
        onClick={() => onPlay(phrase, pack)}
        aria-label={`Play "${phrase.english}" in ${pack.language}`}
        className="no-print btn-secondary flex h-9 w-9 shrink-0 items-center justify-center"
      >
        {speaking ? <Square className="h-3.5 w-3.5 fill-current" /> : <Volume2 className="h-4 w-4" />}
      </button>
    </li>
  );
}

export default function Phrases() {
  const [searchParams, setSearchParams] = useSearchParams();
  const sheetMode = parseCheatSheetMode(searchParams);
  const pack = resolvePack(PHRASE_PACKS, searchParams.get('lang'));
  const [category, setCategory] = useState<PhraseFilter>('all');
  const [saved, setSaved] = useState<BookmarkMap>(() => loadBookmarks());
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [audioNotice, setAudioNotice] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const sheetRef = useRef<HTMLElement>(null);
  const speechSupported = useMemo(() => isSpeechSupported(), []);

  const phrases = useMemo(() => filterPhrases(pack.phrases, category), [pack, category]);
  const totalSaved = useMemo(() => countBookmarks(saved), [saved]);
  const savedGroups = useMemo(
    () =>
      PHRASE_PACKS.map((item) => ({
        pack: item,
        phrases: item.phrases.filter((phrase) => isBookmarked(saved, item.id, phrase.id)),
      })).filter((group) => group.phrases.length > 0),
    [saved],
  );

  // Stop audio when leaving the page.
  useEffect(() => () => stopSpeech(), []);

  // Open the cheat sheet view and bring it into view when the URL asks for it.
  useEffect(() => {
    if (sheetMode) {
      const timer = window.setTimeout(() => {
        sheetRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
      return () => window.clearTimeout(timer);
    }
  }, [sheetMode]);

  const updateParams = (changes: Record<string, string | null>) => {
    const next = new URLSearchParams(searchParams);
    for (const [key, value] of Object.entries(changes)) {
      if (value === null) next.delete(key);
      else next.set(key, value);
    }
    setSearchParams(next, { replace: true });
  };

  const selectPack = (id: string) => {
    stopSpeech();
    setSpeakingId(null);
    updateParams({ lang: id });
    setAudioNotice(null);
  };

  const openSheet = (open: boolean) => {
    updateParams({ sheet: open ? '1' : null });
  };

  const playPhrase = (phrase: Phrase, sourcePack: PhrasePack) => {
    if (speakingId === phrase.id) {
      stopSpeech();
      setSpeakingId(null);
      return;
    }
    setAudioNotice(null);
    const started = speakPhrase(speechTextFor(phrase), sourcePack.locale, {
      onStart: () => setSpeakingId(phrase.id),
      onEnd: () => setSpeakingId((current) => (current === phrase.id ? null : current)),
      onError: () => {
        setSpeakingId((current) => (current === phrase.id ? null : current));
        setAudioNotice('Audio playback is not available on this device. Use the phonetic guide instead.');
      },
    });
    if (!started) {
      setAudioNotice('Audio playback is not available on this device. Use the phonetic guide instead.');
    }
  };

  const toggleSaved = (packId: string, phraseId: string) => {
    setSaved((prev) => {
      const next = toggleBookmark(prev, packId, phraseId);
      saveBookmarks(next);
      return next;
    });
  };

  const saveAllForPack = (item: PhrasePack) => {
    setSaved((prev) => {
      const next = { ...prev, [item.id]: item.phrases.map((phrase) => phrase.id) };
      saveBookmarks(next);
      return next;
    });
  };

  const copySheetLink = async () => {
    const url = `${window.location.origin}${cheatSheetPath(pack.id)}`;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(url);
      } else {
        const input = document.createElement('input');
        input.value = url;
        document.body.appendChild(input);
        input.select();
        document.execCommand('copy');
        input.remove();
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2200);
    } catch {
      setAudioNotice(`Copy this link: ${url}`);
    }
  };

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SectionHeader current="phrases" />

      <main id="main" className="mx-auto max-w-wide px-4 py-10 sm:px-6 sm:py-14">
        <div className="no-print max-w-2xl">
          <p className="font-mono text-[12px] text-accent">Language &amp; Etiquette Lab</p>
          <h1 className="mt-2 font-display text-[clamp(2.4rem,5vw,3.5rem)] leading-[1.05] text-ink">
            Speak a little. Travel with more ease.
          </h1>
          <p className="mt-3 text-[15px] leading-relaxed text-ink-soft">
            Pick a country, browse phrases for the moments that matter, and hear them out loud.
            Each pack also carries local etiquette and tipping norms. Save phrases to build your
            own printable cheat sheet.
          </p>
        </div>

        {/* Language packs */}
        <section aria-label="Choose a country and language" className="no-print mt-8">
          <div className="no-scrollbar flex gap-2 overflow-x-auto pb-1">
            {PHRASE_PACKS.map((item) => {
              const active = item.id === pack.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => selectPack(item.id)}
                  aria-pressed={active}
                  className={`choice flex shrink-0 items-center gap-2 rounded-xl px-4 py-2.5 text-left ${active ? 'choice-on' : ''}`}
                >
                  <Languages className="h-4 w-4 shrink-0" />
                  <span>
                    <span className="block text-[13px] font-medium">{item.country}</span>
                    <span className={`block text-[11px] ${active ? 'text-paper/75' : 'text-ink-muted'}`}>
                      {item.language}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
          <p className="mt-3 text-[13px] text-ink-muted">{pack.intro}</p>
        </section>

        {/* View switch */}
        <div className="no-print mt-6 flex flex-wrap items-center justify-between gap-3 border-b border-line pb-4">
          <div className="flex items-center gap-0.5 rounded-lg border border-line bg-paper p-0.5" role="tablist" aria-label="Phrasebook view">
            <button
              type="button"
              role="tab"
              aria-selected={!sheetMode}
              onClick={() => openSheet(false)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-[12px] font-medium transition-colors duration-150 ${
                !sheetMode ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
              }`}
            >
              Phrasebook
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={sheetMode}
              onClick={() => openSheet(true)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-md px-3 text-[12px] font-medium transition-colors duration-150 ${
                sheetMode ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <Bookmark className="h-3.5 w-3.5" />
              Cheat sheet
              {totalSaved > 0 && (
                <span className="tnum rounded-full bg-accent px-1.5 text-[10px] font-semibold text-white">{totalSaved}</span>
              )}
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Link
              to="/radar"
              className="inline-flex items-center gap-1.5 text-[12px] font-medium text-ink-muted transition-colors hover:text-ink"
            >
              Looking for when to go? Open Radar
            </Link>
          </div>
        </div>

        {!speechSupported && (
          <div className="no-print mt-5 flex items-start gap-2.5 rounded-xl border border-line bg-surface px-4 py-3 text-[13px] text-ink-soft">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" />
            <span>This browser does not support speech playback. The phonetic guide still works.</span>
          </div>
        )}
        {audioNotice && (
          <div role="status" className="no-print mt-5 flex items-start gap-2.5 rounded-xl border border-warning/30 bg-warning/[0.08] px-4 py-3 text-[13px] text-ink-soft">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-warning" />
            <span>{audioNotice}</span>
          </div>
        )}

        {sheetMode ? (
          <section
            id="cheat-sheet"
            ref={sheetRef}
            className="print-sheet mt-8"
            aria-label="Saved phrase cheat sheet"
          >
            <div className="flat-card p-5 sm:p-7">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-wider text-ink-muted">Printable cheat sheet</p>
                  <h2 className="mt-1 font-display text-[30px] leading-tight text-ink">Your saved phrases</h2>
                  <p className="mt-1 text-[13px] text-ink-muted">
                    {totalSaved > 0
                      ? `${totalSaved} ${totalSaved === 1 ? 'phrase' : 'phrases'} saved on this device. Bookmark this page to keep the link close.`
                      : 'No phrases saved yet. Add a few from the phrasebook and they will appear here.'}
                  </p>
                </div>
                <div className="no-print flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={copySheetLink}
                    className="btn-secondary inline-flex h-9 items-center gap-1.5 px-3 text-[13px] font-medium"
                  >
                    {copied ? <Check className="h-4 w-4 text-positive" /> : <Copy className="h-4 w-4" />}
                    {copied ? 'Link copied' : 'Copy sheet link'}
                  </button>
                  <button
                    type="button"
                    onClick={() => window.print()}
                    disabled={totalSaved === 0}
                    className="btn-accent inline-flex h-9 items-center gap-1.5 px-3 text-[13px] font-medium disabled:cursor-not-allowed"
                  >
                    <Printer className="h-4 w-4" />
                    Print cheat sheet
                  </button>
                </div>
              </div>

              {savedGroups.length === 0 ? (
                <div className="mt-6 rounded-xl border border-dashed border-line-strong px-5 py-8 text-center">
                  <Bookmark className="mx-auto h-6 w-6 text-ink-muted" />
                  <p className="mt-3 text-[14px] font-medium text-ink">Start with {pack.language}</p>
                  <p className="mx-auto mt-1 max-w-md text-[13px] leading-relaxed text-ink-muted">
                    Save all {pack.phrases.length} phrases from the {pack.country} pack to your cheat sheet, then
                    remove any you do not need.
                  </p>
                  <button
                    type="button"
                    onClick={() => saveAllForPack(pack)}
                    className="btn-accent mt-4 inline-flex h-9 items-center gap-1.5 px-4 text-[13px] font-medium"
                  >
                    <BookmarkCheck className="h-4 w-4" />
                    Save all {pack.language} phrases
                  </button>
                </div>
              ) : (
                <div className="mt-6 space-y-7">
                  {savedGroups.map(({ pack: groupPack, phrases: groupPhrases }) => (
                    <div key={groupPack.id}>
                      <div className="mb-2.5 flex items-baseline justify-between gap-3">
                        <h3 className="font-display text-[22px] leading-tight text-ink">
                          {groupPack.country}
                          <span className="ml-2 font-sans text-[12px] font-medium text-ink-muted">{groupPack.language}</span>
                        </h3>
                        <span className="font-mono text-[11px] text-ink-muted">{groupPack.tipping.headline}</span>
                      </div>
                      <ul className="grid gap-2 sm:grid-cols-2">
                        {groupPhrases.map((phrase) => (
                          <CheatSheetRow
                            key={phrase.id}
                            phrase={phrase}
                            pack={groupPack}
                            speakingId={speakingId}
                            onPlay={playPhrase}
                          />
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
        ) : (
          <>
            {/* Situation filter */}
            <div className="no-print mt-6 flex flex-wrap gap-2" role="group" aria-label="Situation">
              {([{ id: 'all', label: 'All situations' }] as Array<{ id: PhraseFilter; label: string }>)
                .concat(PHRASE_CATEGORY_ORDER.map((id) => ({ id, label: CATEGORY_LABELS[id] })))
                .map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setCategory(item.id)}
                    aria-pressed={category === item.id}
                    className={`choice rounded-full px-3.5 py-1.5 text-[13px] font-medium ${category === item.id ? 'choice-on' : ''}`}
                  >
                    {item.label}
                  </button>
                ))}
            </div>

            <div className="mt-7 grid gap-7 lg:grid-cols-3">
              <div className="lg:col-span-2">
                <div className="mb-3 flex items-baseline justify-between gap-3">
                  <h2 className="font-display text-[26px] leading-tight text-ink">
                    {category === 'all' ? `Everyday ${pack.language}` : CATEGORY_LABELS[category]}
                  </h2>
                  <span className="text-[12px] text-ink-muted">
                    {pack.country} · {phrases.length} {phrases.length === 1 ? 'phrase' : 'phrases'}
                  </span>
                </div>
                <div className="grid gap-4 sm:grid-cols-2">
                  {phrases.map((phrase) => {
                    const speaking = speakingId === phrase.id;
                    const savedOn = isBookmarked(saved, pack.id, phrase.id);
                    return (
                      <article key={phrase.id} className="flat-card flex flex-col p-4 sm:p-5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="rounded-full border border-line px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                            {CATEGORY_LABELS[phrase.category]}
                          </span>
                          <span className="font-mono text-[10px] text-ink-muted">{pack.locale}</span>
                        </div>
                        <p className="mt-2 text-[13px] text-ink-soft">{phrase.english}</p>
                        <p className="mt-1 font-display text-[25px] leading-snug text-ink">{phrase.native}</p>
                        <p className="mt-1 font-mono text-[12px] text-accent">{phrase.phonetic}</p>
                        {phrase.note && (
                          <p className="mt-2 text-[12px] leading-relaxed text-ink-muted">{phrase.note}</p>
                        )}
                        <div className="mt-4 flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => playPhrase(phrase, pack)}
                            aria-label={`Play "${phrase.english}" in ${pack.language}`}
                            className="btn-accent inline-flex h-9 items-center gap-1.5 px-3 text-[13px] font-medium"
                          >
                            {speaking ? <Square className="h-3.5 w-3.5 fill-current" /> : <Volume2 className="h-4 w-4" />}
                            {speaking ? 'Stop' : 'Hear it'}
                          </button>
                          <button
                            type="button"
                            onClick={() => toggleSaved(pack.id, phrase.id)}
                            aria-pressed={savedOn}
                            className="btn-secondary inline-flex h-9 items-center gap-1.5 px-3 text-[13px] font-medium"
                          >
                            {savedOn ? <BookmarkCheck className="h-4 w-4 text-accent" /> : <Bookmark className="h-4 w-4" />}
                            {savedOn ? 'On cheat sheet' : 'Save'}
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </div>

              <aside className="space-y-5">
                <section className="flat-card p-5" aria-label="Tipping norms">
                  <div className="flex items-center gap-2 text-[12px] text-ink-muted">
                    <Wallet className="h-4 w-4" />
                    Tipping norms
                  </div>
                  <h3 className="mt-2 font-display text-[24px] leading-tight text-ink">{pack.tipping.headline}</h3>
                  <p className="mt-2 text-[13px] leading-relaxed text-ink-soft">{pack.tipping.detail}</p>
                </section>

                <section className="flat-card p-5" aria-label="Cultural dos and don'ts">
                  <p className="font-mono text-[11px] uppercase tracking-wider text-ink-muted">Cultural dos &amp; don&apos;ts</p>
                  <div className="mt-3">
                    <h3 className="flex items-center gap-1.5 text-[13px] font-medium text-positive">
                      <ThumbsUp className="h-4 w-4" /> Do
                    </h3>
                    <ul className="mt-2 space-y-1.5">
                      {pack.etiquette.dos.map((item) => (
                        <li key={item} className="flex gap-2 text-[13px] leading-relaxed text-ink-soft">
                          <span aria-hidden="true" className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-positive" />
                          {item}
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div className="mt-4 border-t border-line pt-4">
                    <h3 className="flex items-center gap-1.5 text-[13px] font-medium text-negative">
                      <ThumbsDown className="h-4 w-4" /> Don&apos;t
                    </h3>
                    <ul className="mt-2 space-y-1.5">
                      {pack.etiquette.donts.map((item) => (
                        <li key={item} className="flex gap-2 text-[13px] leading-relaxed text-ink-soft">
                          <span aria-hidden="true" className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-negative" />
                          {item}
                        </li>
                      ))}
                    </ul>
                  </div>
                </section>

                <section className="rounded-xl border border-line bg-surface p-5 text-[12px] leading-relaxed text-ink-muted">
                  Audio uses your browser&apos;s built-in voices. Sound quality depends on the voices installed
                  on your device. Save phrases and open the cheat sheet to print it or bookmark its link.
                </section>
              </aside>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
