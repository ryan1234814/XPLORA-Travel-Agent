import test from 'node:test';
import assert from 'node:assert/strict';
import { PHRASE_PACKS, type Phrase } from '../data/phrases.ts';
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
  toggleBookmark,
} from './phrases.ts';

const sample: Phrase[] = [
  { id: 'a', category: 'greetings', english: 'Hello', native: 'こんにちは', phonetic: 'konnichiwa' },
  { id: 'b', category: 'transit', english: 'Station?', native: '駅', phonetic: 'eki' },
  { id: 'c', category: 'dining', english: 'Bill?', native: 'お会計', phonetic: 'okaikei' },
];

test('filterPhrases returns all phrases for the all filter', () => {
  assert.equal(filterPhrases(sample, 'all').length, 3);
});

test('filterPhrases keeps only the selected category', () => {
  const transit = filterPhrases(sample, 'transit');
  assert.deepEqual(transit.map((p) => p.id), ['b']);
});

test('toggleBookmark adds, removes and does not mutate the input map', () => {
  const start = {};
  const added = toggleBookmark(start, 'ja', 'a');
  assert.deepEqual(start, {});
  assert.deepEqual(added, { ja: ['a'] });
  assert.equal(isBookmarked(added, 'ja', 'a'), true);

  const addedMore = toggleBookmark(added, 'ja', 'b');
  assert.equal(countBookmarks(addedMore), 2);

  const removed = toggleBookmark(addedMore, 'ja', 'a');
  assert.deepEqual(removed, { ja: ['b'] });

  const emptied = toggleBookmark(removed, 'ja', 'b');
  assert.deepEqual(emptied, {});
});

test('countBookmarks totals phrases across packs', () => {
  assert.equal(countBookmarks({ ja: ['a', 'b'], pt: ['c'] }), 3);
  assert.equal(countBookmarks({}), 0);
});

test('resolvePack falls back to the first pack when the id is unknown', () => {
  assert.equal(resolvePack(PHRASE_PACKS, 'pt').id, 'pt');
  assert.equal(resolvePack(PHRASE_PACKS, 'unknown').id, PHRASE_PACKS[0].id);
  assert.equal(resolvePack(PHRASE_PACKS, null).id, PHRASE_PACKS[0].id);
});

test('cheatSheetPath builds a link that opens the cheat sheet for a language', () => {
  assert.equal(cheatSheetPath('ja'), '/phrases?lang=ja&sheet=1');
  assert.equal(parseCheatSheetMode('?lang=ja&sheet=1'), true);
  assert.equal(parseCheatSheetMode(new URLSearchParams('lang=ja')), false);
});

test('every pack has phrases for all five situations and local guidance', () => {
  for (const pack of PHRASE_PACKS) {
    assert.ok(pack.locale.includes('-'), `${pack.id} has a locale`);
    assert.ok(pack.etiquette.dos.length >= 3, `${pack.id} has dos`);
    assert.ok(pack.etiquette.donts.length >= 3, `${pack.id} has donts`);
    assert.ok(pack.tipping.headline && pack.tipping.detail, `${pack.id} has tipping norms`);
    for (const category of PHRASE_CATEGORY_ORDER) {
      assert.ok(
        pack.phrases.some((phrase) => phrase.category === category),
        `${pack.id} has a ${CATEGORY_LABELS[category]} phrase`,
      );
    }
    for (const phrase of pack.phrases) {
      assert.ok(phrase.native.trim().length > 0, `${phrase.id} has native text`);
      assert.ok(phrase.phonetic.trim().length > 0, `${phrase.id} has phonetic text`);
      assert.ok(phrase.english.trim().length > 0, `${phrase.id} has english text`);
    }
    const ids = new Set(pack.phrases.map((phrase) => phrase.id));
    assert.equal(ids.size, pack.phrases.length, `${pack.id} phrase ids are unique`);
  }
});

test('loadBookmarks returns an empty map when storage is not available', () => {
  assert.deepEqual(loadBookmarks(), {});
});
