import test from 'node:test';
import assert from 'node:assert/strict';
import { isSpeechSupported, pickVoiceForLanguage, speakPhrase, stopSpeech } from './speech.ts';

test('speech helpers report unsupported cleanly without a browser', () => {
  assert.equal(isSpeechSupported(), false);
  assert.equal(pickVoiceForLanguage('ja-JP'), null);
  assert.equal(speakPhrase('こんにちは', 'ja-JP'), false);
  assert.doesNotThrow(() => stopSpeech());
});
