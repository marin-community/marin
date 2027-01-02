import assert from 'node:assert/strict'
import test from 'node:test'

import { sanitizeForSpeech, SentenceStreamSplitter } from '../src/lib/speech_stream.ts'
import {
  BROWSER_KOKORO_VOICES,
  defaultMaxTokensForContext,
  defaultVoiceSelection,
  encodeWavBlob,
  recordingFilenameForMime,
  selectRecordingMimeType,
  shouldAutoUseHostedStt,
  VadStateMachine,
} from '../src/lib/voice_config.ts'

test('strips thinking blocks, tool calls, fenced code, and markdown syntax before speaking', () => {
  const input = [
    '<|start_think|>Internal chain of thought.<|end_think|>',
    '## Summary',
    'Use **dataclasses.replace** on `VllmEngineConfig` — see [docs](https://example.com).',
    '```python',
    'print("do not read raw code")',
    '```',
    '<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>',
    'All done!',
  ].join('\n')

  const cleaned = sanitizeForSpeech(input)
  assert.doesNotMatch(cleaned, /Internal chain of thought/)
  assert.doesNotMatch(cleaned, /do not read raw code/)
  assert.doesNotMatch(cleaned, /tool_call/)
  assert.doesNotMatch(cleaned, /https:\/\/example\.com/)
  assert.match(cleaned, /Summary/)
  assert.match(cleaned, /Use dataclasses\.replace on VllmEngineConfig — see docs\./)
  assert.match(cleaned, /All done!/)
})

test('splits streamed sentences incrementally while protecting decimals, abbreviations, and identifiers', () => {
  const splitter = new SentenceStreamSplitter()

  assert.deepEqual(splitter.push('Set gpu_memory_utilization to 0.85 and '), [])
  assert.deepEqual(
    splitter.push('Set gpu_memory_utilization to 0.85 and call dataclasses.replace on VllmEngineConfig. Then '),
    ['Set gpu_memory_utilization to 0.85 and call dataclasses.replace on VllmEngineConfig.'],
  )
  assert.deepEqual(
    splitter.push(
      'Set gpu_memory_utilization to 0.85 and call dataclasses.replace on VllmEngineConfig. Then Dr. Smith checked e.g. 50.67 percent! Ready?',
    ),
    ['Then Dr. Smith checked e.g. 50.67 percent!'],
  )
  assert.equal(splitter.flush(), 'Ready?')
  assert.equal(splitter.flush(), null)
})

test('holds back unclosed fenced code blocks while streaming', () => {
  const splitter = new SentenceStreamSplitter()
  assert.deepEqual(splitter.push('Here is the fix. ```python\nfor i in range(10):'), ['Here is the fix.'])
  assert.deepEqual(
    splitter.push('Here is the fix. ```python\nfor i in range(10):\n    print(i)\n``` It runs in O(n). '),
    ['It runs in O(n).'],
  )
})

test('selects hosted voice when available and falls back to browser Kokoro otherwise', () => {
  assert.equal(defaultVoiceSelection(null), `kokoro:${BROWSER_KOKORO_VOICES[0].id}`)
  assert.equal(
    defaultVoiceSelection({
      tts: true,
      stt: false,
      tts_model: 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
      tts_backend: 'qwen3_tts',
      tts_streaming: true,
      sample_rate: 24000,
      default_voice: 'Ryan',
      voices: [{ id: 'Ryan', name: 'Ryan', language: 'English', description: '' }],
      stt_model: null,
    }),
    'hosted:Ryan',
  )
})

test('encodes 16 kHz mono Float32 samples into a valid RIFF WAV header', async () => {
  const samples = new Float32Array(1600)
  const blob = encodeWavBlob(samples, 16000)
  assert.equal(blob.type, 'audio/wav')
  const bytes = new Uint8Array(await blob.arrayBuffer())
  assert.equal(String.fromCharCode(...bytes.slice(0, 4)), 'RIFF')
  assert.equal(String.fromCharCode(...bytes.slice(8, 12)), 'WAVE')
  assert.equal(bytes.length, 44 + 1600 * 2)
})

test('negotiates iOS mp4 and Android webm recording formats and falls back to hosted STT on mobile', () => {
  const iosMime = selectRecordingMimeType((m) => m === 'audio/mp4')
  assert.equal(iosMime, 'audio/mp4')
  assert.equal(recordingFilenameForMime(iosMime), 'recording.m4a')

  const androidMime = selectRecordingMimeType((m) => m.startsWith('audio/webm'))
  assert.equal(androidMime, 'audio/webm;codecs=opus')
  assert.equal(recordingFilenameForMime(androidMime), 'recording.webm')

  const withStt = {
    tts: true,
    stt: true,
    tts_model: 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
    tts_backend: 'qwen3_tts',
    tts_streaming: true,
    sample_rate: 24000,
    default_voice: 'Ryan',
    voices: [],
    stt_model: 'openai/whisper-large-v3-turbo',
  }
  assert.equal(shouldAutoUseHostedStt(withStt, true, true), true)
  assert.equal(shouldAutoUseHostedStt(withStt, false, false), true)
  assert.equal(shouldAutoUseHostedStt(withStt, true, false), false)
  assert.equal(shouldAutoUseHostedStt({ ...withStt, stt: false }, false, true), false)
})

test('emits first clause early for low TTFA while protecting numeric commas and long-sentence streaming', () => {
  const splitter = new SentenceStreamSplitter()
  // Numeric comma (16,384) must NOT trigger a split, while a real clause comma after >=3 words DOES.
  assert.deepEqual(splitter.push('The budget is 16,384 '), [])
  assert.deepEqual(
    splitter.push('The budget is 16,384 tokens, and compaction keeps recent turns verbatim. '),
    ['The budget is 16,384 tokens,', 'and compaction keeps recent turns verbatim.'],
  )
  assert.equal(splitter.flush(), null)
})

test('defaultMaxTokensForContext picks 32768 for large context and clamps gracefully on smaller context', () => {
  assert.equal(defaultMaxTokensForContext(131072), 32768)
  assert.equal(defaultMaxTokensForContext(65536), 32768)
  assert.equal(defaultMaxTokensForContext(32768), 31744)
  assert.equal(defaultMaxTokensForContext(8192), 7168)
  assert.equal(defaultMaxTokensForContext(null), 32768)
})

test('VadStateMachine detects speech onset, barge-in with raised threshold, echo-tail guard, and tunable silence end', () => {
  const vad = new VadStateMachine({ silenceMs: 800, speechStartMs: 120, bargeInSpeechStartMs: 240 })
  // Quiet ambient frames adapt noise floor without triggering.
  assert.equal(vad.step(0.003, 0, false).kind, 'none')
  assert.equal(vad.step(0.004, 50, false).kind, 'none')

  // Normal laptop/phone speech (RMS ~0.025) triggers onset after >= 120 ms.
  assert.equal(vad.step(0.025, 100, false).kind, 'none')
  assert.equal(vad.step(0.025, 180, false).kind, 'none')
  const start = vad.step(0.025, 240, false)
  assert.deepEqual(start, { kind: 'speech_start', bargeIn: false })

  // Silence shorter than 800 ms does not end utterance; >= 800 ms ends it.
  assert.equal(vad.step(0.002, 500, false).kind, 'none')
  assert.equal(vad.step(0.002, 1200, false).kind, 'none')
  assert.deepEqual(vad.step(0.002, 1320, false), { kind: 'speech_end' })

  // During TTS playback, moderate speaker bleed does NOT trigger false barge-in, while loud speech does.
  assert.equal(vad.step(0.02, 2000, true).kind, 'none')
  assert.equal(vad.step(0.02, 2400, true).kind, 'none')
  assert.equal(vad.step(0.12, 2500, true).kind, 'none')
  assert.deepEqual(vad.step(0.12, 2760, true), { kind: 'speech_start', bargeIn: true })

  // When pauseWhileSpeaking is enabled, even loud audio during TTS is ignored.
  vad.reset()
  vad.configure({ pauseWhileSpeaking: true, silenceMs: 700 })
  assert.equal(vad.step(0.2, 3000, true).kind, 'none')
  assert.equal(vad.step(0.2, 3500, true).kind, 'none')
})
