import assert from 'node:assert/strict'
import test from 'node:test'

import { sanitizeForSpeech, SentenceStreamSplitter } from '../src/lib/speech_stream.ts'
import {
  BROWSER_KOKORO_VOICES,
  defaultVoiceSelection,
  encodeWavBlob,
  recordingFilenameForMime,
  selectRecordingMimeType,
  shouldAutoUseHostedStt,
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
