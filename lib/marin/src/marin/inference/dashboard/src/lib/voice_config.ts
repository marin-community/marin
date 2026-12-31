/** Pinned browser audio model identifiers, voice selection, and WAV encoding. */

import type { AudioVoiceInfo, ServingAudioInfo } from './types'

export const WHISPER_MODEL_ID = 'onnx-community/whisper-large-v3-turbo'
export const WHISPER_MODEL_REVISION = '20ccdf3fb3c2a33b7f66a4da0ce50b4b1c2db0c0'

export const KOKORO_MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX'
export const KOKORO_MODEL_REVISION = '1939ad2a8e416c0acfeecc08a694d14ef25f2231'

export const TRANSFORMERS_ESM_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1/+esm'
export const KOKORO_ESM_URL = 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm'

const VOICE_SETTINGS_KEY = 'marin-serve:voice:v1'

export const BROWSER_KOKORO_VOICES: readonly AudioVoiceInfo[] = [
  { id: 'af_heart', name: 'Heart (Browser Kokoro)', language: 'English (US)', description: 'Warm American female (local ONNX)' },
  { id: 'af_bella', name: 'Bella (Browser Kokoro)', language: 'English (US)', description: 'Clear American female (local ONNX)' },
  { id: 'af_nova', name: 'Nova (Browser Kokoro)', language: 'English (US)', description: 'Bright American female (local ONNX)' },
  { id: 'am_adam', name: 'Adam (Browser Kokoro)', language: 'English (US)', description: 'Calm American male (local ONNX)' },
  { id: 'bf_emma', name: 'Emma (Browser Kokoro)', language: 'English (UK)', description: 'Clear British female (local ONNX)' },
]

export type SttBackendMode = 'browser' | 'hosted'

export interface VoiceSettings {
  speakReplies: boolean
  /** Format: "hosted:<voiceId>" or "kokoro:<voiceId>" */
  voiceId: string
  sttMode: SttBackendMode
  autoSendVoice: boolean
}

export function hasSavedVoiceSettings(): boolean {
  try {
    return localStorage.getItem(VOICE_SETTINGS_KEY) !== null
  } catch {
    return false
  }
}

export function loadVoiceSettings(): VoiceSettings {
  const defaults: VoiceSettings = {
    speakReplies: false,
    voiceId: '',
    sttMode: 'browser',
    autoSendVoice: true,
  }
  try {
    const raw = localStorage.getItem(VOICE_SETTINGS_KEY)
    return raw ? { ...defaults, ...JSON.parse(raw) } : defaults
  } catch {
    return defaults
  }
}

export function saveVoiceSettings(settings: VoiceSettings): void {
  try {
    localStorage.setItem(VOICE_SETTINGS_KEY, JSON.stringify(settings))
  } catch {
    // Ignore storage quota errors.
  }
}

export function defaultVoiceSelection(audioInfo: ServingAudioInfo | null | undefined): string {
  if (audioInfo?.tts && audioInfo.voices.length > 0) {
    const preferred = audioInfo.default_voice || audioInfo.voices[0].id
    return `hosted:${preferred}`
  }
  return `kokoro:${BROWSER_KOKORO_VOICES[0].id}`
}

/** Encode mono Float32 samples into a standard 16-bit PCM WAV Blob. */
export function encodeWavBlob(samples: Float32Array, sampleRate: number): Blob {
  const numSamples = samples.length
  const buffer = new ArrayBuffer(44 + numSamples * 2)
  const view = new DataView(buffer)
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i))
  }
  writeStr(0, 'RIFF')
  view.setUint32(4, 36 + numSamples * 2, true)
  writeStr(8, 'WAVE')
  writeStr(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeStr(36, 'data')
  view.setUint32(40, numSamples * 2, true)
  let offset = 44
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true)
    offset += 2
  }
  return new Blob([buffer], { type: 'audio/wav' })
}
