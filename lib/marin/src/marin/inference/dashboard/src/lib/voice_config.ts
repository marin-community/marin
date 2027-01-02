/** Pinned browser audio model identifiers, voice selection, and WAV encoding. */

import type { AudioVoiceInfo, ServingAudioInfo } from './types'

export const DEFAULT_MAX_TOKENS = 32768
const DEFAULT_PROMPT_HEADROOM = 1024

/** Pick default maxTokens (32,768), clamping gracefully only when served context minus headroom is smaller. */
export function defaultMaxTokensForContext(
  maxModelLen: number | null | undefined,
  promptHeadroom = DEFAULT_PROMPT_HEADROOM,
): number {
  if (!maxModelLen || maxModelLen <= 0) return DEFAULT_MAX_TOKENS
  const available = maxModelLen - promptHeadroom
  if (available >= DEFAULT_MAX_TOKENS) return DEFAULT_MAX_TOKENS
  return Math.max(256, available)
}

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
  /** End-of-utterance silence duration in milliseconds for hands-free VAD mode. */
  vadSilenceMs: number
  /** When true, pause VAD completely while TTS is playing instead of using a raised barge-in threshold. */
  vadPauseWhileSpeaking: boolean
}

export const VAD_SILENCE_OPTIONS_MS = [500, 700, 800, 900, 1200, 1500] as const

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
    vadSilenceMs: 800,
    vadPauseWhileSpeaking: false,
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

const PREFERRED_RECORDING_MIMES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/mp4',
  'audio/aac',
] as const

/** Pick the first MediaRecorder MIME type supported by this browser (webm/opus on Chrome/Android, mp4/aac on iOS Safari). */
export function selectRecordingMimeType(isTypeSupported?: (mime: string) => boolean): string {
  const check =
    isTypeSupported ??
    (typeof MediaRecorder !== 'undefined' && typeof MediaRecorder.isTypeSupported === 'function'
      ? (mime: string) => MediaRecorder.isTypeSupported(mime)
      : undefined)
  if (!check) return ''
  for (const mime of PREFERRED_RECORDING_MIMES) {
    try {
      if (check(mime)) return mime
    } catch {
      // Ignore probe errors from strict implementations.
    }
  }
  return ''
}

/** Return an upload filename extension matching the negotiated recording MIME type. */
export function recordingFilenameForMime(mimeType: string): string {
  const lower = mimeType.toLowerCase()
  if (lower.includes('mp4') || lower.includes('aac') || lower.includes('m4a')) return 'recording.m4a'
  if (lower.includes('webm')) return 'recording.webm'
  if (lower.includes('ogg')) return 'recording.ogg'
  return 'recording.wav'
}

export function isLikelyMobileDevice(): boolean {
  if (typeof window === 'undefined' || typeof navigator === 'undefined') return false
  const coarsePointer = Boolean(window.matchMedia?.('(pointer: coarse)').matches)
  const narrowViewport = window.innerWidth <= 768
  const mobileUa = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '')
  return mobileUa || (coarsePointer && narrowViewport)
}

/** Prefer hosted Whisper automatically on mobile phones or browsers without WebGPU when server STT is available. */
export function shouldAutoUseHostedStt(
  audioInfo: ServingAudioInfo | null | undefined,
  webGpuAvailable: boolean,
  isMobile: boolean,
): boolean {
  if (!audioInfo?.stt) return false
  return isMobile || !webGpuAvailable
}

export interface VadOptions {
  silenceMs?: number
  speechStartMs?: number
  bargeInSpeechStartMs?: number
  baseThreshold?: number
  noiseMultiplier?: number
  bargeInMultiplier?: number
  postTtsGuardMs?: number
  pauseWhileSpeaking?: boolean
  maxUtteranceMs?: number
}

export type VadEvent =
  | { kind: 'none' }
  | { kind: 'speech_start'; bargeIn: boolean }
  | { kind: 'speech_end' }

/** Adaptive speech-band voice activity detector with echo-tail guard and barge-in hysteresis. */
export class VadStateMachine {
  private silenceMs: number
  private speechStartMs: number
  private bargeInSpeechStartMs: number
  private baseThreshold: number
  private noiseMultiplier: number
  private bargeInMultiplier: number
  private postTtsGuardMs: number
  private pauseWhileSpeaking: boolean
  private maxUtteranceMs: number

  private state: 'idle' | 'speaking' = 'idle'
  private noiseFloor = 0.004
  private aboveSince: number | null = null
  private silentSince: number | null = null
  private speechStartedAt = 0
  private wasSpeaking = false
  private lastTtsEndedAt = -Infinity

  constructor(options: VadOptions = {}) {
    this.silenceMs = options.silenceMs ?? 800
    this.speechStartMs = options.speechStartMs ?? 120
    this.bargeInSpeechStartMs = options.bargeInSpeechStartMs ?? 260
    this.baseThreshold = options.baseThreshold ?? 0.01
    this.noiseMultiplier = options.noiseMultiplier ?? 2.8
    this.bargeInMultiplier = options.bargeInMultiplier ?? 3.2
    this.postTtsGuardMs = options.postTtsGuardMs ?? 250
    this.pauseWhileSpeaking = options.pauseWhileSpeaking ?? false
    this.maxUtteranceMs = options.maxUtteranceMs ?? 30000
  }

  configure(options: Pick<VadOptions, 'silenceMs' | 'pauseWhileSpeaking'>): void {
    if (options.silenceMs !== undefined) this.silenceMs = Math.max(300, Math.min(3000, options.silenceMs))
    if (options.pauseWhileSpeaking !== undefined) this.pauseWhileSpeaking = options.pauseWhileSpeaking
  }

  reset(): void {
    this.state = 'idle'
    this.aboveSince = null
    this.silentSince = null
    this.speechStartedAt = 0
  }

  isSpeakingUtterance(): boolean {
    return this.state === 'speaking'
  }

  step(rms: number, nowMs: number, ttsPlaying: boolean): VadEvent {
    if (this.wasSpeaking && !ttsPlaying) {
      this.lastTtsEndedAt = nowMs
    }
    this.wasSpeaking = ttsPlaying

    if (this.state === 'idle') {
      if (ttsPlaying && this.pauseWhileSpeaking) {
        this.aboveSince = null
        return { kind: 'none' }
      }
      if (!ttsPlaying && nowMs - this.lastTtsEndedAt < this.postTtsGuardMs) {
        this.aboveSince = null
        return { kind: 'none' }
      }

      const normalThreshold = Math.max(this.baseThreshold, this.noiseFloor * this.noiseMultiplier)
      const threshold = ttsPlaying ? normalThreshold * this.bargeInMultiplier : normalThreshold
      const onsetMs = ttsPlaying ? this.bargeInSpeechStartMs : this.speechStartMs

      if (rms >= threshold) {
        if (this.aboveSince === null) this.aboveSince = nowMs
        if (nowMs - this.aboveSince >= onsetMs) {
          this.state = 'speaking'
          this.speechStartedAt = nowMs
          this.silentSince = null
          this.aboveSince = null
          return { kind: 'speech_start', bargeIn: ttsPlaying }
        }
      } else {
        this.aboveSince = null
        if (!ttsPlaying) {
          // Asymmetric ambient noise floor adaptation: drop quickly in quiet rooms,
          // rise slowly so speech bursts never push the noise floor above human voice.
          const clamped = Math.min(rms, this.baseThreshold * 0.7)
          if (clamped < this.noiseFloor) {
            this.noiseFloor = this.noiseFloor * 0.85 + clamped * 0.15
          } else {
            this.noiseFloor = this.noiseFloor * 0.985 + clamped * 0.015
          }
        }
      }
      return { kind: 'none' }
    }

    // Active user utterance: wait for sustained silence (with hysteresis) or max length.
    const endThreshold = Math.max(this.baseThreshold * 0.65, this.noiseFloor * 1.8)
    if (nowMs - this.speechStartedAt >= this.maxUtteranceMs) {
      this.reset()
      return { kind: 'speech_end' }
    }
    if (rms < endThreshold) {
      if (this.silentSince === null) this.silentSince = nowMs
      if (nowMs - this.silentSince >= this.silenceMs) {
        this.reset()
        return { kind: 'speech_end' }
      }
    } else {
      this.silentSince = null
    }
    return { kind: 'none' }
  }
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
