/** Browser voice runtime: WebGPU Whisper STT, hosted/Kokoro TTS playback, and barge-in.
 *
 * Heavy browser runtimes (@huggingface/transformers and kokoro-js) are loaded lazily
 * on first use from pinned ESM CDN URLs so serve_dashboard.html stays single-file
 * and compact (~250 KiB) while pinning exact Hugging Face model revisions.
 */

import { requestSpeech, requestTranscription } from './api'
import type { ServingAudioInfo } from './types'
import {
  BROWSER_KOKORO_VOICES,
  encodeWavBlob,
  isLikelyMobileDevice,
  KOKORO_ESM_URL,
  KOKORO_MODEL_ID,
  KOKORO_MODEL_REVISION,
  recordingFilenameForMime,
  selectRecordingMimeType,
  shouldAutoUseHostedStt,
  TRANSFORMERS_ESM_URL,
  VAD_SILENCE_OPTIONS_MS,
  VadStateMachine,
  WHISPER_MODEL_ID,
  WHISPER_MODEL_REVISION,
  type SttBackendMode,
  type VadOptions,
} from './voice_config'

export {
  BROWSER_KOKORO_VOICES,
  defaultVoiceSelection,
  encodeWavBlob,
  hasSavedVoiceSettings,
  isLikelyMobileDevice,
  KOKORO_MODEL_ID,
  KOKORO_MODEL_REVISION,
  loadVoiceSettings,
  recordingFilenameForMime,
  saveVoiceSettings,
  selectRecordingMimeType,
  shouldAutoUseHostedStt,
  VAD_SILENCE_OPTIONS_MS,
  VadStateMachine,
  WHISPER_MODEL_ID,
  WHISPER_MODEL_REVISION,
  type SttBackendMode,
  type VadOptions,
  type VoiceSettings,
} from './voice_config'

const TARGET_STT_SAMPLE_RATE = 16000

export function hasWebGpu(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator
}

async function importEsm(url: string): Promise<any> {
  // Use Function constructor to bypass bundler static analysis while keeping emit.mjs single-file clean.
  const loader = new Function('u', 'return import(u)') as (u: string) => Promise<any>
  return loader(url)
}

/** Linear resample mono Float32 audio from sourceRate to targetRate. */
function resampleMono(samples: Float32Array, sourceRate: number, targetRate: number): Float32Array {
  if (sourceRate === targetRate || samples.length === 0) return samples
  const ratio = sourceRate / targetRate
  const newLength = Math.max(1, Math.round(samples.length / ratio))
  const out = new Float32Array(newLength)
  for (let i = 0; i < newLength; i++) {
    const srcIdx = i * ratio
    const low = Math.floor(srcIdx)
    const high = Math.min(low + 1, samples.length - 1)
    const frac = srcIdx - low
    out[i] = samples[low] * (1 - frac) + samples[high] * frac
  }
  return out
}

function concatFloat32(chunks: Float32Array[]): Float32Array {
  const total = chunks.reduce((acc, c) => acc + c.length, 0)
  const out = new Float32Array(total)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.length
  }
  return out
}

export interface RecordedAudio {
  blob: Blob
  mimeType: string
  filename: string
  durationMs: number
  pcm16k?: Float32Array
}

function createAudioContext(): AudioContext {
  const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Ctor) throw new Error('Web Audio API is not supported in this browser.')
  return new Ctor()
}

async function decodeBlobTo16kMono(blob: Blob): Promise<Float32Array> {
  const ctx = createAudioContext()
  try {
    const arrayBuffer = await blob.arrayBuffer()
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0))
    const mono = audioBuffer.getChannelData(0)
    return resampleMono(mono, audioBuffer.sampleRate, TARGET_STT_SAMPLE_RATE)
  } finally {
    await ctx.close().catch(() => {})
  }
}

/** Cross-platform microphone recorder supporting iOS Safari (mp4/aac), Android Chrome (webm/opus), and desktop. */
export class MicRecorder {
  private stream: MediaStream | null = null
  private recorder: MediaRecorder | null = null
  private recordedBlobs: Blob[] = []
  private mimeType = ''
  private startedAt = 0
  private meterCtx: AudioContext | null = null
  private meterTimer: number | null = null
  private fallbackProcessor: ScriptProcessorNode | null = null
  private fallbackSource: MediaStreamAudioSourceNode | null = null
  private fallbackChunks: Float32Array[] = []
  private fallbackSampleRate = 48000

  async start(onLevel?: (rms: number) => void): Promise<void> {
    if (typeof window !== 'undefined' && window.isSecureContext === false) {
      throw new Error('Microphone access requires HTTPS (or localhost). Open this page over HTTPS.')
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone access requires a browser with MediaDevices support over HTTPS.')
    }
    this.recordedBlobs = []
    this.fallbackChunks = []
    this.startedAt = Date.now()
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })

    if (typeof MediaRecorder !== 'undefined') {
      const preferredMime = selectRecordingMimeType()
      const options: MediaRecorderOptions = preferredMime ? { mimeType: preferredMime } : {}
      const recorder = new MediaRecorder(this.stream, options)
      this.mimeType = recorder.mimeType || preferredMime || 'audio/mp4'
      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) this.recordedBlobs.push(event.data)
      }
      this.recorder = recorder
      recorder.start(250)
      if (onLevel) this.startLevelMeter(this.stream, onLevel)
      return
    }

    // Legacy fallback when MediaRecorder is unavailable.
    this.meterCtx = createAudioContext()
    this.fallbackSampleRate = this.meterCtx.sampleRate
    this.fallbackSource = this.meterCtx.createMediaStreamSource(this.stream)
    this.fallbackProcessor = this.meterCtx.createScriptProcessor(4096, 1, 1)
    this.fallbackProcessor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0)
      const copy = new Float32Array(input.length)
      copy.set(input)
      this.fallbackChunks.push(copy)
      if (onLevel) {
        let sum = 0
        for (let i = 0; i < copy.length; i++) sum += copy[i] * copy[i]
        onLevel(Math.sqrt(sum / copy.length))
      }
    }
    this.fallbackSource.connect(this.fallbackProcessor)
    this.fallbackProcessor.connect(this.meterCtx.destination)
  }

  private startLevelMeter(stream: MediaStream, onLevel: (rms: number) => void): void {
    try {
      const ctx = createAudioContext()
      this.meterCtx = ctx
      const source = ctx.createMediaStreamSource(stream)
      const analyser = ctx.createAnalyser()
      analyser.fftSize = 512
      source.connect(analyser)
      const buf = new Float32Array(analyser.fftSize)
      this.meterTimer = window.setInterval(() => {
        analyser.getFloatTimeDomainData(buf)
        let sum = 0
        for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i]
        onLevel(Math.sqrt(sum / buf.length))
      }, 80)
    } catch {
      // Level meter is best-effort; recording continues without it.
    }
  }

  private stopMeter(): void {
    if (this.meterTimer !== null) {
      window.clearInterval(this.meterTimer)
      this.meterTimer = null
    }
    this.fallbackProcessor?.disconnect()
    this.fallbackSource?.disconnect()
    this.fallbackProcessor = null
    this.fallbackSource = null
    const ctx = this.meterCtx
    this.meterCtx = null
    if (ctx) void ctx.close().catch(() => {})
  }

  async stop(): Promise<RecordedAudio> {
    const durationMs = Math.max(0, Date.now() - this.startedAt)
    const recorder = this.recorder
    this.recorder = null

    if (recorder) {
      await new Promise<void>((resolve) => {
        if (recorder.state === 'inactive') {
          resolve()
          return
        }
        recorder.onstop = () => resolve()
        recorder.onerror = () => resolve()
        try {
          recorder.stop()
        } catch {
          resolve()
        }
      })
      this.stopMeter()
      this.stream?.getTracks().forEach((track) => track.stop())
      this.stream = null
      const mimeType = recorder.mimeType || this.mimeType || 'audio/mp4'
      const blob = new Blob(this.recordedBlobs, { type: mimeType })
      this.recordedBlobs = []
      return {
        blob,
        mimeType,
        filename: recordingFilenameForMime(mimeType),
        durationMs,
      }
    }

    this.stopMeter()
    this.stream?.getTracks().forEach((track) => track.stop())
    this.stream = null
    const raw = concatFloat32(this.fallbackChunks)
    this.fallbackChunks = []
    const pcm16k = resampleMono(raw, this.fallbackSampleRate, TARGET_STT_SAMPLE_RATE)
    const wav = encodeWavBlob(pcm16k, TARGET_STT_SAMPLE_RATE)
    return {
      blob: wav,
      mimeType: 'audio/wav',
      filename: 'recording.wav',
      durationMs,
      pcm16k,
    }
  }

  cancel(): void {
    if (this.recorder && this.recorder.state !== 'inactive') {
      try {
        this.recorder.stop()
      } catch {
        // Ignore stop errors on cancel.
      }
    }
    this.recorder = null
    this.stopMeter()
    this.stream?.getTracks().forEach((track) => track.stop())
    this.stream = null
    this.recordedBlobs = []
    this.fallbackChunks = []
  }
}

export interface HandsFreeCallbacks {
  isTtsSpeaking: () => boolean
  isSuspended?: () => boolean
  onSpeechStart: (bargeIn: boolean) => void
  onUtterance: (recorded: RecordedAudio) => void
  onLevel?: (rms: number) => void
}

const PRE_ROLL_SECONDS = 0.4

/** Continuous hands-free microphone listener with speech-band VAD, pre-roll ring buffer, and echo protection. */
export class HandsFreeListener {
  private stream: MediaStream | null = null
  private context: AudioContext | null = null
  private source: MediaStreamAudioSourceNode | null = null
  private filter: BiquadFilterNode | null = null
  private processor: ScriptProcessorNode | null = null
  private vad: VadStateMachine
  private callbacks: HandsFreeCallbacks | null = null
  private preRollChunks: Float32Array[] = []
  private preRollSamples = 0
  private utteranceChunks: Float32Array[] = []
  private utteranceStartedAt = 0
  private sourceSampleRate = 48000
  private active = false

  constructor(options: VadOptions = {}) {
    this.vad = new VadStateMachine(options)
  }

  configure(options: Pick<VadOptions, 'silenceMs' | 'pauseWhileSpeaking'>): void {
    this.vad.configure(options)
  }

  isRunning(): boolean {
    return this.active
  }

  async start(callbacks: HandsFreeCallbacks): Promise<void> {
    if (this.active) return
    if (typeof window !== 'undefined' && window.isSecureContext === false) {
      throw new Error('Hands-free microphone access requires HTTPS (or localhost).')
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone access requires a browser with MediaDevices support over HTTPS.')
    }
    this.callbacks = callbacks
    this.preRollChunks = []
    this.preRollSamples = 0
    this.utteranceChunks = []
    this.vad.reset()

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    const ctx = createAudioContext()
    if (ctx.state === 'suspended') await ctx.resume().catch(() => {})
    this.context = ctx
    this.sourceSampleRate = ctx.sampleRate
    this.source = ctx.createMediaStreamSource(this.stream)
    // Band-pass around human speech (300–3400 Hz) so low rumble and fan hiss do not trigger VAD.
    this.filter = ctx.createBiquadFilter()
    this.filter.type = 'bandpass'
    this.filter.frequency.value = 1200
    this.filter.Q.value = 0.7
    this.processor = ctx.createScriptProcessor(2048, 1, 1)
    const maxPreRollSamples = Math.round(this.sourceSampleRate * PRE_ROLL_SECONDS)

    this.processor.onaudioprocess = (event) => {
      if (!this.active || !this.callbacks) return
      const input = event.inputBuffer.getChannelData(0)
      const copy = new Float32Array(input.length)
      copy.set(input)

      let sum = 0
      for (let i = 0; i < copy.length; i++) sum += copy[i] * copy[i]
      const rms = Math.sqrt(sum / copy.length)
      this.callbacks.onLevel?.(rms)

      if (this.callbacks.isSuspended?.()) {
        if (this.vad.isSpeakingUtterance()) {
          this.vad.reset()
          this.utteranceChunks = []
        }
        return
      }

      const nowMs = performance.now()
      const ttsPlaying = this.callbacks.isTtsSpeaking()
      const ev = this.vad.step(rms, nowMs, ttsPlaying)

      if (ev.kind === 'speech_start') {
        this.utteranceStartedAt = Date.now()
        this.utteranceChunks = [...this.preRollChunks, copy]
        this.preRollChunks = []
        this.preRollSamples = 0
        this.callbacks.onSpeechStart(ev.bargeIn)
        return
      }

      if (ev.kind === 'speech_end') {
        this.utteranceChunks.push(copy)
        const raw = concatFloat32(this.utteranceChunks)
        this.utteranceChunks = []
        const pcm16k = resampleMono(raw, this.sourceSampleRate, TARGET_STT_SAMPLE_RATE)
        const durationMs = Math.max(Date.now() - this.utteranceStartedAt, Math.round((pcm16k.length / TARGET_STT_SAMPLE_RATE) * 1000))
        const wav = encodeWavBlob(pcm16k, TARGET_STT_SAMPLE_RATE)
        this.callbacks.onUtterance({
          blob: wav,
          mimeType: 'audio/wav',
          filename: 'handsfree.wav',
          durationMs,
          pcm16k,
        })
        return
      }

      if (this.vad.isSpeakingUtterance()) {
        this.utteranceChunks.push(copy)
      } else {
        this.preRollChunks.push(copy)
        this.preRollSamples += copy.length
        while (this.preRollSamples > maxPreRollSamples && this.preRollChunks.length > 1) {
          const dropped = this.preRollChunks.shift()!
          this.preRollSamples -= dropped.length
        }
      }
    }

    this.source.connect(this.filter)
    this.filter.connect(this.processor)
    // Connect through a zero-gain node so ScriptProcessorNode ticks without echoing mic to speakers.
    const sink = ctx.createGain()
    sink.gain.value = 0
    this.processor.connect(sink)
    sink.connect(ctx.destination)
    this.active = true
  }

  stop(): void {
    this.active = false
    this.callbacks = null
    this.vad.reset()
    this.processor?.disconnect()
    this.filter?.disconnect()
    this.source?.disconnect()
    this.stream?.getTracks().forEach((track) => track.stop())
    const ctx = this.context
    this.processor = null
    this.filter = null
    this.source = null
    this.stream = null
    this.context = null
    this.preRollChunks = []
    this.preRollSamples = 0
    this.utteranceChunks = []
    if (ctx) void ctx.close().catch(() => {})
  }
}

let whisperPipePromise: Promise<any> | null = null

async function getWhisperPipeline(onStatus?: (msg: string) => void): Promise<any> {
  if (!whisperPipePromise) {
    whisperPipePromise = (async () => {
      onStatus?.('Loading Whisper large-v3-turbo…')
      const { pipeline } = await importEsm(TRANSFORMERS_ESM_URL)
      const useWebGpu = hasWebGpu()
      const device = useWebGpu ? 'webgpu' : 'wasm'
      const dtype = useWebGpu
        ? { encoder_model: 'fp32', decoder_model_merged: 'q4' }
        : 'q4'
      return pipeline('automatic-speech-recognition', WHISPER_MODEL_ID, {
        revision: WHISPER_MODEL_REVISION,
        device,
        dtype,
        progress_callback: (info: { status?: string; progress?: number }) => {
          if (info.status === 'progress' && typeof info.progress === 'number') {
            onStatus?.(`Loading Whisper (${Math.round(info.progress)}%)…`)
          }
        },
      })
    })().catch((err) => {
      whisperPipePromise = null
      throw err
    })
  }
  return whisperPipePromise
}

export async function transcribeAudio(
  recorded: RecordedAudio,
  mode: SttBackendMode,
  signal: AbortSignal,
  options: {
    baseUrl?: string
    hostedFallback?: boolean
    onStatus?: (msg: string) => void
  } = {},
): Promise<string> {
  const { baseUrl, hostedFallback = false, onStatus } = options
  if (recorded.durationMs < 150 || recorded.blob.size === 0) return ''

  const runHosted = async () => {
    onStatus?.('Transcribing on server…')
    return requestTranscription(recorded.blob, recorded.filename, signal, baseUrl)
  }

  if (mode === 'hosted') {
    return runHosted()
  }

  try {
    const pcm16k = recorded.pcm16k ?? (await decodeBlobTo16kMono(recorded.blob))
    if (pcm16k.length < TARGET_STT_SAMPLE_RATE * 0.15) return ''
    const pipe = await getWhisperPipeline(onStatus)
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError')
    onStatus?.('Transcribing…')
    const result = await pipe(pcm16k, { chunk_length_s: 30, stride_length_s: 5, return_timestamps: false })
    return typeof result?.text === 'string' ? result.text.trim() : ''
  } catch (err) {
    if (signal.aborted || !hostedFallback) throw err
    console.warn('Browser Whisper failed; falling back to hosted Whisper:', err)
    onStatus?.('Browser Whisper unavailable — using server Whisper…')
    return runHosted()
  }
}

let kokoroInstancePromise: Promise<any> | null = null

async function getKokoroTts(onStatus?: (msg: string) => void): Promise<any> {
  if (!kokoroInstancePromise) {
    kokoroInstancePromise = (async () => {
      onStatus?.('Loading browser Kokoro-82M…')
      const { KokoroTTS } = await importEsm(KOKORO_ESM_URL)
      const useWebGpu = hasWebGpu()
      try {
        return await KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
          revision: KOKORO_MODEL_REVISION,
          device: useWebGpu ? 'webgpu' : 'wasm',
          dtype: useWebGpu ? 'fp32' : 'q8',
        })
      } catch {
        return KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
          revision: KOKORO_MODEL_REVISION,
          device: 'wasm',
          dtype: 'q8',
        })
      }
    })().catch((err) => {
      kokoroInstancePromise = null
      throw err
    })
  }
  return kokoroInstancePromise
}

interface PendingSentence {
  text: string
  generation: number
  audioPromise: Promise<AudioPayload | null>
}

type AudioPayload =
  | { kind: 'pcm_stream'; response: Response; sampleRate: number }
  | { kind: 'wav_bytes'; data: ArrayBuffer }
  | { kind: 'float_pcm'; samples: Float32Array; sampleRate: number }
  | { kind: 'web_speech'; text: string }

/** Ordered, barge-in-safe TTS queue that pipelines synthesis and schedules gapless playback. */
export class VoicePlaybackQueue {
  private context: AudioContext | null = null
  private generation = 0
  private queue: PendingSentence[] = []
  private draining = false
  private activeControllers = new Set<AbortController>()
  private activeNodes = new Set<AudioBufferSourceNode>()
  private nextStartTime = 0
  private onSpeakingChange?: (speaking: boolean) => void
  private onStatusChange?: (status: string) => void

  constructor(callbacks?: {
    onSpeakingChange?: (speaking: boolean) => void
    onStatusChange?: (status: string) => void
  }) {
    this.onSpeakingChange = callbacks?.onSpeakingChange
    this.onStatusChange = callbacks?.onStatusChange
  }

  /** Unlock WebAudio synchronously inside the first user tap/click (required by iOS Safari & Android Chrome). */
  unlock(): void {
    try {
      const ctx = this.ensureContext()
      if (ctx.state === 'suspended') {
        void ctx.resume()
      }
      const silent = ctx.createBuffer(1, 1, ctx.sampleRate)
      const src = ctx.createBufferSource()
      src.buffer = silent
      src.connect(ctx.destination)
      src.start(0)
    } catch {
      // Ignore unlock failures on non-browser environments.
    }
  }

  private ensureContext(): AudioContext {
    if (!this.context || this.context.state === 'closed') {
      this.context = createAudioContext()
    }
    if (this.context.state === 'suspended') {
      void this.context.resume()
    }
    return this.context
  }

  /** Queue one completed sentence; immediately starts synthesizing it in parallel with playback. */
  enqueue(
    sentence: string,
    voiceSelection: string,
    audioInfo: ServingAudioInfo | null | undefined,
    baseUrl?: string,
  ): void {
    const trimmed = sentence.trim()
    if (!trimmed) return
    const gen = this.generation
    const controller = new AbortController()
    this.activeControllers.add(controller)

    const audioPromise = this.fetchAudio(trimmed, voiceSelection, audioInfo, controller.signal, baseUrl)
      .catch((error) => {
        if (controller.signal.aborted || gen !== this.generation) return null
        console.warn('TTS synthesis failed for sentence:', error)
        return { kind: 'web_speech', text: trimmed } as AudioPayload
      })
      .finally(() => {
        this.activeControllers.delete(controller)
      })

    this.queue.push({ text: trimmed, generation: gen, audioPromise })
    if (!this.draining) {
      void this.drain()
    }
  }

  /** Immediately stop all playback and abort pending TTS requests (barge-in). */
  stop(): void {
    this.generation++
    this.queue = []
    for (const controller of this.activeControllers) controller.abort()
    this.activeControllers.clear()
    for (const node of this.activeNodes) {
      try {
        node.stop()
        node.disconnect()
      } catch {
        // Ignore already-stopped nodes.
      }
    }
    this.activeNodes.clear()
    this.nextStartTime = 0
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    this.onSpeakingChange?.(false)
    this.onStatusChange?.('')
  }

  private async fetchAudio(
    text: string,
    voiceSelection: string,
    audioInfo: ServingAudioInfo | null | undefined,
    signal: AbortSignal,
    baseUrl?: string,
  ): Promise<AudioPayload> {
    if (voiceSelection.startsWith('hosted:') && audioInfo?.tts) {
      const voice = voiceSelection.slice('hosted:'.length)
      const useStream = Boolean(audioInfo.tts_streaming)
      const response = await requestSpeech(
        text,
        { voice, responseFormat: useStream ? 'pcm' : 'wav' },
        signal,
        baseUrl,
      )
      if (useStream && response.body) {
        const srHeader = Number(response.headers.get('x-audio-sample-rate')) || audioInfo.sample_rate || 24000
        return { kind: 'pcm_stream', response, sampleRate: srHeader }
      }
      return { kind: 'wav_bytes', data: await response.arrayBuffer() }
    }

    if (voiceSelection.startsWith('kokoro:') || !audioInfo?.tts) {
      const voice = voiceSelection.startsWith('kokoro:')
        ? voiceSelection.slice('kokoro:'.length)
        : BROWSER_KOKORO_VOICES[0].id
      const kokoro = await getKokoroTts((status) => this.onStatusChange?.(status))
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError')
      this.onStatusChange?.('')
      const raw = await kokoro.generate(text, { voice })
      const samples = raw.audio instanceof Float32Array ? raw.audio : new Float32Array(raw.audio)
      const sampleRate = Number(raw.sampling_rate) || 24000
      return { kind: 'float_pcm', samples, sampleRate }
    }

    return { kind: 'web_speech', text }
  }

  private async drain(): Promise<void> {
    this.draining = true
    this.onSpeakingChange?.(true)
    try {
      while (this.queue.length > 0) {
        const item = this.queue.shift()!
        if (item.generation !== this.generation) continue
        const payload = await item.audioPromise
        if (!payload || item.generation !== this.generation) continue
        await this.playPayload(payload, item.generation)
      }
    } finally {
      this.draining = false
      if (this.queue.length === 0) {
        this.onSpeakingChange?.(false)
        this.onStatusChange?.('')
      }
    }
  }

  private async playPayload(payload: AudioPayload, gen: number): Promise<void> {
    if (gen !== this.generation) return
    if (payload.kind === 'web_speech') {
      if (typeof window === 'undefined' || !('speechSynthesis' in window)) return
      await new Promise<void>((resolve) => {
        const utterance = new SpeechSynthesisUtterance(payload.text)
        utterance.onend = () => resolve()
        utterance.onerror = () => resolve()
        window.speechSynthesis.speak(utterance)
      })
      return
    }

    const ctx = this.ensureContext()
    if (payload.kind === 'wav_bytes') {
      const buffer = await ctx.decodeAudioData(payload.data.slice(0))
      if (gen !== this.generation) return
      await this.scheduleBuffer(ctx, buffer, gen)
      return
    }

    if (payload.kind === 'float_pcm') {
      const buffer = ctx.createBuffer(1, payload.samples.length, payload.sampleRate)
      buffer.copyToChannel(new Float32Array(payload.samples), 0)
      await this.scheduleBuffer(ctx, buffer, gen)
      return
    }

    if (payload.kind === 'pcm_stream' && payload.response.body) {
      const reader = payload.response.body.getReader()
      let leftover = new Uint8Array(0)
      let lastEnded: Promise<void> = Promise.resolve()
      while (gen === this.generation) {
        const { done, value } = await reader.read()
        if (done) break
        if (!value || value.length === 0) continue
        const merged = new Uint8Array(leftover.length + value.length)
        merged.set(leftover, 0)
        merged.set(value, leftover.length)
        const evenLen = merged.length - (merged.length % 2)
        leftover = merged.slice(evenLen)
        if (evenLen === 0) continue
        const view = new DataView(merged.buffer, merged.byteOffset, evenLen)
        const sampleCount = evenLen / 2
        const floats = new Float32Array(sampleCount)
        for (let i = 0; i < sampleCount; i++) {
          floats[i] = view.getInt16(i * 2, true) / 32768.0
        }
        const buffer = ctx.createBuffer(1, sampleCount, payload.sampleRate)
        buffer.copyToChannel(floats, 0)
        lastEnded = this.scheduleBuffer(ctx, buffer, gen)
      }
      await lastEnded
    }
  }

  private scheduleBuffer(ctx: AudioContext, buffer: AudioBuffer, gen: number): Promise<void> {
    if (gen !== this.generation) return Promise.resolve()
    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(ctx.destination)
    const now = ctx.currentTime
    const startAt = Math.max(now + 0.01, this.nextStartTime)
    this.nextStartTime = startAt + buffer.duration
    this.activeNodes.add(node)
    return new Promise<void>((resolve) => {
      node.onended = () => {
        this.activeNodes.delete(node)
        resolve()
      }
      node.start(startAt)
    })
  }
}
