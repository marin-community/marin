/** Browser voice runtime: WebGPU/hosted Whisper STT, resilient hands-free VAD,
 * and gapless pipelined TTS playback without mid-reply voice switching.
 *
 * Heavy browser runtimes (@huggingface/transformers and kokoro-js) are loaded lazily
 * on first use from pinned ESM CDN URLs so serve_dashboard.html stays single-file
 * and compact (~275 KiB) while pinning exact Hugging Face model revisions.
 */

import { requestSpeech, requestTranscription, SpeechHttpError } from './api'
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

export interface VoiceDebugTelemetry {
  handsFreeActive: boolean
  captureMode: 'worklet' | 'script_processor' | 'none'
  contextState: string
  vadStarts: number
  vadEnds: number
  utterancesEmitted: number
  autoSubmits: number
  recoveries: number
  lastRms: number
  hostedChunksPlayed: number
  kokoroChunksPlayed: number
  hostedRetries: number
  audioReconnects: number
  audioContextRecreations: number
  fallbackEvents: string[]
}

function getDebugTelemetry(): VoiceDebugTelemetry | null {
  if (typeof window === 'undefined') return null
  const win = window as unknown as { __marinVoiceDebug?: VoiceDebugTelemetry }
  if (!win.__marinVoiceDebug) {
    win.__marinVoiceDebug = {
      handsFreeActive: false,
      captureMode: 'none',
      contextState: 'closed',
      vadStarts: 0,
      vadEnds: 0,
      utterancesEmitted: 0,
      autoSubmits: 0,
      recoveries: 0,
      lastRms: 0,
      hostedChunksPlayed: 0,
      kokoroChunksPlayed: 0,
      hostedRetries: 0,
      audioReconnects: 0,
      audioContextRecreations: 0,
      fallbackEvents: [],
    }
  }
  return win.__marinVoiceDebug
}

export function recordAutoSubmitTelemetry(): void {
  const dbg = getDebugTelemetry()
  if (dbg) dbg.autoSubmits++
}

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
  onError?: (message: string) => void
}

const PRE_ROLL_SECONDS = 0.45
const VAD_WORKLET_NAME = 'marin-vad-capture'
// Dedicated real-time WebAudio worklet keeps capture alive across background tabs and main-thread stalls.
const VAD_WORKLET_SOURCE = `
class MarinVadCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(1024);
    this.offset = 0;
  }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input || input.length === 0) return true;
    let srcOffset = 0;
    while (srcOffset < input.length) {
      const take = Math.min(this.buf.length - this.offset, input.length - srcOffset);
      this.buf.set(input.subarray(srcOffset, srcOffset + take), this.offset);
      this.offset += take;
      srcOffset += take;
      if (this.offset >= this.buf.length) {
        const out = this.buf;
        this.buf = new Float32Array(1024);
        this.offset = 0;
        this.port.postMessage(out, [out.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('${VAD_WORKLET_NAME}', MarinVadCaptureProcessor);
`

/** Continuous hands-free microphone listener with AudioWorklet capture, sample-clock VAD,
 * raw audio pre-roll buffering, and automatic recovery across tab switches and track drops.
 */
export class HandsFreeListener {
  private stream: MediaStream | null = null
  private context: AudioContext | null = null
  private source: MediaStreamAudioSourceNode | null = null
  private workletNode: AudioWorkletNode | null = null
  private workletUrl: string | null = null
  private scriptProcessor: ScriptProcessorNode | null = null
  private sink: GainNode | null = null
  private vad: VadStateMachine
  private callbacks: HandsFreeCallbacks | null = null
  private preRollChunks: Float32Array[] = []
  private preRollSamples = 0
  private utteranceChunks: Float32Array[] = []
  private utteranceStartedAt = 0
  private sourceSampleRate = 48000
  private processedSamples = 0
  private lastFrameWallMs = 0
  private hpPrevIn = 0
  private hpPrevOut = 0
  private active = false
  private recovering = false
  private watchdogTimer: number | null = null
  private boundEnsureAlive = () => {
    void this.ensureAlive()
  }
  private boundContextStateChange = () => {
    const dbg = getDebugTelemetry()
    if (dbg && this.context) dbg.contextState = this.context.state
    if (this.active && this.context && this.context.state !== 'running') {
      void this.ensureAlive()
    }
  }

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
    this.processedSamples = 0
    this.hpPrevIn = 0
    this.hpPrevOut = 0
    this.vad.reset()

    // Create and resume AudioContext synchronously inside the user gesture (critical for Safari/WebKit)
    // BEFORE awaiting getUserMedia.
    const ctx = createAudioContext()
    this.context = ctx
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {})
    }
    ctx.addEventListener('statechange', this.boundContextStateChange)

    try {
      const stream = await this.acquireStream()
      if (this.context !== ctx) {
        // stop() was called while waiting for mic permission.
        stream.getTracks().forEach((t) => t.stop())
        return
      }
      await this.attachGraph(ctx, stream)
      this.active = true
      this.lastFrameWallMs = Date.now()
      this.installLifecycleHooks()
      const dbg = getDebugTelemetry()
      if (dbg) {
        dbg.handsFreeActive = true
        dbg.contextState = ctx.state
      }
    } catch (error) {
      this.stop()
      throw error
    }
  }

  private async acquireStream(): Promise<MediaStream> {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    for (const track of stream.getAudioTracks()) {
      track.addEventListener('ended', () => {
        if (this.active) {
          console.warn('[marin-voice] Microphone track ended while hands-free active; recovering stream')
          void this.recoverStream()
        }
      })
    }
    return stream
  }

  private teardownGraph(closeStream: boolean): void {
    if (this.workletNode) {
      this.workletNode.port.onmessage = null
      this.workletNode.disconnect()
      this.workletNode = null
    }
    if (this.scriptProcessor) {
      this.scriptProcessor.onaudioprocess = null
      this.scriptProcessor.disconnect()
      this.scriptProcessor = null
    }
    this.source?.disconnect()
    this.source = null
    this.sink?.disconnect()
    this.sink = null
    if (closeStream) {
      this.stream?.getTracks().forEach((t) => t.stop())
      this.stream = null
    }
  }

  private async attachGraph(ctx: AudioContext, stream: MediaStream): Promise<void> {
    this.teardownGraph(false)
    this.stream = stream
    this.sourceSampleRate = ctx.sampleRate
    if (ctx.state !== 'running') {
      await ctx.resume().catch(() => {})
    }
    const source = ctx.createMediaStreamSource(stream)
    this.source = source
    const sink = ctx.createGain()
    sink.gain.value = 0
    this.sink = sink

    const dbg = getDebugTelemetry()
    let usedWorklet = false
    if (typeof AudioWorkletNode !== 'undefined' && ctx.audioWorklet && typeof URL.createObjectURL === 'function') {
      try {
        if (!this.workletUrl) {
          this.workletUrl = URL.createObjectURL(new Blob([VAD_WORKLET_SOURCE], { type: 'application/javascript' }))
        }
        await ctx.audioWorklet.addModule(this.workletUrl)
        const worklet = new AudioWorkletNode(ctx, VAD_WORKLET_NAME, { numberOfInputs: 1, numberOfOutputs: 1 })
        worklet.port.onmessage = (event: MessageEvent<Float32Array>) => {
          if (event.data instanceof Float32Array) {
            this.handleAudioFrame(event.data)
          }
        }
        source.connect(worklet)
        worklet.connect(sink)
        sink.connect(ctx.destination)
        this.workletNode = worklet
        usedWorklet = true
        if (dbg) dbg.captureMode = 'worklet'
      } catch (err) {
        console.warn('[marin-voice] AudioWorklet setup failed; falling back to ScriptProcessorNode:', err)
      }
    }

    if (!usedWorklet) {
      const processor = ctx.createScriptProcessor(2048, 1, 1)
      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0)
        const copy = new Float32Array(input.length)
        copy.set(input)
        this.handleAudioFrame(copy)
      }
      source.connect(processor)
      processor.connect(sink)
      sink.connect(ctx.destination)
      this.scriptProcessor = processor
      if (dbg) dbg.captureMode = 'script_processor'
    }
  }

  private installLifecycleHooks(): void {
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.boundEnsureAlive)
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('focus', this.boundEnsureAlive)
      window.addEventListener('pageshow', this.boundEnsureAlive)
      window.addEventListener('pointerdown', this.boundEnsureAlive, { passive: true })
      this.watchdogTimer = window.setInterval(() => {
        if (!this.active) return
        const ctx = this.context
        const tracksDead = !this.stream || this.stream.getAudioTracks().every((t) => t.readyState !== 'live')
        const stalled = Date.now() - this.lastFrameWallMs > 2500
        if (tracksDead || !ctx || ctx.state !== 'running' || stalled) {
          void this.ensureAlive()
        }
      }, 1000)
    }
  }

  private removeLifecycleHooks(): void {
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.boundEnsureAlive)
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('focus', this.boundEnsureAlive)
      window.removeEventListener('pageshow', this.boundEnsureAlive)
      window.removeEventListener('pointerdown', this.boundEnsureAlive)
    }
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer)
      this.watchdogTimer = null
    }
  }

  /** Resume a suspended AudioContext or re-acquire a dropped mic stream after tab/background transitions. */
  async ensureAlive(): Promise<void> {
    if (!this.active || this.recovering) return
    const ctx = this.context
    const dbg = getDebugTelemetry()
    if (ctx && ctx.state !== 'running') {
      try {
        await ctx.resume()
        if (dbg) {
          dbg.recoveries++
          dbg.contextState = ctx.state
        }
      } catch {
        // Ignore; next user gesture or visibility transition will retry.
      }
    }
    const tracksDead = !this.stream || this.stream.getAudioTracks().every((t) => t.readyState !== 'live')
    if (tracksDead) {
      await this.recoverStream()
    }
  }

  private async recoverStream(): Promise<void> {
    if (!this.active || this.recovering || !this.context) return
    this.recovering = true
    try {
      const freshStream = await this.acquireStream()
      if (!this.active || !this.context) {
        freshStream.getTracks().forEach((t) => t.stop())
        return
      }
      await this.attachGraph(this.context, freshStream)
      this.lastFrameWallMs = Date.now()
      const dbg = getDebugTelemetry()
      if (dbg) {
        dbg.recoveries++
        dbg.contextState = this.context.state
      }
    } catch (err) {
      console.warn('[marin-voice] Failed to recover hands-free microphone stream:', err)
      this.callbacks?.onError?.('Microphone disconnected — click Auto to re-enable hands-free listening.')
    } finally {
      this.recovering = false
    }
  }

  /** Lightweight 1-pole ~100 Hz high-pass filter for VAD energy so DC offset and hum are ignored
   * while raw unfiltered PCM is preserved for Whisper STT accuracy.
   */
  private computeSpeechRms(frame: Float32Array): number {
    const rc = 1.0 / (2.0 * Math.PI * 100.0)
    const dt = 1.0 / Math.max(8000, this.sourceSampleRate)
    const alpha = rc / (rc + dt)
    let prevIn = this.hpPrevIn
    let prevOut = this.hpPrevOut
    let sum = 0
    for (let i = 0; i < frame.length; i++) {
      const x = frame[i]
      const y = alpha * (prevOut + x - prevIn)
      prevIn = x
      prevOut = y
      sum += y * y
    }
    this.hpPrevIn = prevIn
    this.hpPrevOut = prevOut
    return Math.sqrt(sum / Math.max(1, frame.length))
  }

  private handleAudioFrame(rawFrame: Float32Array): void {
    if (!this.active || !this.callbacks) return
    this.lastFrameWallMs = Date.now()
    this.processedSamples += rawFrame.length
    const sampleClockMs = (this.processedSamples / this.sourceSampleRate) * 1000
    const rms = this.computeSpeechRms(rawFrame)
    const dbg = getDebugTelemetry()
    if (dbg) dbg.lastRms = rms
    this.callbacks.onLevel?.(rms)

    if (this.callbacks.isSuspended?.()) {
      if (this.vad.isSpeakingUtterance()) {
        this.vad.reset()
        this.utteranceChunks = []
      }
      return
    }

    const maxPreRollSamples = Math.round(this.sourceSampleRate * PRE_ROLL_SECONDS)
    const ttsPlaying = this.callbacks.isTtsSpeaking()
    const ev = this.vad.step(rms, sampleClockMs, ttsPlaying)

    if (ev.kind === 'speech_start') {
      if (dbg) dbg.vadStarts++
      this.utteranceStartedAt = Date.now()
      this.utteranceChunks = [...this.preRollChunks, rawFrame]
      this.preRollChunks = []
      this.preRollSamples = 0
      this.callbacks.onSpeechStart(ev.bargeIn)
      return
    }

    if (ev.kind === 'speech_end') {
      if (dbg) {
        dbg.vadEnds++
        dbg.utterancesEmitted++
      }
      this.utteranceChunks.push(rawFrame)
      const raw = concatFloat32(this.utteranceChunks)
      this.utteranceChunks = []
      const pcm16k = resampleMono(raw, this.sourceSampleRate, TARGET_STT_SAMPLE_RATE)
      const durationMs = Math.max(
        Date.now() - this.utteranceStartedAt,
        Math.round((pcm16k.length / TARGET_STT_SAMPLE_RATE) * 1000),
      )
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
      this.utteranceChunks.push(rawFrame)
    } else {
      this.preRollChunks.push(rawFrame)
      this.preRollSamples += rawFrame.length
      while (this.preRollSamples > maxPreRollSamples && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift()!
        this.preRollSamples -= dropped.length
      }
    }
  }

  stop(): void {
    this.active = false
    this.recovering = false
    this.callbacks = null
    this.removeLifecycleHooks()
    this.vad.reset()
    this.teardownGraph(true)
    const ctx = this.context
    this.context = null
    if (ctx) {
      ctx.removeEventListener('statechange', this.boundContextStateChange)
      void ctx.close().catch(() => {})
    }
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl)
      this.workletUrl = null
    }
    this.preRollChunks = []
    this.preRollSamples = 0
    this.utteranceChunks = []
    const dbg = getDebugTelemetry()
    if (dbg) {
      dbg.handsFreeActive = false
      dbg.captureMode = 'none'
      dbg.contextState = 'closed'
    }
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
    console.warn('[marin-voice] Browser Whisper failed; falling back to hosted Whisper:', err)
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

type AudioPayload =
  | { kind: 'pcm_stream'; response: Response; sampleRate: number }
  | { kind: 'wav_bytes'; data: ArrayBuffer }
  | { kind: 'float_pcm'; samples: Float32Array; sampleRate: number }

interface PendingChunk {
  text: string
  generation: number
  voiceSelection: string
  audioInfo: ServingAudioInfo | null | undefined
  baseUrl?: string
  controller: AbortController | null
  audioPromise: Promise<AudioPayload | null> | null
}

const MAX_INFLIGHT_SYNTH = 2
const HOSTED_RETRY_DELAYS_MS = [250, 600, 1200, 2000] as const
const STREAM_CHUNK_TIMEOUT_MS = 12000
const CONTEXT_RESUME_TIMEOUT_MS = 1500
const MAX_MID_STREAM_RETRIES = 2

function isRetryableSpeechError(error: unknown): boolean {
  if (error instanceof SpeechHttpError) {
    return (
      error.status === 429 ||
      error.status === 500 ||
      error.status === 502 ||
      error.status === 503 ||
      error.status === 504
    )
  }
  return error instanceof TypeError || (error instanceof Error && /timeout|stalled|network|stream/i.test(error.message))
}

function raceWithTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs)
    promise.then(
      (val) => {
        window.clearTimeout(timer)
        resolve(val)
      },
      (err) => {
        window.clearTimeout(timer)
        reject(err)
      },
    )
  })
}

function sleepWithAbort(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'))
      return
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = () => {
      window.clearTimeout(timer)
      reject(new DOMException('Aborted', 'AbortError'))
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/** Ordered, barge-in-safe, self-healing TTS queue with bounded prefetch pipelining,
 * gapless WebAudio scheduling, automatic AudioContext recreation on close/suspend,
 * mid-stream retry on worker restarts, and strict voice consistency (never switches
 * from hosted model voice to a browser/robot voice mid-reply).
 */
export class VoicePlaybackQueue {
  private context: AudioContext | null = null
  private generation = 0
  private activeDrainGen: number | null = null
  private queue: PendingChunk[] = []
  private inflightCount = 0
  private activeControllers = new Set<AbortController>()
  private activeNodes = new Set<AudioBufferSourceNode>()
  private pendingWaiters = new Set<() => void>()
  private nextStartTime = 0
  private lastScheduledEnd: Promise<void> = Promise.resolve()
  private watchdogTimer: number | null = null
  private reconnecting = false
  private replyBackend: 'hosted' | 'kokoro' | null = null
  private hostedPlayedInReply = false
  private onSpeakingChange?: (speaking: boolean) => void
  private onStatusChange?: (status: string) => void
  private onFallback?: (reason: string) => void
  private onReconnectingChange?: (reconnecting: boolean) => void

  constructor(callbacks?: {
    onSpeakingChange?: (speaking: boolean) => void
    onStatusChange?: (status: string) => void
    onFallback?: (reason: string) => void
    onReconnectingChange?: (reconnecting: boolean) => void
  }) {
    this.onSpeakingChange = callbacks?.onSpeakingChange
    this.onStatusChange = callbacks?.onStatusChange
    this.onFallback = callbacks?.onFallback
    this.onReconnectingChange = callbacks?.onReconnectingChange
  }

  private setReconnecting(active: boolean): void {
    if (this.reconnecting === active) return
    this.reconnecting = active
    this.onReconnectingChange?.(active)
  }

  private resolvePendingWaiters(): void {
    for (const resolve of this.pendingWaiters) {
      resolve()
    }
    this.pendingWaiters.clear()
  }

  private startWatchdog(): void {
    if (this.watchdogTimer !== null || typeof window === 'undefined') return
    this.watchdogTimer = window.setInterval(() => {
      if (this.activeDrainGen === null && this.queue.length === 0) {
        this.stopWatchdog()
        return
      }
      const ctx = this.context
      if (ctx && ctx.state !== 'running') {
        void this.ensureRunningContext(true)
      }
    }, 2500)
  }

  private stopWatchdog(): void {
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer)
      this.watchdogTimer = null
    }
  }

  /** Lock voice backend at the start of a reply so playback never switches voices mid-reply. */
  beginReply(voiceSelection: string, audioInfo: ServingAudioInfo | null | undefined): void {
    this.hostedPlayedInReply = false
    this.setReconnecting(false)
    if (voiceSelection.startsWith('hosted:')) {
      if (audioInfo?.tts) {
        this.replyBackend = 'hosted'
      } else {
        this.replyBackend = 'kokoro'
        this.reportFallback('Hosted TTS unavailable up front; falling back to browser Kokoro-82M for this reply.')
      }
    } else {
      this.replyBackend = 'kokoro'
    }
  }

  private reportFallback(reason: string): void {
    console.warn(`[marin-voice] ${reason}`)
    const dbg = getDebugTelemetry()
    if (dbg) dbg.fallbackEvents.push(reason)
    this.onFallback?.(reason)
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
      const wasClosed = this.context !== null
      this.context = createAudioContext()
      this.nextStartTime = 0
      if (wasClosed) {
        const dbg = getDebugTelemetry()
        if (dbg) dbg.audioContextRecreations++
      }
    }
    if (this.context.state === 'suspended') {
      void this.context.resume()
    }
    return this.context
  }

  /** Ensure AudioContext is actively running, recreating it if closed or stuck suspended. */
  private async ensureRunningContext(isRecovery = false): Promise<AudioContext> {
    const dbg = getDebugTelemetry()
    let ctx = this.ensureContext()
    if (ctx.state === 'running') return ctx
    if (isRecovery) {
      this.setReconnecting(true)
      if (dbg) dbg.audioReconnects++
    }
    try {
      await raceWithTimeout(ctx.resume(), CONTEXT_RESUME_TIMEOUT_MS, 'AudioContext.resume')
    } catch {
      // Fall through to recreation below if resume hung or threw.
    }
    const stateAfterResume = ctx.state as AudioContextState
    if (stateAfterResume !== 'running') {
      console.warn(`[marin-voice] AudioContext stuck in state=${stateAfterResume}; recreating AudioContext`)
      const stale = ctx
      this.context = null
      this.nextStartTime = 0
      void stale.close().catch(() => {})
      ctx = createAudioContext()
      this.context = ctx
      if (dbg) {
        dbg.audioContextRecreations++
        dbg.audioReconnects++
      }
      this.setReconnecting(true)
      try {
        await raceWithTimeout(ctx.resume(), CONTEXT_RESUME_TIMEOUT_MS, 'AudioContext.resume(recreated)')
      } catch {
        // Proceed; scheduling will retry on next gesture if autoplay policy intervened.
      }
    }
    return ctx
  }

  /** Queue one clause/sentence; pipelines at most MAX_INFLIGHT_SYNTH concurrent fetches ahead of playback. */
  enqueue(
    sentence: string,
    voiceSelection: string,
    audioInfo: ServingAudioInfo | null | undefined,
    baseUrl?: string,
  ): void {
    const trimmed = sentence.trim()
    if (!trimmed) return
    if (this.replyBackend === null) {
      this.beginReply(voiceSelection, audioInfo)
    }
    const gen = this.generation
    this.queue.push({
      text: trimmed,
      generation: gen,
      voiceSelection,
      audioInfo,
      baseUrl,
      controller: null,
      audioPromise: null,
    })
    this.pumpPrefetch()
    this.startWatchdog()
    if (this.activeDrainGen !== gen) {
      void this.drain(gen)
    }
  }

  /** Immediately stop all playback and abort pending TTS requests (barge-in). */
  stop(): void {
    this.generation++
    // Clear activeDrainGen immediately so a new turn can NEVER be blocked by an interrupted drain().
    this.activeDrainGen = null
    this.queue = []
    this.inflightCount = 0
    this.replyBackend = null
    this.hostedPlayedInReply = false
    this.stopWatchdog()
    this.setReconnecting(false)
    for (const controller of this.activeControllers) controller.abort()
    this.activeControllers.clear()
    for (const node of this.activeNodes) {
      try {
        node.onended = null
        node.stop()
        node.disconnect()
      } catch {
        // Ignore already-stopped nodes.
      }
    }
    this.activeNodes.clear()
    this.resolvePendingWaiters()
    this.nextStartTime = 0
    this.lastScheduledEnd = Promise.resolve()
    this.onSpeakingChange?.(false)
    this.onStatusChange?.('')
  }

  private pumpPrefetch(): void {
    for (const item of this.queue) {
      if (this.inflightCount >= MAX_INFLIGHT_SYNTH) break
      if (item.audioPromise !== null || item.generation !== this.generation) continue
      this.startItemFetch(item)
    }
  }

  private startItemFetch(item: PendingChunk): void {
    const controller = new AbortController()
    item.controller = controller
    this.activeControllers.add(controller)
    this.inflightCount++
    item.audioPromise = this.fetchAudioForChunk(item, controller.signal).catch((error) => {
      if (controller.signal.aborted || item.generation !== this.generation) return null
      console.error('[marin-voice] TTS synthesis failed unexpectedly:', error)
      return null
    })
  }

  private releaseFetchSlot(item: PendingChunk): void {
    if (item.controller) {
      this.activeControllers.delete(item.controller)
      item.controller = null
    }
    this.inflightCount = Math.max(0, this.inflightCount - 1)
    this.pumpPrefetch()
  }

  private async fetchHostedWithRetry(item: PendingChunk, signal: AbortSignal): Promise<AudioPayload> {
    const voice = item.voiceSelection.startsWith('hosted:')
      ? item.voiceSelection.slice('hosted:'.length)
      : item.audioInfo?.default_voice || undefined
    const useStream = Boolean(item.audioInfo?.tts_streaming)
    const dbg = getDebugTelemetry()

    for (let attempt = 0; attempt <= HOSTED_RETRY_DELAYS_MS.length; attempt++) {
      try {
        const response = await requestSpeech(
          item.text,
          { voice, responseFormat: useStream ? 'pcm' : 'wav' },
          signal,
          item.baseUrl,
        )
        if (useStream && response.body) {
          const srHeader = Number(response.headers.get('x-audio-sample-rate')) || item.audioInfo?.sample_rate || 24000
          return { kind: 'pcm_stream', response, sampleRate: srHeader }
        }
        return { kind: 'wav_bytes', data: await response.arrayBuffer() }
      } catch (error) {
        if (signal.aborted || item.generation !== this.generation) throw error
        const canRetry = attempt < HOSTED_RETRY_DELAYS_MS.length && isRetryableSpeechError(error)
        if (!canRetry) throw error
        if (dbg) {
          dbg.hostedRetries++
          if (this.hostedPlayedInReply) dbg.audioReconnects++
        }
        if (this.hostedPlayedInReply) {
          this.setReconnecting(true)
        }
        const retryAfter = error instanceof SpeechHttpError ? error.retryAfterMs : null
        const delayMs = retryAfter ?? HOSTED_RETRY_DELAYS_MS[attempt]
        console.warn(`[marin-voice] Hosted TTS attempt ${attempt + 1} failed; retrying in ${delayMs}ms:`, error)
        await sleepWithAbort(delayMs, signal)
      }
    }
    throw new Error('Hosted TTS retries exhausted')
  }

  private async fetchKokoroAudio(item: PendingChunk, signal: AbortSignal): Promise<AudioPayload> {
    const voice = item.voiceSelection.startsWith('kokoro:')
      ? item.voiceSelection.slice('kokoro:'.length)
      : BROWSER_KOKORO_VOICES[0].id
    const kokoro = await getKokoroTts((status) => this.onStatusChange?.(status))
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError')
    this.onStatusChange?.('')
    const raw = await kokoro.generate(item.text, { voice })
    const samples = raw.audio instanceof Float32Array ? raw.audio : new Float32Array(raw.audio)
    const sampleRate = Number(raw.sampling_rate) || 24000
    return { kind: 'float_pcm', samples, sampleRate }
  }

  private async fetchAudioForChunk(item: PendingChunk, signal: AbortSignal): Promise<AudioPayload | null> {
    if (this.replyBackend === 'hosted' && item.audioInfo?.tts) {
      try {
        return await this.fetchHostedWithRetry(item, signal)
      } catch (error) {
        if (signal.aborted || item.generation !== this.generation) return null
        if (!this.hostedPlayedInReply) {
          // Whole-reply fallback ONLY when hosted TTS fails before any hosted audio has played.
          this.replyBackend = 'kokoro'
          this.setReconnecting(false)
          this.reportFallback(
            `Hosted TTS failed before first audio (${error instanceof Error ? error.message : String(error)}); falling back to browser Kokoro-82M for this reply.`,
          )
          return this.fetchKokoroAudio(item, signal)
        }
        // Never switch to Kokoro or speechSynthesis mid-reply once the model voice has started.
        console.error(
          '[marin-voice] Hosted TTS chunk failed after retries mid-reply; skipping chunk to prevent mid-reply voice switch:',
          error,
        )
        return null
      }
    }
    return this.fetchKokoroAudio(item, signal)
  }

  private async drain(startGen: number): Promise<void> {
    this.activeDrainGen = startGen
    this.onSpeakingChange?.(true)
    try {
      while (startGen === this.generation) {
        while (this.queue.length > 0 && startGen === this.generation) {
          const item = this.queue.shift()!
          if (item.generation !== this.generation) continue
          if (!item.audioPromise) {
            this.startItemFetch(item)
          }
          // Kick off next chunk's synthesis immediately while we await/stream this chunk.
          this.pumpPrefetch()
          try {
            let payload = await item.audioPromise
            let streamRetry = 0
            while (payload && item.generation === this.generation) {
              try {
                await this.schedulePayload(payload, item.generation)
                this.setReconnecting(false)
                break
              } catch (streamErr) {
                if (item.generation !== this.generation) break
                const canRetryHosted =
                  this.replyBackend === 'hosted' &&
                  item.audioInfo?.tts &&
                  streamRetry < MAX_MID_STREAM_RETRIES
                if (!canRetryHosted) {
                  console.error('[marin-voice] Playback stream failed; moving to next chunk:', streamErr)
                  break
                }
                streamRetry++
                const dbg = getDebugTelemetry()
                if (dbg) {
                  dbg.hostedRetries++
                  dbg.audioReconnects++
                }
                this.setReconnecting(true)
                console.warn(
                  `[marin-voice] Hosted PCM stream interrupted mid-chunk (retry ${streamRetry}/${MAX_MID_STREAM_RETRIES}); reconnecting:`,
                  streamErr,
                )
                const retryCtrl = new AbortController()
                this.activeControllers.add(retryCtrl)
                try {
                  await sleepWithAbort(300 * streamRetry, retryCtrl.signal)
                  payload = await this.fetchHostedWithRetry(item, retryCtrl.signal)
                } catch (retryErr) {
                  console.error('[marin-voice] Hosted chunk reconnect failed:', retryErr)
                  payload = null
                } finally {
                  this.activeControllers.delete(retryCtrl)
                }
              }
            }
          } finally {
            this.releaseFetchSlot(item)
          }
        }
        if (startGen !== this.generation) break
        await this.lastScheduledEnd
        if (this.queue.length === 0 || startGen !== this.generation) break
      }
    } finally {
      if (this.activeDrainGen === startGen) {
        this.activeDrainGen = null
        this.stopWatchdog()
        this.setReconnecting(false)
        if (this.queue.length === 0 && startGen === this.generation) {
          this.nextStartTime = 0
          this.onSpeakingChange?.(false)
          this.onStatusChange?.('')
        }
      }
    }
  }

  /** Stream and schedule a chunk onto nextStartTime without blocking on speaker completion,
   * so the next chunk's audio is already queued in WebAudio before this chunk finishes playing.
   */
  private async schedulePayload(payload: AudioPayload, gen: number): Promise<void> {
    if (gen !== this.generation) return
    const ctx = await this.ensureRunningContext(false)
    if (gen !== this.generation) return
    const dbg = getDebugTelemetry()

    if (payload.kind === 'wav_bytes') {
      const buffer = await ctx.decodeAudioData(payload.data.slice(0))
      if (gen !== this.generation) return
      this.hostedPlayedInReply = true
      if (dbg) dbg.hostedChunksPlayed++
      this.lastScheduledEnd = this.scheduleBuffer(ctx, buffer, gen)
      return
    }

    if (payload.kind === 'float_pcm') {
      const buffer = ctx.createBuffer(1, payload.samples.length, payload.sampleRate)
      buffer.copyToChannel(new Float32Array(payload.samples), 0)
      if (dbg) dbg.kokoroChunksPlayed++
      this.lastScheduledEnd = this.scheduleBuffer(ctx, buffer, gen)
      return
    }

    if (payload.kind === 'pcm_stream' && payload.response.body) {
      const reader = payload.response.body.getReader()
      let leftover = new Uint8Array(0)
      let scheduledAny = false
      try {
        while (gen === this.generation) {
          const { done, value } = await raceWithTimeout(
            reader.read(),
            STREAM_CHUNK_TIMEOUT_MS,
            'PCM stream chunk read',
          )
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
          const liveCtx = await this.ensureRunningContext(true)
          if (gen !== this.generation) break
          const buffer = liveCtx.createBuffer(1, sampleCount, payload.sampleRate)
          buffer.copyToChannel(floats, 0)
          if (!scheduledAny) {
            scheduledAny = true
            this.hostedPlayedInReply = true
            if (dbg) dbg.hostedChunksPlayed++
          }
          this.lastScheduledEnd = this.scheduleBuffer(liveCtx, buffer, gen)
        }
        if (!scheduledAny && gen === this.generation) {
          throw new Error('PCM stream ended with zero audio samples')
        }
      } finally {
        reader.releaseLock()
      }
    }
  }

  private scheduleBuffer(ctx: AudioContext, buffer: AudioBuffer, gen: number): Promise<void> {
    if (gen !== this.generation) return Promise.resolve()
    const node = ctx.createBufferSource()
    node.buffer = buffer
    node.connect(ctx.destination)
    const now = ctx.currentTime
    const startAt = Math.max(now + 0.008, this.nextStartTime)
    this.nextStartTime = startAt + buffer.duration
    this.activeNodes.add(node)
    const expectedMs = Math.max(0, (startAt - now + buffer.duration) * 1000)
    return new Promise<void>((resolve) => {
      let settled = false
      const finish = () => {
        if (settled) return
        settled = true
        window.clearTimeout(guardTimer)
        this.pendingWaiters.delete(finish)
        this.activeNodes.delete(node)
        resolve()
      }
      // Safety timeout prevents a suspended/interrupted AudioContext from stalling the queue forever.
      const guardTimer = window.setTimeout(() => {
        if (settled) return
        if (gen === this.generation && ctx.state !== 'running') {
          console.warn('[marin-voice] Playback buffer stalled (AudioContext not running); recovering')
          void this.ensureRunningContext(true)
        }
        finish()
      }, Math.round(expectedMs + 2500))
      this.pendingWaiters.add(finish)
      node.onended = finish
      node.start(startAt)
    })
  }
}
