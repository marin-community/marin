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
  KOKORO_ESM_URL,
  KOKORO_MODEL_ID,
  KOKORO_MODEL_REVISION,
  TRANSFORMERS_ESM_URL,
  WHISPER_MODEL_ID,
  WHISPER_MODEL_REVISION,
  type SttBackendMode,
} from './voice_config'

export {
  BROWSER_KOKORO_VOICES,
  defaultVoiceSelection,
  encodeWavBlob,
  hasSavedVoiceSettings,
  KOKORO_MODEL_ID,
  KOKORO_MODEL_REVISION,
  loadVoiceSettings,
  saveVoiceSettings,
  WHISPER_MODEL_ID,
  WHISPER_MODEL_REVISION,
  type SttBackendMode,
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

/** Microphone recorder producing 16 kHz mono Float32 PCM and live RMS level for the UI meter. */
export class MicRecorder {
  private stream: MediaStream | null = null
  private context: AudioContext | null = null
  private processor: ScriptProcessorNode | null = null
  private source: MediaStreamAudioSourceNode | null = null
  private chunks: Float32Array[] = []
  private sourceSampleRate = 48000

  async start(onLevel?: (rms: number) => void): Promise<void> {
    this.chunks = []
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    })
    this.context = new AudioContext()
    this.sourceSampleRate = this.context.sampleRate
    this.source = this.context.createMediaStreamSource(this.stream)
    // ScriptProcessorNode works reliably inside single-file HTML pages (no separate AudioWorklet URL).
    this.processor = this.context.createScriptProcessor(4096, 1, 1)
    this.processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0)
      const copy = new Float32Array(input.length)
      copy.set(input)
      this.chunks.push(copy)
      if (onLevel) {
        let sum = 0
        for (let i = 0; i < copy.length; i++) sum += copy[i] * copy[i]
        onLevel(Math.sqrt(sum / copy.length))
      }
    }
    this.source.connect(this.processor)
    this.processor.connect(this.context.destination)
  }

  async stop(): Promise<Float32Array> {
    this.processor?.disconnect()
    this.source?.disconnect()
    this.stream?.getTracks().forEach((track) => track.stop())
    const ctx = this.context
    this.processor = null
    this.source = null
    this.stream = null
    this.context = null
    if (ctx) await ctx.close().catch(() => {})
    const raw = concatFloat32(this.chunks)
    this.chunks = []
    return resampleMono(raw, this.sourceSampleRate, TARGET_STT_SAMPLE_RATE)
  }

  cancel(): void {
    this.processor?.disconnect()
    this.source?.disconnect()
    this.stream?.getTracks().forEach((track) => track.stop())
    this.context?.close().catch(() => {})
    this.processor = null
    this.source = null
    this.stream = null
    this.context = null
    this.chunks = []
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
  pcm16k: Float32Array,
  mode: SttBackendMode,
  signal: AbortSignal,
  baseUrl?: string,
  onStatus?: (msg: string) => void,
): Promise<string> {
  if (pcm16k.length < TARGET_STT_SAMPLE_RATE * 0.15) return ''
  if (mode === 'hosted') {
    onStatus?.('Transcribing on server…')
    const wav = encodeWavBlob(pcm16k, TARGET_STT_SAMPLE_RATE)
    return requestTranscription(wav, 'recording.wav', signal, baseUrl)
  }
  const pipe = await getWhisperPipeline(onStatus)
  if (signal.aborted) throw new DOMException('Aborted', 'AbortError')
  onStatus?.('Transcribing…')
  const result = await pipe(pcm16k, { chunk_length_s: 30, stride_length_s: 5, return_timestamps: false })
  return typeof result?.text === 'string' ? result.text.trim() : ''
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

  private ensureContext(): AudioContext {
    if (!this.context || this.context.state === 'closed') {
      this.context = new AudioContext()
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
