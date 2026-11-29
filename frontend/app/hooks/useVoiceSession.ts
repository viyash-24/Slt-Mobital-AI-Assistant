"use client";

/**
 * useVoiceSession — SLT-MOBITEL AI Voice Assistant
 *
 * Full-duplex Gemini Live bidirectional streaming:
 *  - 16 kHz PCM uplink via AudioWorklet with phase-continuous resampling
 *  - 24 kHz PCM downlink as binary WebSocket frames
 *  - Jitter-buffered smooth audio playback without artificial silence gaps
 *  - Synchronized, real-time transcripts for You (User) and Agent sections
 *  - Instant barge-in / interruption handling
 *  - Resilient connection lifecycle and resource cleanup
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { ChatSource } from "../types/chat";
import type { VoiceState } from "../components/AvatarView";

export type UseVoiceSessionOptions = {
  language: string;
};

const OUTPUT_SAMPLE_RATE = 24000;
const MAX_RECONNECT_ATTEMPTS = 4;
const RECONNECT_DELAY_MS = 450;
const BARGE_IN_RMS_THRESHOLD = 0.05;
const BARGE_IN_HOLD_FRAMES = 5;
const PRE_ROLL_FRAMES = 12;

const PLAYBACK_PROCESSOR_CODE = `
  const SOURCE_SAMPLE_RATE = 24000;
  const RING_CAPACITY = 24000 * 30;
  const INITIAL_PREBUFFER = 2880;  // 120ms jitter buffer
  const REBUFFER_THRESHOLD = 1920; // 80ms recovery if network stalls

  class PcmPlaybackProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._ring = new Float32Array(RING_CAPACITY);
      this._readIdx = 0;
      this._writeIdx = 0;
      this._available = 0;
      this._fracPhase = 0;
      this._buffering = true;
      this._prebufferTarget = INITIAL_PREBUFFER;
      this._turnComplete = false;
      this._turnEpoch = 0;
      this._drainedSent = false;
      this._lastSample = 0;

      this.port.onmessage = (event) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === "audio" && msg.samples) {
          const samples = msg.samples;
          this._turnComplete = false;
          this._drainedSent = false;
          if (samples.length >= RING_CAPACITY) {
            const start = samples.length - RING_CAPACITY;
            this._ring.set(samples.subarray(start), 0);
            this._readIdx = 0;
            this._writeIdx = 0;
            this._available = RING_CAPACITY;
            this._fracPhase = 0;
          } else {
            const overflow = this._available + samples.length - RING_CAPACITY;
            if (overflow > 0) {
              this._readIdx = (this._readIdx + overflow) % RING_CAPACITY;
              this._available -= overflow;
              this._fracPhase = 0;
            }
            const firstPart = Math.min(samples.length, RING_CAPACITY - this._writeIdx);
            this._ring.set(samples.subarray(0, firstPart), this._writeIdx);
            if (firstPart < samples.length) {
              this._ring.set(samples.subarray(firstPart), 0);
            }
            this._writeIdx = (this._writeIdx + samples.length) % RING_CAPACITY;
            this._available += samples.length;
          }
          if (this._buffering && this._available >= this._prebufferTarget) {
            this._buffering = false;
          }
        } else if (msg.type === "turn_complete") {
          this._turnComplete = true;
          this._turnEpoch = msg.epoch || 0;
          this._buffering = false;
          if (this._available === 0 && !this._drainedSent) {
            this._drainedSent = true;
            this.port.postMessage({ type: "drained", epoch: this._turnEpoch });
          }
        } else if (msg.type === "clear") {
          this._readIdx = 0;
          this._writeIdx = 0;
          this._available = 0;
          this._fracPhase = 0;
          this._buffering = true;
          this._prebufferTarget = INITIAL_PREBUFFER;
          this._turnComplete = false;
          this._drainedSent = false;
        }
      };
    }

    process(_inputs, outputs) {
      const output = outputs?.[0]?.[0];
      if (!output) return true;

      if (this._buffering) {
        if (this._turnComplete && this._available > 0) {
          this._buffering = false;
        } else {
          for (let i = 0; i < output.length; i++) {
            this._lastSample *= 0.85;
            if (Math.abs(this._lastSample) < 1e-5) this._lastSample = 0;
            output[i] = this._lastSample;
          }
          return true;
        }
      }

      const ratio = SOURCE_SAMPLE_RATE / sampleRate;
      let written = 0;

      if (Math.abs(ratio - 1.0) < 1e-4) {
        while (written < output.length && this._available > 0) {
          const s = this._ring[this._readIdx];
          this._readIdx = (this._readIdx + 1) % RING_CAPACITY;
          this._available--;
          this._lastSample = s;
          output[written++] = s;
        }
      } else {
        while (written < output.length && this._available > 0) {
          const s0 = this._ring[this._readIdx];
          const nextIdx = (this._readIdx + 1) % RING_CAPACITY;
          const s1 = this._available > 1 ? this._ring[nextIdx] : s0;
          const s = s0 + (s1 - s0) * this._fracPhase;
          this._lastSample = s;
          output[written++] = s;

          this._fracPhase += ratio;
          while (this._fracPhase >= 1.0 && this._available > 0) {
            this._fracPhase -= 1.0;
            this._readIdx = (this._readIdx + 1) % RING_CAPACITY;
            this._available--;
          }
        }
      }

      if (written < output.length) {
        for (let i = written; i < output.length; i++) {
          this._lastSample *= 0.85;
          if (Math.abs(this._lastSample) < 1e-5) this._lastSample = 0;
          output[i] = this._lastSample;
        }
        if (this._turnComplete) {
          this._buffering = true;
          this._prebufferTarget = INITIAL_PREBUFFER;
          if (!this._drainedSent) {
            this._drainedSent = true;
            this.port.postMessage({ type: "drained", epoch: this._turnEpoch });
          }
        } else {
          this._buffering = true;
          this._prebufferTarget = REBUFFER_THRESHOLD;
        }
      }

      return true;
    }
  }
  registerProcessor("pcm-playback-processor", PcmPlaybackProcessor);
`;

function getVoiceWebSocketUrl(
  sessionId: string,
  language: string
): string {
  const envApi = process.env.NEXT_PUBLIC_API_URL;

  if (!envApi) {
    throw new Error(
      "NEXT_PUBLIC_API_URL is not configured"
    );
  }

  const wsBase = envApi
    .replace(/^http/i, "ws")
    .replace(/\/+$/, "");

  const url = new URL(`${wsBase}/api/voice/live`);

  url.searchParams.set("session_id", sessionId);
  url.searchParams.set("language", language);

  return url.toString();
}


function decodeBase64Pcm(base64Data: string): ArrayBuffer {
  const binaryString = atob(base64Data);
  const bytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

export function useVoiceSession({ language = "EN" }: UseVoiceSessionOptions) {
  const [state, setState] = useState<VoiceState>("idle");
  const [statusMessage, setStatusMessage] = useState("Ready to Connect");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isMuted, setIsMuted] = useState(false);
  const [userTranscript, setUserTranscript] = useState("");
  const [assistantTranscript, setAssistantTranscript] = useState("");
  const [sources, setSources] = useState<ChatSource[]>([]);
  const [audioLevel, setAudioLevel] = useState(0);

  const isMutedRef = useRef(isMuted);
  const stateRef = useRef<VoiceState>(state);
  const wsRef = useRef<WebSocket | null>(null);
  const isClosingRef = useRef(false);
  const userEndedRef = useRef(false);
  const startLockRef = useRef(false);
  const connGenRef = useRef(0);
  const reconnectAttemptsRef = useRef(0);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const turnCompleteRef = useRef(true);
  const languageRef = useRef(language);
  const sessionIdRef = useRef<string>("");

  const micStreamRef = useRef<MediaStream | null>(null);
  const captureContextRef = useRef<AudioContext | null>(null);
  const micWorkletNodeRef = useRef<AudioWorkletNode | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);

  const playbackContextRef = useRef<AudioContext | null>(null);
  const playbackAnalyserRef = useRef<AnalyserNode | null>(null);
  const playbackWorkletNodeRef = useRef<AudioWorkletNode | null>(null);
  const playbackWorkletReadyRef = useRef(false);
  const playbackWorkletLoadingRef = useRef(false);
  const playbackWorkletFailedRef = useRef(false);
  const pendingWorkletSamplesRef = useRef<Float32Array[]>([]);
  const nextPlayTimeRef = useRef(0);
  const activeSourcesSetRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const playbackEpochRef = useRef(0);
  const drainTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const terminalErrorRef = useRef(false);
  const microphoneErrorRef = useRef(false);

  const pcmRemainderRef = useRef<Uint8Array | null>(null);
  const turnCompleteReceivedRef = useRef(true);
  const turnScheduledEndTimeRef = useRef(0);
  const bargeInFramesRef = useRef(0);
  const preRollBufferRef = useRef<ArrayBuffer[]>([]);

  const animFrameRef = useRef<number | null>(null);
  const isSpeakingRef = useRef(false);
  const isGreetingActiveRef = useRef(true);
  const lastLevelRef = useRef(0);
  const lastVisualizerUpdateRef = useRef(0);
  const scheduleReconnectRef = useRef<(generation: number) => void>(() => {});

  useEffect(() => {
    const unlockAudio = () => {
      if (playbackContextRef.current?.state === "suspended") {
        playbackContextRef.current.resume().catch(() => {});
      }
    };
    window.addEventListener("click", unlockAudio);
    window.addEventListener("keydown", unlockAudio);
    window.addEventListener("touchstart", unlockAudio);
    return () => {
      window.removeEventListener("click", unlockAudio);
      window.removeEventListener("keydown", unlockAudio);
      window.removeEventListener("touchstart", unlockAudio);
    };
  }, []);

  useEffect(() => {
    isMutedRef.current = isMuted;
    for (const track of micStreamRef.current?.getAudioTracks() ?? []) {
      track.enabled = !isMuted;
    }
  }, [isMuted]);

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  useEffect(() => {
    languageRef.current = language;
  }, [language]);

  const clearDrainTimer = useCallback(() => {
    if (drainTimerRef.current) {
      clearTimeout(drainTimerRef.current);
      drainTimerRef.current = null;
    }
  }, []);

  const finishPlaybackTurn = useCallback(
    (epoch: number) => {
      if (epoch !== playbackEpochRef.current) return;
      clearDrainTimer();
      isGreetingActiveRef.current = false;
      isSpeakingRef.current = false;
      bargeInFramesRef.current = 0;
      preRollBufferRef.current = [];
      if (stateRef.current === "speaking" || stateRef.current === "thinking") {
        setState("listening");
        setStatusMessage("Listening to you...");
      }
    },
    [clearDrainTimer]
  );

  const stopAllPlayback = useCallback(() => {
    playbackEpochRef.current += 1;
    clearDrainTimer();
    pcmRemainderRef.current = null;
    pendingWorkletSamplesRef.current = [];
    turnScheduledEndTimeRef.current = 0;
    turnCompleteReceivedRef.current = true;
    bargeInFramesRef.current = 0;
    preRollBufferRef.current = [];
    if (playbackWorkletNodeRef.current) {
      try {
        playbackWorkletNodeRef.current.port.postMessage({ type: "clear" });
      } catch {
        /* ignore */
      }
    }
    for (const source of activeSourcesSetRef.current) {
      try {
        source.onended = null;
        source.stop();
        source.disconnect();
      } catch {
        /* already finished */
      }
    }
    activeSourcesSetRef.current.clear();
    isSpeakingRef.current = false;
    isGreetingActiveRef.current = false;
    if (playbackContextRef.current) {
      nextPlayTimeRef.current = playbackContextRef.current.currentTime;
    } else {
      nextPlayTimeRef.current = 0;
    }
  }, [clearDrainTimer]);

  const closeSocket = useCallback(() => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    const socket = wsRef.current;
    wsRef.current = null;
    if (!socket) return;
    try {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "end" }));
      }
      socket.close();
    } catch {
      /* ignore */
    }
  }, []);

  const cleanupAudio = useCallback(() => {
    stopAllPlayback();

    if (animFrameRef.current) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = null;
    }

    if (micWorkletNodeRef.current) {
      micWorkletNodeRef.current.port.onmessage = null;
      micWorkletNodeRef.current.disconnect();
      micWorkletNodeRef.current = null;
    }

    if (scriptProcessorRef.current) {
      scriptProcessorRef.current.disconnect();
      scriptProcessorRef.current.onaudioprocess = null;
      scriptProcessorRef.current = null;
    }

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }

    if (captureContextRef.current) {
      captureContextRef.current.close().catch(() => {});
      captureContextRef.current = null;
    }

    if (playbackWorkletNodeRef.current) {
      playbackWorkletNodeRef.current.port.onmessage = null;
      playbackWorkletNodeRef.current.disconnect();
      playbackWorkletNodeRef.current = null;
    }
    playbackWorkletReadyRef.current = false;
    playbackWorkletLoadingRef.current = false;
    playbackWorkletFailedRef.current = false;

    if (playbackContextRef.current) {
      playbackContextRef.current.close().catch(() => {});
      playbackContextRef.current = null;
    }
    playbackAnalyserRef.current = null;
    micAnalyserRef.current = null;

    isClosingRef.current = true;
    closeSocket();
    setAudioLevel(0);
  }, [closeSocket, stopAllPlayback]);

  const startVisualizerLoop = useCallback(() => {
    const updateMeter = (timestamp: number) => {
      const elapsed = timestamp - lastVisualizerUpdateRef.current;

      if (elapsed >= 45) {
        lastVisualizerUpdateRef.current = timestamp;
        let rawLevel = 0;

        if (isSpeakingRef.current && playbackAnalyserRef.current) {
          const data = new Uint8Array(playbackAnalyserRef.current.frequencyBinCount);
          playbackAnalyserRef.current.getByteFrequencyData(data);
          let sum = 0;
          for (let i = 0; i < data.length; i++) sum += data[i];
          rawLevel = Math.min(1, (sum / data.length / 255) * 1.6);
        } else if (!isMutedRef.current && micAnalyserRef.current) {
          const data = new Uint8Array(micAnalyserRef.current.frequencyBinCount);
          micAnalyserRef.current.getByteFrequencyData(data);
          let sum = 0;
          for (let i = 0; i < data.length; i++) sum += data[i];
          rawLevel = Math.min(1, (sum / data.length / 255) * 2.0);
        }

        const smoothed = lastLevelRef.current * 0.35 + rawLevel * 0.65;
        lastLevelRef.current = smoothed;
        const effectiveLevel = smoothed < 0.03 ? 0 : Number(smoothed.toFixed(2));
        setAudioLevel((prev) => (prev === 0 && effectiveLevel === 0 ? prev : effectiveLevel));
      }

      animFrameRef.current = requestAnimationFrame(updateMeter);
    };

    if (!animFrameRef.current) {
      animFrameRef.current = requestAnimationFrame(updateMeter);
    }
  }, []);

  const prewarmPlaybackContext = useCallback(() => {
    if (playbackContextRef.current?.state === "closed") {
      playbackContextRef.current = null;
      playbackAnalyserRef.current = null;
      playbackWorkletNodeRef.current = null;
      playbackWorkletReadyRef.current = false;
      playbackWorkletLoadingRef.current = false;
      playbackWorkletFailedRef.current = false;
    }
    if (playbackContextRef.current) {
      if (playbackContextRef.current.state === "suspended") {
        playbackContextRef.current.resume().catch(() => {});
      }
      return;
    }
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    let ctx: AudioContext;
    try {
      ctx = new AudioCtx({ sampleRate: OUTPUT_SAMPLE_RATE, latencyHint: "interactive" });
    } catch {
      ctx = new AudioCtx({ latencyHint: "interactive" });
    }
    playbackContextRef.current = ctx;

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    playbackAnalyserRef.current = analyser;
    analyser.connect(ctx.destination);

    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }

    nextPlayTimeRef.current = ctx.currentTime;

    if (ctx.audioWorklet && !playbackWorkletLoadingRef.current && !playbackWorkletFailedRef.current) {
      playbackWorkletLoadingRef.current = true;
      const workletUri =
        "data:text/javascript;charset=utf-8," + encodeURIComponent(PLAYBACK_PROCESSOR_CODE);
      ctx.audioWorklet
        .addModule(workletUri)
        .then(() => {
          if (playbackContextRef.current !== ctx || ctx.state === "closed") {
            return;
          }
          const node = new AudioWorkletNode(ctx, "pcm-playback-processor");
          node.connect(analyser);
          node.port.onmessage = (event: MessageEvent<{ type?: string; epoch?: number }>) => {
            if (event.data?.type === "drained") {
              finishPlaybackTurn(event.data.epoch ?? playbackEpochRef.current);
            }
          };
          playbackWorkletNodeRef.current = node;
          playbackWorkletReadyRef.current = true;
          playbackWorkletLoadingRef.current = false;

          const pending = pendingWorkletSamplesRef.current;
          pendingWorkletSamplesRef.current = [];
          for (const chunk of pending) {
            node.port.postMessage({ type: "audio", samples: chunk }, [chunk.buffer]);
          }
          if (turnCompleteReceivedRef.current && pending.length > 0) {
            node.port.postMessage({ type: "turn_complete", epoch: playbackEpochRef.current });
          }
        })
        .catch(() => {
          playbackWorkletLoadingRef.current = false;
          playbackWorkletFailedRef.current = true;
          const pending = pendingWorkletSamplesRef.current;
          pendingWorkletSamplesRef.current = [];
          if (pending.length > 0 && playbackContextRef.current === ctx && ctx.state !== "closed") {
            let playAt = Math.max(ctx.currentTime + 0.12, nextPlayTimeRef.current);
            for (const chunk of pending) {
              const audioBuffer = ctx.createBuffer(1, chunk.length, OUTPUT_SAMPLE_RATE);
              audioBuffer.getChannelData(0).set(chunk);
              const source = ctx.createBufferSource();
              source.buffer = audioBuffer;
              source.connect(analyser);
              source.start(playAt);
              playAt += audioBuffer.duration;
              activeSourcesSetRef.current.add(source);
              source.onended = () => activeSourcesSetRef.current.delete(source);
            }
            nextPlayTimeRef.current = playAt;
            turnScheduledEndTimeRef.current = playAt;
          }
        });
    }
  }, [finishPlaybackTurn]);

  const playPcmBuffer = useCallback(
    (pcmBuffer: ArrayBuffer) => {
      try {
        if (!playbackContextRef.current) {
          prewarmPlaybackContext();
        }

        const ctx = playbackContextRef.current;
        if (!ctx || ctx.state === "closed") {
          playbackContextRef.current = null;
          playbackAnalyserRef.current = null;
          playbackWorkletNodeRef.current = null;
          playbackWorkletReadyRef.current = false;
          playbackWorkletLoadingRef.current = false;
          prewarmPlaybackContext();
        }
        const activeContext = playbackContextRef.current;
        if (!activeContext || activeContext.state === "closed") return;
        if (activeContext.state === "suspended") {
          activeContext.resume().catch(() => {});
        }

        // 1. Handle byte alignment across WebSocket message boundaries
        let bytes = new Uint8Array(pcmBuffer);
        if (pcmRemainderRef.current && pcmRemainderRef.current.length > 0) {
          const merged = new Uint8Array(pcmRemainderRef.current.length + bytes.length);
          merged.set(pcmRemainderRef.current, 0);
          merged.set(bytes, pcmRemainderRef.current.length);
          bytes = merged;
          pcmRemainderRef.current = null;
        }

        if (bytes.length % 2 !== 0) {
          pcmRemainderRef.current = bytes.slice(bytes.length - 1);
          bytes = bytes.subarray(0, bytes.length - 1);
        }

        if (bytes.length < 2) return;

        // 2. Convert 16-bit PCM to Float32 [-1.0, 1.0]
        let int16Samples: Int16Array;
        if (bytes.byteOffset % 2 === 0) {
          int16Samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2);
        } else {
          const aligned = bytes.slice().buffer;
          int16Samples = new Int16Array(aligned, 0, bytes.length / 2);
        }
        const float32 = new Float32Array(int16Samples.length);
        for (let i = 0; i < int16Samples.length; i++) {
          float32[i] = int16Samples[i] / 32768.0;
        }
        if (float32.length === 0) return;

        clearDrainTimer();
        turnCompleteReceivedRef.current = false;
        turnCompleteRef.current = false;

        if (!isSpeakingRef.current || stateRef.current !== "speaking") {
          isSpeakingRef.current = true;
          setState("speaking");
          setStatusMessage(
            isGreetingActiveRef.current
              ? "AI Assistant is greeting you..."
              : "AI Assistant is speaking..."
          );
        }

        const chunkDurationSec = float32.length / OUTPUT_SAMPLE_RATE;
        const now = activeContext.currentTime;
        if (nextPlayTimeRef.current < now) {
          nextPlayTimeRef.current = now + 0.12;
        }

        // 3. Route through AudioWorklet ring-buffer player for click-free, gapless playback
        if (playbackWorkletReadyRef.current && playbackWorkletNodeRef.current) {
          playbackWorkletNodeRef.current.port.postMessage(
            { type: "audio", samples: float32 },
            [float32.buffer]
          );
          nextPlayTimeRef.current += chunkDurationSec;
          turnScheduledEndTimeRef.current = nextPlayTimeRef.current;
          return;
        }

        if (playbackWorkletLoadingRef.current && !playbackWorkletFailedRef.current) {
          pendingWorkletSamplesRef.current.push(float32);
          nextPlayTimeRef.current += chunkDurationSec;
          turnScheduledEndTimeRef.current = nextPlayTimeRef.current;
          return;
        }

        // 4. Fallback: AudioBufferSourceNode scheduling if AudioWorklet is unavailable
        const audioBuffer = activeContext.createBuffer(1, float32.length, OUTPUT_SAMPLE_RATE);
        audioBuffer.getChannelData(0).set(float32);

        const source = activeContext.createBufferSource();
        source.buffer = audioBuffer;
        const analyser = playbackAnalyserRef.current!;
        source.connect(analyser);

        const epoch = playbackEpochRef.current;
        const playTime = nextPlayTimeRef.current;
        source.start(playTime);
        nextPlayTimeRef.current = playTime + audioBuffer.duration;
        turnScheduledEndTimeRef.current = nextPlayTimeRef.current;

        activeSourcesSetRef.current.add(source);

        source.onended = () => {
          if (epoch !== playbackEpochRef.current) return;
          activeSourcesSetRef.current.delete(source);
        };
      } catch (err) {
        console.error("Error playing audio chunk:", err);
      }
    },
    [clearDrainTimer, prewarmPlaybackContext]
  );

  const sendMicFrame = useCallback(
    (buffer: ArrayBuffer, rms: number) => {
      const ws = wsRef.current;
      if (isMutedRef.current || !ws || ws.readyState !== WebSocket.OPEN) return;

      // Echo-safe full-duplex barge-in:
      // While the AI voice is actively playing on speakers, buffer the most recent
      // ~240ms of mic frames and monitor speech energy. Normal human speech triggers
      // instant local barge-in and flushes the pre-roll so the first syllable is never clipped.
      if (isSpeakingRef.current) {
        const preRoll = preRollBufferRef.current;
        preRoll.push(buffer);
        if (preRoll.length > PRE_ROLL_FRAMES) {
          preRoll.shift();
        }

        if (rms > BARGE_IN_RMS_THRESHOLD) {
          bargeInFramesRef.current += 1;
        } else if (rms <= BARGE_IN_RMS_THRESHOLD * 0.6) {
          bargeInFramesRef.current = Math.max(0, bargeInFramesRef.current - 1);
        }

        if (bargeInFramesRef.current >= BARGE_IN_HOLD_FRAMES) {
          bargeInFramesRef.current = 0;
          const bufferedFrames = preRollBufferRef.current;
          stopAllPlayback();
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "interrupt" }));
            for (const frame of bufferedFrames) {
              ws.send(frame);
            }
          }
          setState("listening");
          setStatusMessage("Listening to you...");
        }
        return;
      }

      if (preRollBufferRef.current.length > 0) {
        preRollBufferRef.current = [];
      }
      bargeInFramesRef.current = 0;
      ws.send(buffer);
    },
    [stopAllPlayback]
  );

  const initMicrophone = useCallback(async (generation: number) => {
    const isCurrent = () => generation === connGenRef.current && !userEndedRef.current;
    microphoneErrorRef.current = false;
    if (micStreamRef.current && captureContextRef.current) {
      if (captureContextRef.current.state === "suspended") {
        await captureContextRef.current.resume();
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (!isCurrent()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.getAudioTracks().forEach((track) => {
        track.enabled = !isMutedRef.current;
      });
      micStreamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

      let ctx: AudioContext;
      try {
        ctx = new AudioCtx({ sampleRate: 16000, latencyHint: "interactive" });
      } catch {
        ctx = new AudioCtx({ latencyHint: "interactive" });
      }
      captureContextRef.current = ctx;

      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (!isCurrent()) {
        stream.getTracks().forEach((track) => track.stop());
        await ctx.close().catch(() => {});
        if (captureContextRef.current === ctx) captureContextRef.current = null;
        return;
      }

      const sourceNode = ctx.createMediaStreamSource(stream);

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      micAnalyserRef.current = analyser;
      sourceNode.connect(analyser);

      let workletLoaded = false;
      try {
        // Inline phase-continuous AudioWorklet processor:
        // Automatically resamples from any browser sample rate (44.1kHz, 48kHz, etc.)
        // down to exact 16,000 Hz PCM16 with 320-sample frames (20ms per packet).
        const processorCode = `
          const TARGET_SAMPLE_RATE = 16000;
          const FRAME_SIZE = 320;

          class AudioCaptureProcessor extends AudioWorkletProcessor {
            constructor() {
              super();
              this._buffer = new Float32Array(FRAME_SIZE);
              this._offset = 0;
              this._phase = 0.0;
            }

            process(inputs) {
              const channel = inputs?.[0]?.[0];
              if (!channel || channel.length === 0) return true;

              const inRate = sampleRate;
              if (inRate === TARGET_SAMPLE_RATE) {
                let srcOffset = 0;
                while (srcOffset < channel.length) {
                  const copyLen = Math.min(FRAME_SIZE - this._offset, channel.length - srcOffset);
                  this._buffer.set(channel.subarray(srcOffset, srcOffset + copyLen), this._offset);
                  this._offset += copyLen;
                  srcOffset += copyLen;
                  if (this._offset >= FRAME_SIZE) {
                    this._emitFrame();
                  }
                }
              } else {
                const ratio = inRate / TARGET_SAMPLE_RATE;
                while (this._phase < channel.length) {
                  const pFloor = Math.floor(this._phase);
                  const pCeil = Math.min(pFloor + 1, channel.length - 1);
                  const frac = this._phase - pFloor;
                  const sample = channel[pFloor] * (1.0 - frac) + channel[pCeil] * frac;

                  this._buffer[this._offset++] = sample;
                  if (this._offset >= FRAME_SIZE) {
                    this._emitFrame();
                  }
                  this._phase += ratio;
                }
                this._phase -= channel.length;
              }
              return true;
            }

            _emitFrame() {
              const pcm16 = new Int16Array(FRAME_SIZE);
              let sumSq = 0;
              for (let i = 0; i < FRAME_SIZE; i++) {
                const sample = this._buffer[i];
                sumSq += sample * sample;
                const s = Math.max(-1.0, Math.min(1.0, sample));
                pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
              }
              const rms = Math.sqrt(sumSq / FRAME_SIZE);
              this.port.postMessage({ buffer: pcm16.buffer, rms }, [pcm16.buffer]);
              this._offset = 0;
            }
          }
          registerProcessor("audio-capture-processor", AudioCaptureProcessor);
        `;
        // Inline self-contained AudioWorklet data URI — zero HTTP requests, zero static files, zero 404s.
        const workletUri = "data:text/javascript;charset=utf-8," + encodeURIComponent(processorCode);
        await ctx.audioWorklet.addModule(workletUri);

        if (!isCurrent()) {
          await ctx.close().catch(() => {});
          stream.getTracks().forEach((track) => track.stop());
          if (captureContextRef.current === ctx) captureContextRef.current = null;
          return;
        }
        const workletNode = new AudioWorkletNode(ctx, "audio-capture-processor");
        micWorkletNodeRef.current = workletNode;

        workletNode.port.onmessage = (event: MessageEvent<{ buffer: ArrayBuffer; rms: number }>) => {
          const { buffer, rms } = event.data;
          sendMicFrame(buffer, rms);
        };

        sourceNode.connect(workletNode);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        workletNode.connect(silentGain);
        silentGain.connect(ctx.destination);

        workletLoaded = true;
        console.log(`[Voice] AudioWorklet active @ ${ctx.sampleRate}Hz -> 16000Hz (20ms frames)`);
      } catch {
        // Fallback to ScriptProcessorNode cleanly without noisy console warnings
      }

      if (!workletLoaded) {
        let phase = 0.0;
        const ratio = ctx.sampleRate / 16000.0;
        const processor = ctx.createScriptProcessor(256, 1, 1);
        scriptProcessorRef.current = processor;

        processor.onaudioprocess = (e) => {
          const ws = wsRef.current;
          if (isMutedRef.current || !ws || ws.readyState !== WebSocket.OPEN) return;
          const channel = e.inputBuffer.getChannelData(0);

          let sumSq = 0;
          for (let i = 0; i < channel.length; i++) {
            sumSq += channel[i] * channel[i];
          }
          const rms = Math.sqrt(sumSq / channel.length);

          if (ctx.sampleRate === 16000) {
            const pcm16 = new Int16Array(channel.length);
            for (let i = 0; i < channel.length; i++) {
              const s = Math.max(-1, Math.min(1, channel[i]));
              pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
            }
            if (pcm16.length > 0) sendMicFrame(pcm16.buffer, rms);
            return;
          }

          const outSamples: number[] = [];
          while (phase < channel.length) {
            const posFloor = Math.floor(phase);
            const posCeil = Math.min(posFloor + 1, channel.length - 1);
            const frac = phase - posFloor;
            const sample = channel[posFloor] * (1.0 - frac) + channel[posCeil] * frac;
            const s = Math.max(-1, Math.min(1, sample));
            outSamples.push(s < 0 ? s * 0x8000 : s * 0x7fff);
            phase += ratio;
          }
          phase -= channel.length;

          if (outSamples.length > 0) {
            const pcm16 = new Int16Array(outSamples);
            sendMicFrame(pcm16.buffer, rms);
          }
        };

        sourceNode.connect(processor);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        processor.connect(silentGain);
        silentGain.connect(ctx.destination);
        console.log(`[Voice] ScriptProcessor active @ ${ctx.sampleRate}Hz`);
      }
    } catch (err) {
      console.warn("Microphone access error:", err);
      if (!isCurrent()) return;
      microphoneErrorRef.current = true;
      setState("error");
      setErrorMessage("Please grant microphone access to talk with the AI Assistant.");
      setStatusMessage("Microphone Required");
    }
  }, [sendMicFrame]);

  const startSession = useCallback(async () => {
    if (startLockRef.current) return;
    startLockRef.current = true;
    userEndedRef.current = false;
    terminalErrorRef.current = false;

    const generation = ++connGenRef.current;
    isClosingRef.current = true;
    stopAllPlayback();
    closeSocket();
    isClosingRef.current = false;

    setErrorMessage(null);
    if (reconnectAttemptsRef.current === 0) {
      setUserTranscript("");
      setAssistantTranscript("");
      setSources([]);
    }
    isGreetingActiveRef.current = true;
    isSpeakingRef.current = false;
    setState("connecting");
    setStatusMessage("Connecting to Gemini Live API...");
    turnCompleteRef.current = true;

    sessionIdRef.current = `voice-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;

    try {
      prewarmPlaybackContext();
      void initMicrophone(generation);

      if (generation !== connGenRef.current || userEndedRef.current) {
        return;
      }

      const wsUrl = getVoiceWebSocketUrl(sessionIdRef.current, languageRef.current);
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      const isCurrent = () => generation === connGenRef.current && ws === wsRef.current;

      ws.onopen = () => {
        if (!isCurrent()) return;
        startVisualizerLoop();
      };

      ws.onmessage = (event) => {
        if (!isCurrent()) return;

        if (event.data instanceof ArrayBuffer) {
          playPcmBuffer(event.data);
          return;
        }

        if (typeof Blob !== "undefined" && event.data instanceof Blob) {
          void event.data.arrayBuffer().then((buffer) => {
            if (isCurrent()) playPcmBuffer(buffer);
          });
          return;
        }

        if (typeof event.data !== "string") {
          return;
        }

        try {
          const msg = JSON.parse(event.data);

          switch (msg.type) {
            case "ready":
              reconnectAttemptsRef.current = 0;
              isGreetingActiveRef.current = true;
              isSpeakingRef.current = false;
              setState("speaking");
              setStatusMessage("AI Assistant is greeting you...");
              break;

            case "turn_start":
              if (msg.speaker === "assistant") {
                setState("speaking");
                setStatusMessage(
                  msg.detail === "greeting" || isGreetingActiveRef.current
                    ? "AI Assistant is greeting you..."
                    : "AI Assistant is speaking..."
                );
              } else if (msg.speaker === "user") {
                isGreetingActiveRef.current = false;
                if (isSpeakingRef.current) {
                  stopAllPlayback();
                }
                turnCompleteRef.current = false;
                turnCompleteReceivedRef.current = false;
                setAssistantTranscript("");
                setSources([]);
                if (stateRef.current !== "listening") {
                  setState("listening");
                  setStatusMessage("Listening to you...");
                }
              }
              break;

            case "audio":
              if (msg.data) playPcmBuffer(decodeBase64Pcm(msg.data));
              break;

            case "interrupted":
              stopAllPlayback();
              isGreetingActiveRef.current = false;
              isSpeakingRef.current = false;
              turnCompleteRef.current = true;
              turnCompleteReceivedRef.current = true;
              setUserTranscript("");
              setAssistantTranscript("");
              setSources([]);
              setState("listening");
              setStatusMessage("Listening to you...");
              break;

            case "turn_complete": {
              turnCompleteRef.current = true;
              turnCompleteReceivedRef.current = true;
              if (msg.user_transcript) setUserTranscript(msg.user_transcript);
              if (msg.assistant_transcript) setAssistantTranscript(msg.assistant_transcript);

              const currentCtx = playbackContextRef.current;
              const audioTime = currentCtx ? currentCtx.currentTime : 0;
              const scheduledEnd = turnScheduledEndTimeRef.current;
              const currentEpoch = playbackEpochRef.current;
              const remainingMs = Math.max(80, (scheduledEnd - audioTime) * 1000 + 80);

              if (playbackWorkletReadyRef.current && playbackWorkletNodeRef.current) {
                try {
                  playbackWorkletNodeRef.current.port.postMessage({
                    type: "turn_complete",
                    epoch: currentEpoch,
                  });
                } catch {
                  /* fallback to watchdog timer below */
                }
                clearDrainTimer();
                const watchdogMs =
                  currentCtx && currentCtx.state === "running"
                    ? Math.max(400, remainingMs + 600)
                    : 250;
                drainTimerRef.current = setTimeout(() => {
                  finishPlaybackTurn(currentEpoch);
                }, watchdogMs);
              } else {
                clearDrainTimer();
                drainTimerRef.current = setTimeout(() => {
                  finishPlaybackTurn(currentEpoch);
                }, remainingMs);
              }
              break;
            }

            case "transcript":
              if (msg.role === "user" && typeof msg.text === "string" && msg.text) {
                setUserTranscript(msg.text);
                // When user speech is streaming, clear stale assistant transcript from prior turn
                if (turnCompleteRef.current) {
                  turnCompleteRef.current = false;
                  setAssistantTranscript("");
                  setSources([]);
                }
              } else if (msg.role === "assistant" && typeof msg.text === "string" && msg.text) {
                setAssistantTranscript(msg.text);
              }
              break;

            case "sources":
              if (Array.isArray(msg.sources)) setSources(msg.sources);
              break;

            case "status":
              if (msg.state === "thinking") {
                setState("thinking");
                setStatusMessage(msg.detail || "Searching SLT-MOBITEL knowledge...");
              } else if (msg.state === "speaking") {
                if (isSpeakingRef.current) {
                  setState("speaking");
                  setStatusMessage("AI Assistant is speaking...");
                }
              }
              break;

            case "disconnected":
              console.warn("[Voice] Backend reported disconnection:", msg.message);
              scheduleReconnectRef.current(generation);
              break;

            case "error":
              terminalErrorRef.current = true;
              setState("error");
              setErrorMessage(msg.message || "Voice session error occurred.");
              setStatusMessage("Error");
              break;

            default:
              break;
          }
        } catch (err) {
          console.error("Error parsing WebSocket message:", err);
        }
      };

      ws.onerror = () => {
        if (!isCurrent() || isClosingRef.current) return;
        console.error("[Voice] WebSocket error");
        setState("error");
        setErrorMessage("Unable to connect to the voice assistant. Ensure backend is running.");
        setStatusMessage("Connection Failed");
      };

      ws.onclose = (event) => {
        if (generation !== connGenRef.current) return;
        if (wsRef.current === ws) wsRef.current = null;
        if (userEndedRef.current || isClosingRef.current) {
          setState("idle");
          setStatusMessage("Call Ended");
          return;
        }
        console.log(`[Voice] WebSocket closed: code=${event.code}`);
        scheduleReconnectRef.current(generation);
      };
    } catch (err) {
      console.error("Failed to start voice session:", err);
      setState("error");
      setErrorMessage("Failed to start voice session. Check server status.");
      setStatusMessage("Connection Failed");
    } finally {
      startLockRef.current = false;
    }
  }, [clearDrainTimer, closeSocket, finishPlaybackTurn, initMicrophone, playPcmBuffer, prewarmPlaybackContext, startVisualizerLoop, stopAllPlayback]);

  const scheduleReconnect = useCallback((generation: number) => {
    if (userEndedRef.current || terminalErrorRef.current || generation !== connGenRef.current) return;
    if (reconnectTimerRef.current) return;
    if (reconnectAttemptsRef.current >= MAX_RECONNECT_ATTEMPTS) {
      setState("error");
      setErrorMessage("Voice connection dropped. Please retry.");
      setStatusMessage("Connection Lost");
      return;
    }
    reconnectAttemptsRef.current += 1;
    const delayMs = RECONNECT_DELAY_MS * reconnectAttemptsRef.current;
    setStatusMessage("Connection lost. Reconnecting...");
    reconnectTimerRef.current = setTimeout(() => {
      reconnectTimerRef.current = null;
      if (userEndedRef.current || terminalErrorRef.current || generation !== connGenRef.current) return;
      void startSession();
    }, delayMs);
  }, [startSession]);

  useEffect(() => {
    scheduleReconnectRef.current = scheduleReconnect;
  }, [scheduleReconnect]);

  const endSession = useCallback(() => {
    userEndedRef.current = true;
    connGenRef.current += 1;
    startLockRef.current = false;
    reconnectAttemptsRef.current = 0;
    cleanupAudio();
    isClosingRef.current = false;
    setState("idle");
    setStatusMessage("Call Ended");
  }, [cleanupAudio]);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      if (next && wsRef.current?.readyState === WebSocket.OPEN) {
        try {
          wsRef.current.send(JSON.stringify({ type: "audio_stream_end" }));
        } catch {
          /* ignore */
        }
      }
      return next;
    });
  }, []);

  const interrupt = useCallback(() => {
    stopAllPlayback();
    isGreetingActiveRef.current = false;
    isSpeakingRef.current = false;
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "interrupt" }));
      } catch {
        /* ignore */
      }
    }
    setState("listening");
    setStatusMessage("Listening to you...");
  }, [stopAllPlayback]);

  useEffect(() => {
    return () => {
      userEndedRef.current = true;
      startLockRef.current = false;
      cleanupAudio();
    };
  }, [cleanupAudio]);

  return {
    state,
    statusMessage,
    errorMessage,
    isMuted,
    userTranscript,
    assistantTranscript,
    sources,
    audioLevel,
    startSession,
    endSession,
    toggleMute,
    interrupt,
  };
}
