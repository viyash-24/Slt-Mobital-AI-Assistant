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
import { getVoiceWebSocketBaseUrl } from "../services/apiConfig";
import { acquireOptimalMicrophoneStream } from "../audio/microphoneConstraints";
import { buildSpeechCaptureWorkletCode } from "../audio/captureWorklet";
import {
  createSpeechEnhancementKernel,
  SPEECH_ENHANCEMENT_DEFAULTS,
  type SpeechEnhancementKernel,
} from "../audio/speechEnhancementKernel";

export type ConversationState =
  | "IDLE"
  | "CONNECTING"
  | "READY"
  | "LISTENING"
  | "PROCESSING"
  | "SPEAKING"
  | "ERROR";

export type UseVoiceSessionOptions = {
  language: string;
};

const OUTPUT_SAMPLE_RATE = 24000;
const MAX_RECONNECT_ATTEMPTS = 4;
const RECONNECT_DELAY_MS = 450;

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
  const wsBase = getVoiceWebSocketBaseUrl();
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
  const [conversationState, setConversationState] = useState<ConversationState>("IDLE");
  const [statusMessage, setStatusMessage] = useState("Ready to Connect");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isMuted, setIsMuted] = useState(false);
  const [userTranscript, setUserTranscript] = useState("");
  const [assistantTranscript, setAssistantTranscript] = useState("");
  const [sources, setSources] = useState<ChatSource[]>([]);
  const [audioLevel, setAudioLevel] = useState(0);

  const isMutedRef = useRef(isMuted);
  const stateRef = useRef<VoiceState>(state);
  const conversationPhaseRef = useRef<ConversationState>("IDLE");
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
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const fallbackKernelRef = useRef<SpeechEnhancementKernel | null>(null);
  const micEnhancedLevelRef = useRef(0);
  const hasStreamedSpeechRef = useRef(false);
  const micTurnLockedRef = useRef(true);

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
  const processingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const greetingTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const deviceChangeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const manualInterruptPendingRef = useRef(false);
  const terminalErrorRef = useRef(false);
  const microphoneErrorRef = useRef(false);
  const initMicrophoneRef = useRef<(generation: number) => Promise<void>>(async () => {});

  const pcmRemainderRef = useRef<Uint8Array | null>(null);
  const turnCompleteReceivedRef = useRef(true);
  const turnScheduledEndTimeRef = useRef(0);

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
    if (isMuted) {
      micEnhancedLevelRef.current = 0;
      hasStreamedSpeechRef.current = false;
    }
    if (micWorkletNodeRef.current) {
      try {
        micWorkletNodeRef.current.port.postMessage({ type: "set_muted", muted: isMuted });
      } catch {
        /* ignore */
      }
    }
    if (fallbackKernelRef.current) {
      fallbackKernelRef.current.setMuted(isMuted);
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

  const clearProcessingTimer = useCallback(() => {
    if (processingTimerRef.current) {
      clearTimeout(processingTimerRef.current);
      processingTimerRef.current = null;
    }
  }, []);

  const clearGreetingTimer = useCallback(() => {
    if (greetingTimerRef.current) {
      clearTimeout(greetingTimerRef.current);
      greetingTimerRef.current = null;
    }
  }, []);

  const syncMicTurnLock = useCallback((locked: boolean) => {
    const wasLocked = micTurnLockedRef.current;
    micTurnLockedRef.current = locked;
    if (locked) {
      hasStreamedSpeechRef.current = false;
      micEnhancedLevelRef.current = 0;
    }
    if (micWorkletNodeRef.current) {
      try {
        if (wasLocked && !locked) {
          micWorkletNodeRef.current.port.postMessage({ type: "reset_vad" });
        }
        micWorkletNodeRef.current.port.postMessage({
          type: "set_assistant_speaking",
          speaking: locked,
        });
      } catch {
        /* ignore */
      }
    }
    if (fallbackKernelRef.current) {
      if (wasLocked && !locked) {
        fallbackKernelRef.current.resetVad();
      }
      fallbackKernelRef.current.setAssistantSpeaking(locked);
    }
  }, []);

  const transitionPhase = useCallback(
    (next: ConversationState, message?: string) => {
      conversationPhaseRef.current = next;
      setConversationState(next);

      const voiceState: VoiceState =
        next === "IDLE"
          ? "idle"
          : next === "CONNECTING"
          ? "connecting"
          : next === "PROCESSING"
          ? "thinking"
          : next === "SPEAKING"
          ? "speaking"
          : next === "ERROR"
          ? "error"
          : "listening";

      stateRef.current = voiceState;
      setState(voiceState);
      if (message !== undefined) {
        setStatusMessage(message);
      }

      // Enforce strict non-interruptible turn-taking: lock mic uplink during CONNECTING/PROCESSING/SPEAKING
      const shouldLockMic =
        next === "CONNECTING" || next === "PROCESSING" || next === "SPEAKING";
      syncMicTurnLock(shouldLockMic);
    },
    [syncMicTurnLock]
  );

  const resumeListening = useCallback(() => {
    if (
      userEndedRef.current ||
      terminalErrorRef.current ||
      microphoneErrorRef.current ||
      conversationPhaseRef.current === "IDLE" ||
      conversationPhaseRef.current === "ERROR"
    ) {
      return;
    }
    transitionPhase("READY", "Ready to listen...");
    transitionPhase("LISTENING", "Listening to you...");
  }, [transitionPhase]);

  const armProcessingTimeout = useCallback(
    (timeoutMs = 14000) => {
      clearProcessingTimer();
      processingTimerRef.current = setTimeout(() => {
        processingTimerRef.current = null;
        if (conversationPhaseRef.current === "PROCESSING" && !isSpeakingRef.current) {
          resumeListening();
        }
      }, timeoutMs);
    },
    [clearProcessingTimer, resumeListening]
  );

  const armGreetingTimeout = useCallback(
    (timeoutMs = 6000) => {
      clearGreetingTimer();
      greetingTimerRef.current = setTimeout(() => {
        greetingTimerRef.current = null;
        if (
          isGreetingActiveRef.current &&
          conversationPhaseRef.current === "SPEAKING" &&
          !isSpeakingRef.current
        ) {
          isGreetingActiveRef.current = false;
          resumeListening();
        }
      }, timeoutMs);
    },
    [clearGreetingTimer, resumeListening]
  );

  const finishPlaybackTurn = useCallback(
    (epoch: number) => {
      if (epoch !== playbackEpochRef.current) return;
      clearDrainTimer();
      clearProcessingTimer();
      clearGreetingTimer();
      turnScheduledEndTimeRef.current = 0;
      isGreetingActiveRef.current = false;
      isSpeakingRef.current = false;
      if (
        conversationPhaseRef.current === "SPEAKING" ||
        conversationPhaseRef.current === "PROCESSING" ||
        conversationPhaseRef.current === "READY"
      ) {
        resumeListening();
      }
    },
    [clearDrainTimer, clearGreetingTimer, clearProcessingTimer, resumeListening]
  );

  const stopAllPlayback = useCallback(() => {
    playbackEpochRef.current += 1;
    clearDrainTimer();
    clearProcessingTimer();
    clearGreetingTimer();
    pcmRemainderRef.current = null;
    pendingWorkletSamplesRef.current = [];
    turnScheduledEndTimeRef.current = 0;
    turnCompleteReceivedRef.current = true;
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
  }, [clearDrainTimer, clearGreetingTimer, clearProcessingTimer]);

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
    fallbackKernelRef.current = null;
    hasStreamedSpeechRef.current = false;
    micEnhancedLevelRef.current = 0;

    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => {
        t.onended = null;
        t.stop();
      });
      micStreamRef.current = null;
    }

    if (deviceChangeTimerRef.current) {
      clearTimeout(deviceChangeTimerRef.current);
      deviceChangeTimerRef.current = null;
    }

    if (captureContextRef.current) {
      captureContextRef.current.onstatechange = null;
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
        } else if (!isMutedRef.current) {
          rawLevel = micEnhancedLevelRef.current;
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
        clearProcessingTimer();
        clearGreetingTimer();
        turnCompleteReceivedRef.current = false;
        turnCompleteRef.current = false;

        if (!isSpeakingRef.current || conversationPhaseRef.current !== "SPEAKING") {
          isSpeakingRef.current = true;
          transitionPhase(
            "SPEAKING",
            isGreetingActiveRef.current
              ? "AI Assistant is greeting you..."
              : "AI Assistant is speaking..."
          );
        }

        const chunkDurationSec = float32.length / OUTPUT_SAMPLE_RATE;
        const now = activeContext.currentTime;

        // 3. Route through AudioWorklet ring-buffer player for click-free, gapless playback
        if (playbackWorkletReadyRef.current && playbackWorkletNodeRef.current) {
          playbackWorkletNodeRef.current.port.postMessage(
            { type: "audio", samples: float32 },
            [float32.buffer]
          );
          turnScheduledEndTimeRef.current =
            Math.max(now + 0.12, turnScheduledEndTimeRef.current) + chunkDurationSec;
          nextPlayTimeRef.current = turnScheduledEndTimeRef.current;
          return;
        }

        if (playbackWorkletLoadingRef.current && !playbackWorkletFailedRef.current) {
          pendingWorkletSamplesRef.current.push(float32);
          turnScheduledEndTimeRef.current =
            Math.max(now + 0.12, turnScheduledEndTimeRef.current) + chunkDurationSec;
          nextPlayTimeRef.current = turnScheduledEndTimeRef.current;
          return;
        }

        // 4. Fallback: AudioBufferSourceNode scheduling if AudioWorklet is unavailable
        if (nextPlayTimeRef.current < now) {
          nextPlayTimeRef.current = now + 0.12;
        }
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
          if (activeSourcesSetRef.current.size === 0 && turnCompleteReceivedRef.current) {
            finishPlaybackTurn(epoch);
          }
        };
      } catch (err) {
        console.error("Error playing audio chunk:", err);
      }
    },
    [clearDrainTimer, clearGreetingTimer, clearProcessingTimer, finishPlaybackTurn, prewarmPlaybackContext, transitionPhase]
  );

  const handleCaptureEvent = useCallback(
    (payload: {
      type: "barge_in" | "vad_frames" | "level";
      buffers?: ArrayBuffer[];
      vadTransition?: "none" | "speech_start" | "speech_end";
      enhRms?: number;
      isSpeechActive?: boolean;
    }) => {
      const phase = conversationPhaseRef.current;
      const canCaptureSpeech =
        phase === "LISTENING" && !micTurnLockedRef.current && !isSpeakingRef.current;

      if (payload.type === "level") {
        micEnhancedLevelRef.current =
          canCaptureSpeech && payload.isSpeechActive && !isMutedRef.current
            ? Math.min(1, (payload.enhRms ?? 0) * 5.5)
            : 0;
        return;
      }

      // Enforce strict turn-taking: microphone input must NEVER trigger automatic barge-in
      if (payload.type === "barge_in") {
        return;
      }

      // type === "vad_frames"
      micEnhancedLevelRef.current =
        canCaptureSpeech && payload.isSpeechActive && !isMutedRef.current
          ? Math.min(1, (payload.enhRms ?? 0) * 5.5)
          : 0;

      const ws = wsRef.current;
      if (!canCaptureSpeech || isMutedRef.current || !ws || ws.readyState !== WebSocket.OPEN) {
        return;
      }

      const buffers = payload.buffers ?? [];
      for (const frame of buffers) {
        ws.send(frame);
        hasStreamedSpeechRef.current = true;
      }

      if (payload.vadTransition === "speech_end" && hasStreamedSpeechRef.current) {
        hasStreamedSpeechRef.current = false;
        try {
          ws.send(JSON.stringify({ type: "audio_stream_end" }));
        } catch {
          /* ignore */
        }
        // User finished speaking -> lock mic and enter PROCESSING until AI completes full response
        transitionPhase("PROCESSING", "Processing your question...");
        armProcessingTimeout(14000);
      }
    },
    [armProcessingTimeout, transitionPhase]
  );

  const initMicrophone = useCallback(async (generation: number) => {
    const isCurrent = () => generation === connGenRef.current && !userEndedRef.current;
    microphoneErrorRef.current = false;
    const hasLiveTrack = Boolean(
      micStreamRef.current?.getAudioTracks().some((track) => track.readyState === "live")
    );
    const hasOpenCaptureCtx = Boolean(
      captureContextRef.current && captureContextRef.current.state !== "closed"
    );

    if (hasLiveTrack && hasOpenCaptureCtx && captureContextRef.current) {
      if (captureContextRef.current.state === "suspended") {
        await captureContextRef.current.resume();
      }
      if (micWorkletNodeRef.current) {
        try {
          micWorkletNodeRef.current.port.postMessage({ type: "reset_vad" });
          micWorkletNodeRef.current.port.postMessage({
            type: "set_assistant_speaking",
            speaking: micTurnLockedRef.current,
          });
          micWorkletNodeRef.current.port.postMessage({
            type: "set_muted",
            muted: isMutedRef.current,
          });
        } catch {
          /* ignore */
        }
      }
      if (fallbackKernelRef.current) {
        fallbackKernelRef.current.resetVad();
        fallbackKernelRef.current.setAssistantSpeaking(micTurnLockedRef.current);
        fallbackKernelRef.current.setMuted(isMutedRef.current);
      }
      return;
    }

    // Clean up stale/ended microphone tracks or closed capture AudioContext before re-acquiring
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
    fallbackKernelRef.current = null;
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((track) => track.stop());
      micStreamRef.current = null;
    }
    if (captureContextRef.current) {
      captureContextRef.current.close().catch(() => {});
      captureContextRef.current = null;
    }

    try {
      const { stream, diagnostics } = await acquireOptimalMicrophoneStream();
      if (!isCurrent()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.getAudioTracks().forEach((track) => {
        track.enabled = !isMutedRef.current;
      });
      micStreamRef.current = stream;

      const browserAgcActive = diagnostics.autoGainControl === true;
      console.log(
        `[Voice] Mic acquired (profile=${diagnostics.constraintProfile}, ` +
          `AEC=${diagnostics.echoCancellation}, NS=${diagnostics.noiseSuppression}, ` +
          `AGC=${diagnostics.autoGainControl}, voiceIsolation=${diagnostics.voiceIsolation}, ` +
          `rate=${diagnostics.sampleRate ?? "auto"})`
      );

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

      const audioCtxStateGuard = () => {
        if (captureContextRef.current === ctx && ctx.state === "suspended" && !userEndedRef.current) {
          ctx.resume().catch(() => {});
        }
      };
      ctx.onstatechange = audioCtxStateGuard;

      stream.getAudioTracks().forEach((track) => {
        track.onended = () => {
          if (!isCurrent() || userEndedRef.current || micStreamRef.current !== stream) return;
          console.warn("[Voice] Microphone track ended (device unplugged or switched); re-acquiring...");
          micEnhancedLevelRef.current = 0;
          if (hasStreamedSpeechRef.current && wsRef.current?.readyState === WebSocket.OPEN) {
            hasStreamedSpeechRef.current = false;
            try {
              wsRef.current.send(JSON.stringify({ type: "audio_stream_end" }));
            } catch {
              /* ignore */
            }
          }
          if (wsRef.current?.readyState === WebSocket.OPEN) {
            void initMicrophoneRef.current(connGenRef.current);
          }
        };
      });

      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (!isCurrent()) {
        ctx.onstatechange = null;
        stream.getTracks().forEach((track) => {
          track.onended = null;
          track.stop();
        });
        await ctx.close().catch(() => {});
        if (captureContextRef.current === ctx) captureContextRef.current = null;
        return;
      }

      const sourceNode = ctx.createMediaStreamSource(stream);

      let workletLoaded = false;
      try {
        // Self-contained AudioWorklet module running STFT spectral noise suppression,
        // primary-speaker isolation, and two-stage hysteresis VAD off the main thread.
        const processorCode = buildSpeechCaptureWorkletCode();
        if (typeof URL !== "undefined" && typeof URL.createObjectURL === "function" && typeof Blob !== "undefined") {
          const blob = new Blob([processorCode], { type: "application/javascript" });
          const blobUrl = URL.createObjectURL(blob);
          try {
            await ctx.audioWorklet.addModule(blobUrl);
          } catch {
            const workletUri = "data:text/javascript;charset=utf-8," + encodeURIComponent(processorCode);
            await ctx.audioWorklet.addModule(workletUri);
          } finally {
            URL.revokeObjectURL(blobUrl);
          }
        } else {
          const workletUri = "data:text/javascript;charset=utf-8," + encodeURIComponent(processorCode);
          await ctx.audioWorklet.addModule(workletUri);
        }

        if (!isCurrent()) {
          ctx.onstatechange = null;
          await ctx.close().catch(() => {});
          stream.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
          });
          if (captureContextRef.current === ctx) captureContextRef.current = null;
          return;
        }
        const workletNode = new AudioWorkletNode(ctx, "speech-enhanced-capture-processor", {
          processorOptions: { browserAgcActive, allowBargeIn: false },
        });
        micWorkletNodeRef.current = workletNode;

        workletNode.port.postMessage({
          type: "set_assistant_speaking",
          speaking: micTurnLockedRef.current,
        });
        workletNode.port.postMessage({
          type: "set_muted",
          muted: isMutedRef.current,
        });

        workletNode.port.onmessage = (
          event: MessageEvent<{
            type: "barge_in" | "vad_frames" | "level";
            buffers?: ArrayBuffer[];
            vadTransition?: "none" | "speech_start" | "speech_end";
            enhRms?: number;
            isSpeechActive?: boolean;
          }>
        ) => {
          if (event.data) {
            handleCaptureEvent(event.data);
          }
        };

        sourceNode.connect(workletNode);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        workletNode.connect(silentGain);
        silentGain.connect(ctx.destination);

        workletLoaded = true;
        console.log(
          `[Voice] Speech-Enhanced AudioWorklet active @ ${ctx.sampleRate}Hz -> 16000Hz (20ms frames, Hybrid VAD)`
        );
      } catch (workletErr) {
        console.warn("[Voice] AudioWorklet unavailable, falling back to ScriptProcessor:", workletErr);
      }

      if (!workletLoaded) {
        const kernel = createSpeechEnhancementKernel({
          inputSampleRate: ctx.sampleRate,
          targetSampleRate: SPEECH_ENHANCEMENT_DEFAULTS.TARGET_SAMPLE_RATE,
          frameSize: SPEECH_ENHANCEMENT_DEFAULTS.FRAME_SIZE,
          browserAgcActive,
          preRollFrames: SPEECH_ENHANCEMENT_DEFAULTS.PRE_ROLL_FRAMES,
          hangoverFrames: SPEECH_ENHANCEMENT_DEFAULTS.HANGOVER_FRAMES,
          bargeInHoldFrames: SPEECH_ENHANCEMENT_DEFAULTS.BARGE_IN_HOLD_FRAMES,
          allowBargeIn: false,
        });
        kernel.setAssistantSpeaking(micTurnLockedRef.current);
        kernel.setMuted(isMutedRef.current);
        fallbackKernelRef.current = kernel;

        const processor = ctx.createScriptProcessor(512, 1, 1);
        scriptProcessorRef.current = processor;

        processor.onaudioprocess = (e) => {
          const channel = e.inputBuffer.getChannelData(0);
          const res = kernel.processSamples(channel);

          if (res.bargeInTriggered) {
            handleCaptureEvent({
              type: "barge_in",
              buffers: res.bargeInFrames.map((f) => f.pcm16.buffer as ArrayBuffer),
              enhRms: res.metrics.enhRms,
            });
            return;
          }

          if (res.emittedFrames.length > 0 || res.vadTransition !== "none") {
            handleCaptureEvent({
              type: "vad_frames",
              buffers: res.emittedFrames.map((f) => f.pcm16.buffer as ArrayBuffer),
              vadTransition: res.vadTransition,
              enhRms: res.metrics.enhRms,
              isSpeechActive: res.metrics.isSpeechActive,
            });
            return;
          }

          handleCaptureEvent({
            type: "level",
            enhRms: res.metrics.isSpeechActive ? res.metrics.enhRms : 0,
            isSpeechActive: res.metrics.isSpeechActive,
          });
        };

        sourceNode.connect(processor);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        processor.connect(silentGain);
        silentGain.connect(ctx.destination);
        console.log(`[Voice] Speech-Enhanced ScriptProcessor active @ ${ctx.sampleRate}Hz`);
      }
    } catch (err) {
      console.warn("Microphone access error:", err);
      if (!isCurrent()) return;
      microphoneErrorRef.current = true;
      stopAllPlayback();
      isClosingRef.current = true;
      closeSocket();
      isClosingRef.current = false;
      transitionPhase("ERROR", "Microphone Required");
      setErrorMessage("Please grant microphone access to talk with the AI Assistant.");
    }
  }, [closeSocket, handleCaptureEvent, stopAllPlayback, transitionPhase]);

  useEffect(() => {
    initMicrophoneRef.current = initMicrophone;
  }, [initMicrophone]);

  useEffect(() => {
    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.addEventListener !== "function"
    ) {
      return;
    }

    const handleDeviceChange = () => {
      if (
        userEndedRef.current ||
        microphoneErrorRef.current ||
        conversationPhaseRef.current === "IDLE" ||
        conversationPhaseRef.current === "ERROR" ||
        wsRef.current?.readyState !== WebSocket.OPEN
      ) {
        return;
      }

      if (deviceChangeTimerRef.current) {
        clearTimeout(deviceChangeTimerRef.current);
      }
      deviceChangeTimerRef.current = setTimeout(() => {
        deviceChangeTimerRef.current = null;
        if (userEndedRef.current || wsRef.current?.readyState !== WebSocket.OPEN) return;
        const activeTrack = micStreamRef.current?.getAudioTracks()[0];
        if (!activeTrack || activeTrack.readyState !== "live") {
          void initMicrophoneRef.current(connGenRef.current);
        }
      }, 350);
    };

    navigator.mediaDevices.addEventListener("devicechange", handleDeviceChange);
    return () => {
      navigator.mediaDevices.removeEventListener("devicechange", handleDeviceChange);
      if (deviceChangeTimerRef.current) {
        clearTimeout(deviceChangeTimerRef.current);
        deviceChangeTimerRef.current = null;
      }
    };
  }, []);

  const startSession = useCallback(async () => {
    if (startLockRef.current) return;
    startLockRef.current = true;
    userEndedRef.current = false;
    terminalErrorRef.current = false;
    if (stateRef.current === "idle" || stateRef.current === "error") {
      reconnectAttemptsRef.current = 0;
    }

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
    manualInterruptPendingRef.current = false;
    transitionPhase("CONNECTING", "Connecting to Gemini Live API...");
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
              transitionPhase("SPEAKING", "AI Assistant is greeting you...");
              armGreetingTimeout(6000);
              break;

            case "turn_start":
              if (msg.speaker === "assistant") {
                clearProcessingTimer();
                clearGreetingTimer();
                transitionPhase(
                  "SPEAKING",
                  msg.detail === "greeting" || isGreetingActiveRef.current
                    ? "AI Assistant is greeting you..."
                    : "AI Assistant is speaking..."
                );
              } else if (msg.speaker === "user") {
                // Never allow a late/stray user turn_start to interrupt active AI processing or speaking
                if (
                  isSpeakingRef.current ||
                  conversationPhaseRef.current === "SPEAKING" ||
                  conversationPhaseRef.current === "PROCESSING"
                ) {
                  break;
                }
                isGreetingActiveRef.current = false;
                turnCompleteRef.current = false;
                turnCompleteReceivedRef.current = false;
                setAssistantTranscript("");
                setSources([]);
                if (conversationPhaseRef.current !== "LISTENING") {
                  transitionPhase("LISTENING", "Listening to you...");
                }
              }
              break;

            case "audio":
              if (msg.data) playPcmBuffer(decodeBase64Pcm(msg.data));
              break;

            case "interrupted": {
              const wasExplicitInterrupt = manualInterruptPendingRef.current;
              manualInterruptPendingRef.current = false;
              if (
                !wasExplicitInterrupt &&
                (conversationPhaseRef.current === "SPEAKING" ||
                  conversationPhaseRef.current === "PROCESSING" ||
                  isSpeakingRef.current)
              ) {
                // Ignore unrequested interruption signals while enforcing non-interruptible turn-taking
                break;
              }
              const wasSpeaking = isSpeakingRef.current;
              stopAllPlayback();
              isGreetingActiveRef.current = false;
              isSpeakingRef.current = false;
              turnCompleteRef.current = true;
              turnCompleteReceivedRef.current = true;
              if (wasSpeaking) {
                setUserTranscript("");
              }
              setAssistantTranscript("");
              setSources([]);
              resumeListening();
              break;
            }

            case "turn_complete": {
              turnCompleteRef.current = true;
              turnCompleteReceivedRef.current = true;
              clearProcessingTimer();
              clearGreetingTimer();
              if (msg.user_transcript) setUserTranscript(msg.user_transcript);
              if (msg.assistant_transcript) setAssistantTranscript(msg.assistant_transcript);

              const currentEpoch = playbackEpochRef.current;
              const currentCtx = playbackContextRef.current;
              const audioTime = currentCtx ? currentCtx.currentTime : 0;
              const scheduledEnd = turnScheduledEndTimeRef.current;
              const hasQueuedPlayback =
                isSpeakingRef.current ||
                pendingWorkletSamplesRef.current.length > 0 ||
                activeSourcesSetRef.current.size > 0;

              if (!hasQueuedPlayback) {
                finishPlaybackTurn(currentEpoch);
                break;
              }

              const remainingMs = Math.min(
                45000,
                Math.max(120, (scheduledEnd - audioTime) * 1000 + 120)
              );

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
                    ? Math.max(1500, remainingMs + 2000)
                    : 300;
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
                // When user speech is streaming before assistant turn starts, clear stale prior assistant transcript
                if (
                  turnCompleteRef.current &&
                  conversationPhaseRef.current === "LISTENING" &&
                  !isSpeakingRef.current
                ) {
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
                if (conversationPhaseRef.current !== "SPEAKING" && !isSpeakingRef.current) {
                  transitionPhase(
                    "PROCESSING",
                    msg.detail || "Searching SLT-MOBITEL knowledge..."
                  );
                  armProcessingTimeout(15000);
                }
              } else if (msg.state === "speaking") {
                if (isSpeakingRef.current && conversationPhaseRef.current !== "SPEAKING") {
                  transitionPhase("SPEAKING", "AI Assistant is speaking...");
                }
              }
              break;

            case "disconnected":
              console.warn("[Voice] Backend reported disconnection:", msg.message);
              scheduleReconnectRef.current(generation);
              break;

            case "error":
              terminalErrorRef.current = true;
              stopAllPlayback();
              transitionPhase("ERROR", "Error");
              setErrorMessage(msg.message || "Voice session error occurred.");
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
        console.warn("[Voice] WebSocket error (awaiting close/reconnect)");
      };

      ws.onclose = (event) => {
        if (generation !== connGenRef.current) return;
        if (wsRef.current === ws) wsRef.current = null;
        if (userEndedRef.current || isClosingRef.current) {
          transitionPhase("IDLE", "Call Ended");
          return;
        }
        console.log(`[Voice] WebSocket closed: code=${event.code}`);
        scheduleReconnectRef.current(generation);
      };
    } catch (err) {
      console.error("Failed to start voice session:", err);
      transitionPhase("ERROR", "Connection Failed");
      setErrorMessage("Failed to start voice session. Check server status.");
    } finally {
      startLockRef.current = false;
    }
  }, [armGreetingTimeout, armProcessingTimeout, clearDrainTimer, clearGreetingTimer, clearProcessingTimer, closeSocket, finishPlaybackTurn, initMicrophone, playPcmBuffer, prewarmPlaybackContext, resumeListening, startVisualizerLoop, stopAllPlayback, transitionPhase]);

  const scheduleReconnect = useCallback((generation: number) => {
    if (userEndedRef.current || terminalErrorRef.current || generation !== connGenRef.current) return;
    if (reconnectTimerRef.current) return;
    if (reconnectAttemptsRef.current >= MAX_RECONNECT_ATTEMPTS) {
      transitionPhase("ERROR", "Connection Lost");
      setErrorMessage("Unable to connect to the voice assistant. Ensure backend is running.");
      return;
    }
    reconnectAttemptsRef.current += 1;
    const delayMs = RECONNECT_DELAY_MS * reconnectAttemptsRef.current;
    transitionPhase("CONNECTING", "Connection lost. Reconnecting...");
    setErrorMessage(null);
    reconnectTimerRef.current = setTimeout(() => {
      reconnectTimerRef.current = null;
      if (userEndedRef.current || terminalErrorRef.current || generation !== connGenRef.current) return;
      void startSession();
    }, delayMs);
  }, [startSession, transitionPhase]);

  useEffect(() => {
    scheduleReconnectRef.current = scheduleReconnect;
  }, [scheduleReconnect]);

  const endSession = useCallback(() => {
    userEndedRef.current = true;
    connGenRef.current += 1;
    startLockRef.current = false;
    reconnectAttemptsRef.current = 0;
    manualInterruptPendingRef.current = false;
    cleanupAudio();
    isClosingRef.current = false;
    transitionPhase("IDLE", "Call Ended");
  }, [cleanupAudio, transitionPhase]);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      if (
        next &&
        hasStreamedSpeechRef.current &&
        conversationPhaseRef.current === "LISTENING" &&
        wsRef.current?.readyState === WebSocket.OPEN
      ) {
        hasStreamedSpeechRef.current = false;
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
    manualInterruptPendingRef.current = true;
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
    resumeListening();
  }, [resumeListening, stopAllPlayback]);

  useEffect(() => {
    return () => {
      userEndedRef.current = true;
      startLockRef.current = false;
      cleanupAudio();
    };
  }, [cleanupAudio]);

  return {
    state,
    conversationState,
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
