const STORAGE_KEY = 'tank_trouble_sound';
const UNLOCK_EVENTS: readonly string[] = [
  'pointerdown',
  'mousedown',
  'click',
  'touchend',
  'keydown',
];

export type RoundOutcome = 'win' | 'loss' | 'draw';

/**
 * Procedural Web Audio synthesizer for classic Tank Trouble sound effects.
 * Zero external audio assets; handles browser autoplay policies safely and
 * no-ops cleanly in Node/Vitest environments without Web Audio.
 */
export class SoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private enabled = true;
  private listenersAttached = false;
  private readonly lastPlayed = new Map<string, number>();

  constructor() {
    this.enabled = this.loadMuteState();
    this.attachGestureListeners();
  }

  private loadMuteState(): boolean {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return true;
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved === '0' || saved === 'false') return false;
      return true;
    } catch {
      return true;
    }
  }

  private saveMuteState(val: boolean): void {
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.setItem(STORAGE_KEY, val ? '1' : '0');
      }
    } catch {
      // Ignore storage restrictions
    }
  }

  private attachGestureListeners(): void {
    if (this.listenersAttached || typeof window === 'undefined') return;
    this.listenersAttached = true;
    for (const evt of UNLOCK_EVENTS) {
      window.addEventListener(evt, this.handleUserGesture, { capture: true, passive: true });
    }
  }

  private detachGestureListeners(): void {
    if (!this.listenersAttached || typeof window === 'undefined') return;
    this.listenersAttached = false;
    for (const evt of UNLOCK_EVENTS) {
      window.removeEventListener(evt, this.handleUserGesture, { capture: true });
    }
  }

  private readonly handleUserGesture = (): void => {
    this.unlock();
  };

  private createOrGetContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (this.ctx) return this.ctx;

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;

    try {
      const ctx = new AudioCtx();
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.value = -6;
      compressor.knee.value = 12;
      compressor.ratio.value = 4;
      compressor.attack.value = 0.002;
      compressor.release.value = 0.1;

      const master = ctx.createGain();
      master.gain.value = this.enabled ? 0.9 : 0.0;

      compressor.connect(master);
      master.connect(ctx.destination);

      // Pre-build a 1-second white noise buffer for cannon cracks and explosions
      const length = Math.max(1, Math.floor(ctx.sampleRate * 1.0));
      const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
      const data = buffer.getChannelData(0);
      for (let i = 0; i < length; i++) {
        data[i] = Math.random() * 2 - 1;
      }

      ctx.onstatechange = () => {
        if (!this.ctx) return;
        if (this.ctx.state === 'running') {
          this.detachGestureListeners();
        } else if (this.ctx.state === 'suspended') {
          this.attachGestureListeners();
        }
      };

      this.ctx = ctx;
      this.compressor = compressor;
      this.masterGain = master;
      this.noiseBuffer = buffer;
      return ctx;
    } catch {
      return null;
    }
  }

  private getRunningContext(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null;

    // Never create an AudioContext outside a user gesture unless browser reports user activation
    const nav = typeof navigator !== 'undefined'
      ? (navigator as Navigator & { userActivation?: { hasBeenActive?: boolean; isActive?: boolean } })
      : undefined;

    if (!this.ctx) {
      if (!nav?.userActivation?.hasBeenActive) return null;
      this.createOrGetContext();
    }

    if (!this.ctx) return null;

    if (this.ctx.state === 'suspended') {
      if (nav?.userActivation?.isActive || nav?.userActivation?.hasBeenActive) {
        void this.ctx.resume().then(() => {
          if (this.ctx?.state === 'running') {
            this.detachGestureListeners();
          }
        }).catch(() => {});
      }
      return null;
    }

    return this.ctx.state === 'running' ? this.ctx : null;
  }

  private canTrigger(tag: string, minIntervalMs: number): boolean {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const prev = this.lastPlayed.get(tag) ?? -Infinity;
    if (now - prev < minIntervalMs) return false;
    this.lastPlayed.set(tag, now);
    return true;
  }

  /**
   * Must be called inside a trusted user gesture (click, keydown, pointerdown, touchend).
   * Keeps gesture listeners attached until AudioContext actually reaches 'running'.
   */
  unlock(): void {
    const ctx = this.createOrGetContext();
    if (!ctx) return;

    if (ctx.state === 'running') {
      this.detachGestureListeners();
      return;
    }

    // Play a 1-sample silent buffer (Safari / iOS / Chromium unlock pattern)
    try {
      const silent = ctx.createBuffer(1, 1, 22050);
      const src = ctx.createBufferSource();
      src.buffer = silent;
      src.connect(ctx.destination);
      src.start(0);
    } catch {
      // Ignore if context forbids buffer playback before resume
    }

    if (ctx.state === 'suspended') {
      void ctx
        .resume()
        .then(() => {
          if (this.ctx?.state === 'running') {
            this.detachGestureListeners();
          }
        })
        .catch(() => {
          // Keep listeners attached so the next gesture retries unlock
        });
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(val: boolean): void {
    this.enabled = val;
    this.saveMuteState(val);
    if (val) {
      this.unlock();
    }
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setValueAtTime(val ? 0.9 : 0.0, this.ctx.currentTime);
    }
  }

  toggle(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  playFire(isPlayer: boolean): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.compressor || !this.noiseBuffer) return;
    if (!this.canTrigger('fire', 30)) return;

    const now = ctx.currentTime;
    const jitter = 0.94 + Math.random() * 0.12;
    const baseFreq = (isPlayer ? 260 : 220) * jitter;

    // Punchy low-mid cannon thump
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(baseFreq, now);
    osc.frequency.exponentialRampToValueAtTime(52, now + 0.14);

    oscGain.gain.setValueAtTime(0.55, now);
    oscGain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);

    osc.connect(oscGain);
    oscGain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.15);

    // Bandpassed noise muzzle crack
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1000 * jitter, now);
    filter.Q.setValueAtTime(1.0, now);

    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.42, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, now + 0.095);

    noise.connect(filter);
    filter.connect(noiseGain);
    noiseGain.connect(this.compressor);
    noise.start(now);
    noise.stop(now + 0.1);
  }

  playBounce(bounceCount: number): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.compressor) return;
    if (!this.canTrigger('bounce', 35)) return;

    const now = ctx.currentTime;
    const jitter = 0.95 + Math.random() * 0.1;
    const startFreq = (680 + Math.min(bounceCount, 6) * 55) * jitter;

    // Metallic ricochet ping
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.exponentialRampToValueAtTime(290, now + 0.075);

    gain.gain.setValueAtTime(0.38, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.075);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.08);

    // Crisp wall-tap transient
    const clickOsc = ctx.createOscillator();
    const clickFilter = ctx.createBiquadFilter();
    const clickGain = ctx.createGain();
    clickOsc.type = 'square';
    clickOsc.frequency.setValueAtTime(1900 * jitter, now);
    clickFilter.type = 'highpass';
    clickFilter.frequency.setValueAtTime(1200, now);

    clickGain.gain.setValueAtTime(0.16, now);
    clickGain.gain.exponentialRampToValueAtTime(0.001, now + 0.03);

    clickOsc.connect(clickFilter);
    clickFilter.connect(clickGain);
    clickGain.connect(this.compressor);
    clickOsc.start(now);
    clickOsc.stop(now + 0.035);
  }

  playBulletExpire(): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.compressor) return;
    if (!this.canTrigger('expire', 55)) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(420, now);
    osc.frequency.exponentialRampToValueAtTime(150, now + 0.055);

    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.06);
  }

  playExplosion(): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.compressor || !this.noiseBuffer) return;
    if (!this.canTrigger('explosion', 60)) return;

    const now = ctx.currentTime;

    // 1. Sub-bass sine drop
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(115, now);
    sub.frequency.exponentialRampToValueAtTime(26, now + 0.48);
    subGain.gain.setValueAtTime(0.7, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.48);
    sub.connect(subGain);
    subGain.connect(this.compressor);
    sub.start(now);
    sub.stop(now + 0.5);

    // 2. Low-passed sawtooth crunch
    const crunch = ctx.createOscillator();
    const crunchFilter = ctx.createBiquadFilter();
    const crunchGain = ctx.createGain();
    crunch.type = 'sawtooth';
    crunch.frequency.setValueAtTime(145, now);
    crunch.frequency.exponentialRampToValueAtTime(40, now + 0.36);
    crunchFilter.type = 'lowpass';
    crunchFilter.frequency.setValueAtTime(650, now);
    crunchFilter.frequency.exponentialRampToValueAtTime(90, now + 0.36);
    crunchGain.gain.setValueAtTime(0.36, now);
    crunchGain.gain.exponentialRampToValueAtTime(0.001, now + 0.36);
    crunch.connect(crunchFilter);
    crunchFilter.connect(crunchGain);
    crunchGain.connect(this.compressor);
    crunch.start(now);
    crunch.stop(now + 0.38);

    // 3. Low-passed noise roar
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const noiseFilter = ctx.createBiquadFilter();
    const noiseGain = ctx.createGain();
    noiseFilter.type = 'lowpass';
    noiseFilter.frequency.setValueAtTime(1800, now);
    noiseFilter.frequency.exponentialRampToValueAtTime(200, now + 0.6);
    noiseGain.gain.setValueAtTime(0.58, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, now + 0.6);
    noise.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(this.compressor);
    noise.start(now);
    noise.stop(now + 0.62);
  }

  playRoundOutcome(outcome: RoundOutcome): void {
    const ctx = this.getRunningContext();
    if (!ctx || !this.compressor) return;
    if (!this.canTrigger('outcome', 120)) return;

    const baseTime = ctx.currentTime + 0.16;
    const notes =
      outcome === 'win'
        ? [523.25, 659.25, 783.99] // C5 -> E5 -> G5
        : outcome === 'loss'
          ? [349.23, 261.63] // F4 -> C4
          : [392.0, 392.0]; // G4 -> G4

    notes.forEach((freq, idx) => {
      const start = baseTime + idx * 0.085;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, start);
      gain.gain.setValueAtTime(0.26, start);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.13);
      osc.connect(gain);
      gain.connect(this.compressor!);
      osc.start(start);
      osc.stop(start + 0.14);
    });
  }

  private scheduleUiClick(ctx: AudioContext): void {
    if (!this.compressor) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(820, now);
    osc.frequency.exponentialRampToValueAtTime(520, now + 0.035);
    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.035);
    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.04);
  }

  playUiClick(): void {
    if (!this.enabled || !this.canTrigger('ui', 25)) return;
    this.unlock();
    const ctx = this.ctx;
    if (!ctx || !this.compressor) return;

    if (ctx.state === 'running') {
      this.scheduleUiClick(ctx);
    } else if (ctx.state === 'suspended') {
      void ctx
        .resume()
        .then(() => {
          if (this.enabled && this.ctx && this.ctx.state === 'running') {
            this.detachGestureListeners();
            this.scheduleUiClick(this.ctx);
          }
        })
        .catch(() => {});
    }
  }

  destroy(): void {
    this.detachGestureListeners();
    if (this.ctx) {
      this.ctx.onstatechange = null;
      void this.ctx.close().catch(() => {});
      this.ctx = null;
      this.masterGain = null;
      this.compressor = null;
      this.noiseBuffer = null;
    }
  }
}
