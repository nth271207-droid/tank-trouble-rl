const STORAGE_KEY = 'tank_trouble_sound';

export type RoundOutcome = 'win' | 'loss' | 'draw';

/**
 * Procedural Web Audio synthesizer for classic Tank Trouble sound effects.
 * Zero external audio files; lazily initializes and safely no-ops in headless/Node runs.
 */
export class SoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private enabled = true;
  private readonly lastPlayed = new Map<string, number>();

  constructor() {
    this.enabled = this.loadMuteState();
    if (typeof window !== 'undefined') {
      window.addEventListener('pointerdown', this.handleFirstGesture, { passive: true });
      window.addEventListener('keydown', this.handleFirstGesture, { passive: true });
    }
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
      // Ignore storage access errors in restricted contexts
    }
  }

  private readonly handleFirstGesture = (): void => {
    this.unlock();
    this.detachGestureListeners();
  };

  private detachGestureListeners(): void {
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerdown', this.handleFirstGesture);
      window.removeEventListener('keydown', this.handleFirstGesture);
    }
  }

  private ensureContext(): AudioContext | null {
    if (!this.enabled || typeof window === 'undefined') return null;

    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;

      try {
        const ctx = new AudioCtx();
        const compressor = ctx.createDynamicsCompressor();
        compressor.threshold.value = -14;
        compressor.knee.value = 18;
        compressor.ratio.value = 6;
        compressor.attack.value = 0.003;
        compressor.release.value = 0.12;

        const master = ctx.createGain();
        master.gain.value = 0.75;

        compressor.connect(master);
        master.connect(ctx.destination);

        // Pre-build a 1-second white noise buffer for cannon cracks and explosions
        const length = Math.max(1, Math.floor(ctx.sampleRate * 1.0));
        const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
        const data = buffer.getChannelData(0);
        for (let i = 0; i < length; i++) {
          data[i] = Math.random() * 2 - 1;
        }

        this.ctx = ctx;
        this.compressor = compressor;
        this.masterGain = master;
        this.noiseBuffer = buffer;
      } catch {
        return null;
      }
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {
        // Autoplay policies may keep context suspended until user gesture
      });
    }
    return this.ctx;
  }

  private canTrigger(tag: string, minIntervalMs: number): boolean {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const prev = this.lastPlayed.get(tag) ?? -Infinity;
    if (now - prev < minIntervalMs) return false;
    this.lastPlayed.set(tag, now);
    return true;
  }

  unlock(): void {
    if (!this.enabled) return;
    const ctx = this.ensureContext();
    if (ctx && ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(val: boolean): void {
    this.enabled = val;
    this.saveMuteState(val);
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setValueAtTime(val ? 0.75 : 0.0, this.ctx.currentTime);
    }
    if (val) {
      this.unlock();
    }
  }

  toggle(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  playFire(isPlayer: boolean): void {
    if (!this.enabled || !this.canTrigger('fire', 30)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor || !this.noiseBuffer) return;

    const now = ctx.currentTime;
    const jitter = 0.94 + Math.random() * 0.12;
    const baseFreq = (isPlayer ? 240 : 210) * jitter;

    // Punchy low-mid cannon thump
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(baseFreq, now);
    osc.frequency.exponentialRampToValueAtTime(55, now + 0.11);

    oscGain.gain.setValueAtTime(0.26, now);
    oscGain.gain.exponentialRampToValueAtTime(0.001, now + 0.11);

    osc.connect(oscGain);
    oscGain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.12);

    // Bandpassed noise muzzle crack
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(900 * jitter, now);
    filter.Q.setValueAtTime(1.1, now);

    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.22, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, now + 0.075);

    noise.connect(filter);
    filter.connect(noiseGain);
    noiseGain.connect(this.compressor);
    noise.start(now);
    noise.stop(now + 0.08);
  }

  playBounce(bounceCount: number): void {
    if (!this.enabled || !this.canTrigger('bounce', 35)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const jitter = 0.95 + Math.random() * 0.1;
    const startFreq = (620 + Math.min(bounceCount, 6) * 45) * jitter;

    // Metallic ricochet ping
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(startFreq, now);
    osc.frequency.exponentialRampToValueAtTime(310, now + 0.055);

    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.06);

    // Crisp wall-tap transient
    const clickOsc = ctx.createOscillator();
    const clickFilter = ctx.createBiquadFilter();
    const clickGain = ctx.createGain();
    clickOsc.type = 'square';
    clickOsc.frequency.setValueAtTime(1800 * jitter, now);
    clickFilter.type = 'highpass';
    clickFilter.frequency.setValueAtTime(1200, now);

    clickGain.gain.setValueAtTime(0.045, now);
    clickGain.gain.exponentialRampToValueAtTime(0.001, now + 0.025);

    clickOsc.connect(clickFilter);
    clickFilter.connect(clickGain);
    clickGain.connect(this.compressor);
    clickOsc.start(now);
    clickOsc.stop(now + 0.03);
  }

  playBulletExpire(): void {
    if (!this.enabled || !this.canTrigger('expire', 55)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(380, now);
    osc.frequency.exponentialRampToValueAtTime(160, now + 0.045);

    gain.gain.setValueAtTime(0.055, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.045);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.05);
  }

  playExplosion(): void {
    if (!this.enabled || !this.canTrigger('explosion', 60)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor || !this.noiseBuffer) return;

    const now = ctx.currentTime;

    // 1. Sub-bass sine drop
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(110, now);
    sub.frequency.exponentialRampToValueAtTime(28, now + 0.42);
    subGain.gain.setValueAtTime(0.45, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.42);
    sub.connect(subGain);
    subGain.connect(this.compressor);
    sub.start(now);
    sub.stop(now + 0.44);

    // 2. Low-passed sawtooth crunch
    const crunch = ctx.createOscillator();
    const crunchFilter = ctx.createBiquadFilter();
    const crunchGain = ctx.createGain();
    crunch.type = 'sawtooth';
    crunch.frequency.setValueAtTime(140, now);
    crunch.frequency.exponentialRampToValueAtTime(42, now + 0.32);
    crunchFilter.type = 'lowpass';
    crunchFilter.frequency.setValueAtTime(600, now);
    crunchFilter.frequency.exponentialRampToValueAtTime(90, now + 0.32);
    crunchGain.gain.setValueAtTime(0.22, now);
    crunchGain.gain.exponentialRampToValueAtTime(0.001, now + 0.32);
    crunch.connect(crunchFilter);
    crunchFilter.connect(crunchGain);
    crunchGain.connect(this.compressor);
    crunch.start(now);
    crunch.stop(now + 0.34);

    // 3. Low-passed noise roar
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const noiseFilter = ctx.createBiquadFilter();
    const noiseGain = ctx.createGain();
    noiseFilter.type = 'lowpass';
    noiseFilter.frequency.setValueAtTime(1600, now);
    noiseFilter.frequency.exponentialRampToValueAtTime(220, now + 0.55);
    noiseGain.gain.setValueAtTime(0.38, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, now + 0.55);
    noise.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(this.compressor);
    noise.start(now);
    noise.stop(now + 0.56);
  }

  playRoundOutcome(outcome: RoundOutcome): void {
    if (!this.enabled || !this.canTrigger('outcome', 120)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const baseTime = ctx.currentTime + 0.18;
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
      gain.gain.setValueAtTime(0.11, start);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.12);
      osc.connect(gain);
      gain.connect(this.compressor!);
      osc.start(start);
      osc.stop(start + 0.13);
    });
  }

  playUiClick(): void {
    if (!this.enabled || !this.canTrigger('ui', 25)) return;
    const ctx = this.ensureContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(750, now);
    osc.frequency.exponentialRampToValueAtTime(500, now + 0.025);
    gain.gain.setValueAtTime(0.05, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.025);
    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.03);
  }

  destroy(): void {
    this.detachGestureListeners();
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
      this.masterGain = null;
      this.compressor = null;
      this.noiseBuffer = null;
    }
  }
}
