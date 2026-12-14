import { afterEach, describe, expect, it, vi } from 'vitest';

import { SoundEngine } from '../src/audio/soundEffects';

class FakeParam {
  public value = 0;
  setValueAtTime(v: number): void {
    this.value = v;
  }
  exponentialRampToValueAtTime(v: number): void {
    this.value = v;
  }
}

class FakeNode {
  connect(): void {}
}

class FakeOscillator extends FakeNode {
  public type = 'sine';
  public frequency = new FakeParam();
  public started = false;
  public stopped = false;
  start(): void {
    this.started = true;
  }
  stop(): void {
    this.stopped = true;
  }
}

class FakeBufferSource extends FakeNode {
  public buffer: unknown = null;
  public started = false;
  public stopped = false;
  start(): void {
    this.started = true;
  }
  stop(): void {
    this.stopped = true;
  }
}

class FakeAudioContext {
  public state: 'suspended' | 'running' | 'closed' = 'suspended';
  public currentTime = 1.0;
  public sampleRate = 44100;
  public destination = new FakeNode();
  public onstatechange: (() => void) | null = null;
  public oscillators: FakeOscillator[] = [];
  public bufferSources: FakeBufferSource[] = [];
  public resumeCalls = 0;
  public resumeSucceeds = true;

  createDynamicsCompressor() {
    return Object.assign(new FakeNode(), {
      threshold: new FakeParam(),
      knee: new FakeParam(),
      ratio: new FakeParam(),
      attack: new FakeParam(),
      release: new FakeParam(),
    });
  }

  createGain() {
    return Object.assign(new FakeNode(), { gain: new FakeParam() });
  }

  createBiquadFilter() {
    return Object.assign(new FakeNode(), {
      type: 'lowpass',
      frequency: new FakeParam(),
      Q: new FakeParam(),
    });
  }

  createBuffer(_channels: number, length: number) {
    const arr = new Float32Array(length);
    return { getChannelData: () => arr };
  }

  createOscillator() {
    const osc = new FakeOscillator();
    this.oscillators.push(osc);
    return osc;
  }

  createBufferSource() {
    const src = new FakeBufferSource();
    this.bufferSources.push(src);
    return src;
  }

  resume(): Promise<void> {
    this.resumeCalls++;
    if (this.resumeSucceeds) {
      this.state = 'running';
      this.onstatechange?.();
    }
    return Promise.resolve();
  }

  close(): Promise<void> {
    this.state = 'closed';
    return Promise.resolve();
  }
}

function installFakeWindow(audioCtxRef: { instance: FakeAudioContext | null }) {
  const listeners = new Map<string, Set<EventListener>>();
  const storage = new Map<string, string>();

  const fakeWin = {
    AudioContext: vi.fn(() => {
      const ctx = new FakeAudioContext();
      audioCtxRef.instance = ctx;
      return ctx;
    }),
    localStorage: {
      getItem: (k: string) => storage.get(k) ?? null,
      setItem: (k: string, v: string) => {
        storage.set(k, v);
      },
    },
    addEventListener: (evt: string, fn: EventListener) => {
      if (!listeners.has(evt)) listeners.set(evt, new Set());
      listeners.get(evt)!.add(fn);
    },
    removeEventListener: (evt: string, fn: EventListener) => {
      listeners.get(evt)?.delete(fn);
    },
  };

  vi.stubGlobal('window', fakeWin);
  return { listeners, storage };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('SoundEngine', () => {
  it('safely no-ops in Node environment without window/AudioContext', () => {
    const engine = new SoundEngine();
    expect(engine.isEnabled()).toBe(true);
    expect(() => {
      engine.playFire(true);
      engine.playBounce(1);
      engine.playBulletExpire();
      engine.playExplosion();
      engine.playRoundOutcome('win');
      engine.playUiClick();
      engine.destroy();
    }).not.toThrow();
  });

  it('does not schedule simulation audio before user-gesture unlock and detaches listeners only once running', async () => {
    const ref: { instance: FakeAudioContext | null } = { instance: null };
    const { listeners } = installFakeWindow(ref);

    const engine = new SoundEngine();
    expect(listeners.get('click')?.size).toBe(1);
    expect(listeners.get('keydown')?.size).toBe(1);

    // Simulation ticks before user gesture should not create/schedule on suspended context
    engine.playFire(false);
    engine.playBounce(2);
    expect(ref.instance).toBeNull();

    // User gesture unlock transitions context to running and removes gesture listeners
    engine.unlock();
    await Promise.resolve();
    expect(ref.instance).not.toBeNull();
    expect(ref.instance!.state).toBe('running');
    expect(listeners.get('click')?.size).toBe(0);
    expect(listeners.get('keydown')?.size).toBe(0);

    // Once running, all SFX trigger cleanly
    engine.playFire(true);
    engine.playBounce(3);
    engine.playBulletExpire();
    engine.playExplosion();
    engine.playRoundOutcome('win');
    engine.playUiClick();

    expect(ref.instance!.oscillators.length).toBeGreaterThanOrEqual(8);
    expect(ref.instance!.oscillators.every((o) => o.started && o.stopped)).toBe(true);
    expect(ref.instance!.bufferSources.length).toBeGreaterThanOrEqual(3);

    // Muting stops subsequent sounds and persists in localStorage
    expect(engine.toggle()).toBe(false);
    const oscBeforeMute = ref.instance!.oscillators.length;
    engine.playExplosion();
    expect(ref.instance!.oscillators.length).toBe(oscBeforeMute);

    engine.destroy();
  });
});
