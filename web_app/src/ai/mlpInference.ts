export interface MLPModelJSON {
  name: string;
  obs_dim: number;
  action_dims: [number, number, number] | number[];
  hidden_dims: number[];
  activation: string;
  use_bounce_raycast: boolean;
  fire_safety_mask?: boolean;
  weights: number[][][];
  biases: number[][];
}

export interface ActionProbabilities {
  move: [number, number, number];
  turn: [number, number, number];
  fire: [number, number];
}

export interface MLPInferenceResult {
  action: [number, number, number];
  logits: number[];
  probs: ActionProbabilities;
}

function softmax(slice: number[]): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < slice.length; i++) {
    if (slice[i] > maxVal) maxVal = slice[i];
  }
  const exps = new Array<number>(slice.length);
  let sum = 0;
  for (let i = 0; i < slice.length; i++) {
    const e = Math.exp(slice[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < slice.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

function argmax(slice: number[]): number {
  let bestIdx = 0;
  let bestVal = slice[0];
  for (let i = 1; i < slice.length; i++) {
    if (slice[i] > bestVal) {
      bestVal = slice[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

export class MLPActor {
  public readonly name: string;
  public readonly obsDim: number;
  public readonly actionDims: [number, number, number];
  public readonly hiddenDims: number[];
  public readonly activation: string;
  public readonly useBounceRaycast: boolean;
  public readonly fireSafetyMask: boolean;
  private readonly weights: Float32Array[];
  private readonly biases: Float32Array[];
  private readonly layerInDims: number[];
  private readonly layerOutDims: number[];

  constructor(model: MLPModelJSON) {
    this.name = model.name;
    this.obsDim = model.obs_dim;
    this.actionDims = [
      model.action_dims[0] ?? 3,
      model.action_dims[1] ?? 3,
      model.action_dims[2] ?? 2,
    ];
    this.hiddenDims = model.hidden_dims;
    this.activation = (model.activation || 'tanh').toLowerCase();
    this.useBounceRaycast = model.use_bounce_raycast ?? true;
    this.fireSafetyMask = model.fire_safety_mask ?? false;

    this.weights = [];
    this.biases = [];
    this.layerInDims = [];
    this.layerOutDims = [];

    for (let l = 0; l < model.weights.length; l++) {
      const wMat = model.weights[l];
      const bVec = model.biases[l];
      const outDim = wMat.length;
      const inDim = wMat[0].length;
      const flatW = new Float32Array(outDim * inDim);
      const flatB = new Float32Array(outDim);

      for (let r = 0; r < outDim; r++) {
        flatB[r] = bVec[r];
        const row = wMat[r];
        const rowOff = r * inDim;
        for (let c = 0; c < inDim; c++) {
          flatW[rowOff + c] = row[c];
        }
      }
      this.weights.push(flatW);
      this.biases.push(flatB);
      this.layerInDims.push(inDim);
      this.layerOutDims.push(outDim);
    }
  }

  forwardLogits(obs: Float32Array | number[]): number[] {
    let x = new Float32Array(this.obsDim);
    for (let i = 0; i < this.obsDim; i++) {
      x[i] = obs[i];
    }

    const numLayers = this.weights.length;
    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const inDim = this.layerInDims[l];
      const outDim = this.layerOutDims[l];
      const next = new Float32Array(outDim);
      const isHidden = l < numLayers - 1;

      for (let r = 0; r < outDim; r++) {
        let sum = b[r];
        const rowOff = r * inDim;
        for (let c = 0; c < inDim; c++) {
          sum += x[c] * w[rowOff + c];
        }
        if (isHidden) {
          if (this.activation === 'tanh') {
            next[r] = Math.tanh(sum);
          } else if (this.activation === 'relu') {
            next[r] = sum > 0 ? sum : 0;
          } else {
            throw new Error(`Unsupported activation: ${this.activation}`);
          }
        } else {
          next[r] = sum;
        }
      }
      x = next;
    }

    const out = Array.from(x);
    if (this.fireSafetyMask && this.useBounceRaycast && obs.length > 101 && obs[101] < 0.5) {
      const fireIdx = this.actionDims[0] + this.actionDims[1] + 1;
      out[fireIdx] = -10000.0;
    }
    return out;
  }

  actionProbs(logits: number[]): ActionProbabilities {
    const [d0, d1, d2] = this.actionDims;
    const move = softmax(logits.slice(0, d0)) as [number, number, number];
    const turn = softmax(logits.slice(d0, d0 + d1)) as [number, number, number];
    const fire = softmax(logits.slice(d0 + d1, d0 + d1 + d2)) as [number, number];
    return { move, turn, fire };
  }

  predict(obs: Float32Array | number[], deterministic: boolean = true): MLPInferenceResult {
    const logits = this.forwardLogits(obs);
    const probs = this.actionProbs(logits);
    if (deterministic) {
      return {
        action: [argmax(probs.move), argmax(probs.turn), argmax(probs.fire)],
        logits,
        probs,
      };
    }

    const sampleHead = (p: number[]): number => {
      const u = Math.random();
      let cdf = 0;
      for (let i = 0; i < p.length; i++) {
        cdf += p[i];
        if (u <= cdf) return i;
      }
      return p.length - 1;
    };

    return {
      action: [sampleHead(probs.move), sampleHead(probs.turn), sampleHead(probs.fire)],
      logits,
      probs,
    };
  }
}

export async function loadMLPModel(url: string): Promise<MLPActor> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to load model from ${url}: ${resp.status} ${resp.statusText}`);
  }
  const json = (await resp.json()) as MLPModelJSON;
  return new MLPActor(json);
}
