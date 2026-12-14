import './style.css';
import { type ActionProbabilities } from './ai/mlpInference';
import {
  BOT_DISPLAY_NAME,
  type BotKind,
  GameController,
  type GameMode,
  type HudState,
} from './ui/gameController';
import { MetricsPanel } from './ui/metricsPanel';

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing DOM element #${id}`);
  return node as T;
}

const canvas = el<HTMLCanvasElement>('arena-canvas');
const modeSelect = el<HTMLSelectElement>('mode-select');
const opponentSelect = el<HTMLSelectElement>('opponent-select');
const opponentGroup = el<HTMLDivElement>('opponent-group');
const bot0Select = el<HTMLSelectElement>('bot0-select');
const bot1Select = el<HTMLSelectElement>('bot1-select');
const botMatchupGroup = el<HTMLDivElement>('bot-matchup-group');
const xrayTargetSelect = el<HTMLSelectElement>('xray-target-select');
const xrayTargetGroup = el<HTMLDivElement>('xray-target-group');
const xrayToggle = el<HTMLInputElement>('xray-toggle');
const soundToggle = el<HTMLInputElement>('sound-toggle');
const btnNewMaze = el<HTMLButtonElement>('btn-new-maze');
const btnPause = el<HTMLButtonElement>('btn-pause');
const btnReset = el<HTMLButtonElement>('btn-reset');
const tabArenaBtn = el<HTMLButtonElement>('tab-arena');
const tabMetricsBtn = el<HTMLButtonElement>('tab-metrics');
const arenaView = el<HTMLElement>('arena-view');
const metricsView = el<HTMLElement>('metrics-view');

const p0NameEl = el<HTMLSpanElement>('p0-name');
const p1NameEl = el<HTMLSpanElement>('p1-name');
const score0El = el<HTMLSpanElement>('score-0');
const score1El = el<HTMLSpanElement>('score-1');
const ammo0El = el<HTMLDivElement>('ammo-0');
const ammo1El = el<HTMLDivElement>('ammo-1');
const seedEl = el<HTMLSpanElement>('seed-badge');
const timerEl = el<HTMLSpanElement>('timer-badge');
const bannerEl = el<HTMLDivElement>('status-banner');
const xrayTargetEl = el<HTMLSpanElement>('xray-target-label');
const probContainer = el<HTMLDivElement>('prob-bars');
const controlsHintEl = el<HTMLDivElement>('controls-hint');
const xrayLegendEl = el<HTMLDivElement>('xray-legend');

function renderAmmoPips(container: HTMLElement, remaining: number, max: number, colorClass: string): void {
  let html = '';
  for (let i = 0; i < max; i++) {
    html += `<span class="ammo-pip ${i < remaining ? colorClass : 'empty'}"></span>`;
  }
  container.innerHTML = html;
}

function renderProbBar(label: string, prob: number, highlight: boolean): string {
  const pct = Math.round(prob * 100);
  return `
    <div class="prob-row ${highlight ? 'active' : ''}">
      <span class="prob-label">${label}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
      <span class="prob-pct">${pct}%</span>
    </div>
  `;
}

function renderProbs(probs: ActionProbabilities | null): void {
  if (!probs) {
    probContainer.innerHTML = '<div class="muted">Waiting for AI telemetry...</div>';
    return;
  }
  const mMax = Math.max(...probs.move);
  const tMax = Math.max(...probs.turn);
  const fMax = Math.max(...probs.fire);

  probContainer.innerHTML = `
    <div class="prob-group">
      <div class="prob-title">Move</div>
      ${renderProbBar('Rev', probs.move[0], probs.move[0] === mMax)}
      ${renderProbBar('Idle', probs.move[1], probs.move[1] === mMax)}
      ${renderProbBar('Fwd', probs.move[2], probs.move[2] === mMax)}
    </div>
    <div class="prob-group">
      <div class="prob-title">Turn</div>
      ${renderProbBar('Left', probs.turn[0], probs.turn[0] === tMax)}
      ${renderProbBar('Hold', probs.turn[1], probs.turn[1] === tMax)}
      ${renderProbBar('Right', probs.turn[2], probs.turn[2] === tMax)}
    </div>
    <div class="prob-group">
      <div class="prob-title">Fire</div>
      ${renderProbBar('Hold', probs.fire[0], probs.fire[0] === fMax)}
      ${renderProbBar('Fire', probs.fire[1], probs.fire[1] === fMax)}
    </div>
  `;
}

function updateHud(state: HudState): void {
  const isBotVsBot = state.mode === 'bot_vs_bot';
  const isMirror = isBotVsBot && state.bot0 === state.bot1;
  p0NameEl.textContent =
    state.mode === 'human_vs_ai'
      ? 'Player'
      : isMirror
        ? `${BOT_DISPLAY_NAME[state.bot0]} (Green)`
        : BOT_DISPLAY_NAME[state.bot0];
  p1NameEl.textContent = isMirror
    ? `${BOT_DISPLAY_NAME[state.bot1]} (Red)`
    : BOT_DISPLAY_NAME[state.bot1];

  score0El.textContent = String(state.score0);
  score1El.textContent = String(state.score1);
  renderAmmoPips(ammo0El, state.ammo0, state.maxBullets, 'green');
  renderAmmoPips(ammo1El, state.ammo1, state.maxBullets, 'red');
  seedEl.textContent = `Seed #${state.seed}`;
  timerEl.textContent = `${state.roundTimeSec.toFixed(1)}s / 45s`;
  bannerEl.textContent = state.statusBanner;

  opponentGroup.style.display = isBotVsBot ? 'none' : 'flex';
  botMatchupGroup.style.display = isBotVsBot ? 'grid' : 'none';
  xrayTargetGroup.style.display = isBotVsBot ? 'flex' : 'none';
  controlsHintEl.hidden = isBotVsBot;
  xrayLegendEl.hidden = !state.xrayEnabled;

  opponentSelect.value = state.bot1;
  bot0Select.value = state.bot0;
  bot1Select.value = state.bot1;
  xrayTargetSelect.value = String(state.xrayTankIndex);

  xrayToggle.checked = state.xrayEnabled;
  soundToggle.checked = state.soundEnabled;
  btnPause.textContent = state.paused ? 'Resume (P)' : 'Pause (P)';
  xrayTargetEl.textContent = state.xrayTargetLabel;
  renderProbs(state.probs);
}

const controller = new GameController(canvas, updateHud);
const metricsPanel = new MetricsPanel(metricsView);
let wasPausedBeforeMetrics = false;

function switchTab(tab: 'arena' | 'metrics'): void {
  const showMetrics = tab === 'metrics';
  tabArenaBtn.classList.toggle('active', !showMetrics);
  tabMetricsBtn.classList.toggle('active', showMetrics);
  arenaView.hidden = showMetrics;
  metricsView.hidden = !showMetrics;

  if (showMetrics) {
    wasPausedBeforeMetrics = controller.isPaused();
    controller.setPaused(true);
    void metricsPanel.ensureLoaded();
  } else if (!wasPausedBeforeMetrics) {
    controller.setPaused(false);
  }
}

tabArenaBtn.addEventListener('click', () => switchTab('arena'));
tabMetricsBtn.addEventListener('click', () => switchTab('metrics'));

modeSelect.addEventListener('change', () => {
  modeSelect.blur();
  void controller.setMode(modeSelect.value as GameMode);
});

opponentSelect.addEventListener('change', () => {
  opponentSelect.blur();
  void controller.setBot1(opponentSelect.value as BotKind);
});

bot0Select.addEventListener('change', () => {
  bot0Select.blur();
  void controller.setBot0(bot0Select.value as BotKind);
});

bot1Select.addEventListener('change', () => {
  bot1Select.blur();
  void controller.setBot1(bot1Select.value as BotKind);
});

xrayTargetSelect.addEventListener('change', () => {
  xrayTargetSelect.blur();
  controller.setXRayTank(Number(xrayTargetSelect.value) === 1 ? 1 : 0);
});

xrayToggle.addEventListener('change', () => {
  xrayToggle.blur();
  controller.toggleXRay();
});

soundToggle.addEventListener('change', () => {
  soundToggle.blur();
  controller.toggleSound();
});

btnNewMaze.addEventListener('click', () => {
  btnNewMaze.blur();
  controller.newMaze();
});
btnPause.addEventListener('click', () => {
  btnPause.blur();
  controller.togglePause();
});
btnReset.addEventListener('click', () => {
  btnReset.blur();
  controller.resetMatch();
});

void controller.start();
