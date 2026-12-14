export interface MatchupMetrics {
  matches: number;
  wins: number;
  losses: number;
  draws: number;
  self_kills: number;
  win_rate: number;
  loss_rate: number;
  draw_rate: number;
  self_kill_rate: number;
  avg_episode_length_steps: number;
  avg_episode_length_sec: number;
}

export interface RLModelBundle {
  model_file: string;
  use_bounce_raycast: boolean;
  vs_RandomBot?: MatchupMetrics;
  vs_RuleBasedBot?: MatchupMetrics;
  vs_LaikaBot?: MatchupMetrics;
}

export interface TrainingHistoryEntry {
  update: number;
  global_step: number;
  stage: number;
  win_rate: number;
  self_kill_rate: number;
  avg_return: number;
  avg_ep_len: number;
  pg_loss: number;
  v_loss: number;
  entropy: number;
  sps: number;
}

export interface ExperimentMetricsData {
  generated_at: string;
  eval_matches: number;
  baselines: Record<string, MatchupMetrics>;
  rl_models: Record<string, RLModelBundle>;
  training_history: TrainingHistoryEntry[];
}

export function computeMovingAverage(values: number[], window: number): number[] {
  if (values.length === 0) return [];
  const w = Math.max(1, Math.floor(window));
  if (w <= 1) return values.slice();

  const out = new Array<number>(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= w) {
      sum -= values[i - w];
    }
    const count = Math.min(i + 1, w);
    out[i] = sum / count;
  }
  return out;
}

function pctStr(rate: number | undefined): string {
  if (rate === undefined || !Number.isFinite(rate)) return '—';
  return `${(rate * 100).toFixed(1)}%`;
}

function formatStepLabel(steps: number): string {
  if (steps >= 1_000_000) {
    return `${(steps / 1_000_000).toFixed(steps % 1_000_000 === 0 ? 0 : 1)}M`;
  }
  if (steps >= 1_000) {
    return `${Math.round(steps / 1_000)}k`;
  }
  return String(steps);
}

function formatTimestamp(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString('vi-VN', { hour12: false });
}

interface ComparisonRow {
  label: string;
  sublabel: string;
  highlight?: boolean;
  vsRandom?: MatchupMetrics;
  vsRule?: MatchupMetrics;
  vsLaika?: MatchupMetrics;
}

export class MetricsPanel {
  private readonly container: HTMLElement;
  private data: ExperimentMetricsData | null = null;
  private loading = false;

  constructor(container: HTMLElement) {
    this.container = container;
  }

  async ensureLoaded(force: boolean = false): Promise<void> {
    if (this.loading) return;
    if (this.data && !force) {
      this.render(this.data);
      return;
    }

    this.loading = true;
    this.container.innerHTML = `
      <div class="metrics-state-card">
        <div class="metrics-spinner"></div>
        <p>Đang tải báo cáo thực nghiệm từ <code>./models/metrics.json</code>...</p>
      </div>
    `;

    try {
      const cacheBust = force ? `?t=${Date.now()}` : '';
      const resp = await fetch(`./models/metrics.json${cacheBust}`);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      const json = (await resp.json()) as ExperimentMetricsData;
      this.data = json;
      this.render(json);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.container.innerHTML = `
        <div class="metrics-state-card error">
          <h3>Không thể tải dữ liệu metrics.json</h3>
          <p>${this.escapeHtml(msg)}</p>
          <button id="metrics-retry-btn" type="button" class="btn">Thử tải lại</button>
        </div>
      `;
      this.container.querySelector('#metrics-retry-btn')?.addEventListener('click', () => {
        void this.ensureLoaded(true);
      });
    } finally {
      this.loading = false;
    }
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  private buildComparisonRows(data: ExperimentMetricsData): ComparisonRow[] {
    const b = data.baselines ?? {};
    const rl = data.rl_models ?? {};
    return [
      {
        label: 'Random Bot',
        sublabel: 'Baseline ngẫu nhiên',
        vsRandom: b['RandomBot_vs_RandomBot'],
      },
      {
        label: 'Rule-Based AI',
        sublabel: 'Laika-lite (BFS + Bounce Aim)',
        vsRandom: b['RuleBasedBot_vs_RandomBot'],
        vsRule: b['RuleBasedBot_vs_RuleBasedBot'],
      },
      {
        label: 'Laika Pro',
        sublabel: 'Full Heuristic + Lead Aim + Dodge',
        vsRandom: b['LaikaBot_vs_RandomBot'],
        vsRule: b['LaikaBot_vs_RuleBasedBot'],
        vsLaika: b['LaikaBot_vs_LaikaBot'],
      },
      {
        label: 'RL Easy',
        sublabel: rl['rl_easy']?.model_file ?? 'bot_easy.json',
        vsRandom: rl['rl_easy']?.vs_RandomBot,
        vsRule: rl['rl_easy']?.vs_RuleBasedBot,
        vsLaika: rl['rl_easy']?.vs_LaikaBot,
      },
      {
        label: 'RL Medium',
        sublabel: rl['rl_medium']?.model_file ?? 'bot_medium.json',
        vsRandom: rl['rl_medium']?.vs_RandomBot,
        vsRule: rl['rl_medium']?.vs_RuleBasedBot,
        vsLaika: rl['rl_medium']?.vs_LaikaBot,
      },
      {
        label: 'RL Hard (PPO)',
        sublabel: rl['rl_hard']?.model_file ?? 'bot_hard.json',
        highlight: true,
        vsRandom: rl['rl_hard']?.vs_RandomBot,
        vsRule: rl['rl_hard']?.vs_RuleBasedBot,
        vsLaika: rl['rl_hard']?.vs_LaikaBot,
      },
    ];
  }

  private renderLearningCurveSvg(history: TrainingHistoryEntry[]): string {
    if (history.length === 0) {
      return '<div class="muted">Chưa có dữ liệu training_history trong metrics.json.</div>';
    }

    const width = 620;
    const height = 280;
    const padL = 44;
    const padR = 16;
    const padT = 26;
    const padB = 34;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const minStep = history[0].global_step;
    const maxStep = Math.max(minStep + 1, history[history.length - 1].global_step);

    const xOf = (step: number): number =>
      padL + ((step - minStep) / (maxStep - minStep)) * plotW;
    const yOf = (pct: number): number =>
      padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

    const rawWins = history.map((h) => h.win_rate * 100);
    const rawSks = history.map((h) => h.self_kill_rate * 100);
    const smoothWin = computeMovingAverage(rawWins, Math.min(15, Math.max(3, Math.floor(history.length / 20))));
    const smoothSk = computeMovingAverage(rawSks, Math.min(15, Math.max(3, Math.floor(history.length / 20))));

    const toPolyline = (vals: number[]): string =>
      vals.map((v, idx) => `${xOf(history[idx].global_step).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');

    // Stage background bands
    const stageBands: Array<{ stage: number; x0: number; x1: number }> = [];
    for (let i = 0; i < history.length; i++) {
      const st = history[i].stage;
      const gx = xOf(history[i].global_step);
      if (stageBands.length === 0 || stageBands[stageBands.length - 1].stage !== st) {
        if (stageBands.length > 0) {
          stageBands[stageBands.length - 1].x1 = gx;
        }
        stageBands.push({ stage: st, x0: gx, x1: gx });
      } else {
        stageBands[stageBands.length - 1].x1 = gx;
      }
    }
    if (stageBands.length > 0) {
      stageBands[stageBands.length - 1].x1 = padL + plotW;
    }

    const stageSvg = stageBands
      .map((b, idx) => {
        const fill =
          b.stage === 1
            ? 'rgba(56, 189, 248, 0.05)'
            : b.stage === 2
              ? 'rgba(16, 185, 129, 0.05)'
              : 'rgba(168, 85, 247, 0.06)';
        const w = Math.max(2, b.x1 - b.x0);
        const label = b.stage === 3 ? 'Stage 3 (Self-Play / Mixed League)' : `Stage ${b.stage}`;
        return `
          <rect x="${b.x0.toFixed(1)}" y="${padT}" width="${w.toFixed(1)}" height="${plotH}" fill="${fill}" />
          ${idx > 0 ? `<line x1="${b.x0.toFixed(1)}" y1="${padT}" x2="${b.x0.toFixed(1)}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.3)" stroke-dasharray="4 4" />` : ''}
          ${w > 70 ? `<text x="${(b.x0 + 8).toFixed(1)}" y="${padT + 14}" class="chart-stage-label">${label}</text>` : ''}
        `;
      })
      .join('');

    // Horizontal Y gridlines (0..100%)
    const yTicks = [0, 20, 40, 60, 80, 100];
    const yGridSvg = yTicks
      .map((t) => {
        const y = yOf(t).toFixed(1);
        return `
          <line x1="${padL}" y1="${y}" x2="${padL + plotW}" y2="${y}" stroke="rgba(148,163,184,0.14)" />
          <text x="${padL - 7}" y="${Number(y) + 3.5}" text-anchor="end" class="chart-axis-text">${t}%</text>
        `;
      })
      .join('');

    // X ticks (5 labels)
    const xTicksCount = 4;
    const xGridSvg = Array.from({ length: xTicksCount + 1 }, (_, i) => {
      const step = minStep + ((maxStep - minStep) * i) / xTicksCount;
      const x = xOf(step).toFixed(1);
      return `
        <line x1="${x}" y1="${padT + plotH}" x2="${x}" y2="${padT + plotH + 4}" stroke="rgba(148,163,184,0.35)" />
        <text x="${x}" y="${padT + plotH + 18}" text-anchor="middle" class="chart-axis-text">${formatStepLabel(Math.round(step))}</text>
      `;
    }).join('');

    return `
      <div class="chart-svg-wrap">
        <svg id="learning-curve-svg" viewBox="0 0 ${width} ${height}" class="chart-svg" role="img" aria-label="Biểu đồ Win Rate và Self-Kill Rate qua quá trình huấn luyện">
          ${stageSvg}
          ${yGridSvg}
          ${xGridSvg}
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" />
          <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" />

          <polyline fill="none" stroke="rgba(56, 189, 248, 0.25)" stroke-width="1.2" points="${toPolyline(rawWins)}" />
          <polyline fill="none" stroke="rgba(251, 113, 133, 0.25)" stroke-width="1.2" points="${toPolyline(rawSks)}" />

          <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linejoin="round" points="${toPolyline(smoothWin)}" />
          <polyline fill="none" stroke="#fb7185" stroke-width="2.3" stroke-linejoin="round" points="${toPolyline(smoothSk)}" />

          <line id="lc-crosshair" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="rgba(226,232,240,0.45)" stroke-dasharray="3 3" visibility="hidden" />
          <circle id="lc-dot-win" cx="0" cy="0" r="4" fill="#38bdf8" stroke="#020617" stroke-width="1.5" visibility="hidden" />
          <circle id="lc-dot-sk" cx="0" cy="0" r="4" fill="#fb7185" stroke="#020617" stroke-width="1.5" visibility="hidden" />

          <rect id="lc-hover-zone" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor: crosshair" />
        </svg>
        <div id="lc-tooltip" class="chart-tooltip" hidden></div>
      </div>
      <div class="chart-legend">
        <span><i class="legend-line sky"></i>Win Rate (TB trượt)</span>
        <span><i class="legend-line sky-raw"></i>Win Rate (Raw)</span>
        <span><i class="legend-line red"></i>Suicide / Self-Kill (TB trượt)</span>
        <span><i class="legend-line red-raw"></i>Suicide Rate (Raw)</span>
      </div>
    `;
  }

  private renderComparisonBarSvg(rows: ComparisonRow[]): string {
    const width = 520;
    const height = 280;
    const padL = 42;
    const padR = 14;
    const padT = 22;
    const padB = 46;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const yOf = (pct: number): number =>
      padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

    const yGrid = [0, 25, 50, 75, 100]
      .map((t) => {
        const y = yOf(t).toFixed(1);
        return `
          <line x1="${padL}" y1="${y}" x2="${padL + plotW}" y2="${y}" stroke="rgba(148,163,184,0.14)" />
          <text x="${padL - 6}" y="${Number(y) + 3.5}" text-anchor="end" class="chart-axis-text">${t}%</text>
        `;
      })
      .join('');

    const groupW = plotW / rows.length;
    const barW = Math.min(18, (groupW - 14) / 3);
    const barColors = ['#38bdf8', '#10b981', '#a855f7'];

    const barsSvg = rows
      .map((row, rIdx) => {
        const gx = padL + rIdx * groupW + groupW / 2;
        const series = [row.vsRandom, row.vsRule, row.vsLaika];
        const availableCount = series.filter((s) => s !== undefined).length;
        const totalBarsW = availableCount * barW + Math.max(0, availableCount - 1) * 3;
        let cursorX = gx - totalBarsW / 2;

        const groupBars = series
          .map((m, sIdx) => {
            if (!m) return '';
            const pct = m.win_rate * 100;
            const y = yOf(pct);
            const h = Math.max(2, padT + plotH - y);
            const bx = cursorX;
            cursorX += barW + 3;
            return `
              <rect x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${barColors[sIdx]}" opacity="${row.highlight ? '1' : '0.88'}">
                <title>${row.label} — ${['vs Random', 'vs Rule AI', 'vs Laika Pro'][sIdx]}: ${pct.toFixed(1)}% Win | ${(m.self_kill_rate * 100).toFixed(1)}% SK</title>
              </rect>
              <text x="${(bx + barW / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" class="chart-bar-val">${Math.round(pct)}</text>
            `;
          })
          .join('');

        const shortName = row.label.replace(' (PPO)', '').replace('-Based', '');
        return `
          ${groupBars}
          <text x="${gx.toFixed(1)}" y="${padT + plotH + 17}" text-anchor="middle" class="chart-axis-text ${row.highlight ? 'hl' : ''}">${shortName}</text>
        `;
      })
      .join('');

    return `
      <div class="chart-svg-wrap">
        <svg viewBox="0 0 ${width} ${height}" class="chart-svg" role="img" aria-label="So sánh tỷ lệ thắng các Agent">
          ${yGrid}
          <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" />
          <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="rgba(148,163,184,0.35)" />
          ${barsSvg}
        </svg>
      </div>
      <div class="chart-legend">
        <span><i class="legend-swatch" style="background:#38bdf8"></i>vs RandomBot</span>
        <span><i class="legend-swatch" style="background:#10b981"></i>vs Rule AI</span>
        <span><i class="legend-swatch" style="background:#a855f7"></i>vs Laika Pro</span>
      </div>
    `;
  }

  private renderCellStats(m: MatchupMetrics | undefined): string {
    if (!m) return '<td class="num muted">—</td>';
    const winPct = m.win_rate * 100;
    const skPct = m.self_kill_rate * 100;
    const winCls = winPct >= 58 ? 'badge-good' : winPct < 25 ? 'badge-warn' : '';
    const skCls = skPct >= 15 ? 'badge-warn' : '';
    return `
      <td class="num">
        <span class="metric-win ${winCls}">${winPct.toFixed(1)}%</span>
        <span class="metric-sk ${skCls}">SK ${skPct.toFixed(1)}%</span>
      </td>
    `;
  }

  private attachLearningCurveInteractions(history: TrainingHistoryEntry[]): void {
    const svg = this.container.querySelector('#learning-curve-svg') as SVGSVGElement | null;
    const zone = this.container.querySelector('#lc-hover-zone') as SVGRectElement | null;
    const crosshair = this.container.querySelector('#lc-crosshair') as SVGLineElement | null;
    const dotWin = this.container.querySelector('#lc-dot-win') as SVGCircleElement | null;
    const dotSk = this.container.querySelector('#lc-dot-sk') as SVGCircleElement | null;
    const tooltip = this.container.querySelector('#lc-tooltip') as HTMLDivElement | null;
    if (!svg || !zone || !crosshair || !dotWin || !dotSk || !tooltip || history.length === 0) return;

    const width = 620;
    const height = 280;
    const padL = 44;
    const padR = 16;
    const padT = 26;
    const padB = 34;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const minStep = history[0].global_step;
    const maxStep = Math.max(minStep + 1, history[history.length - 1].global_step);

    const xOf = (step: number): number =>
      padL + ((step - minStep) / (maxStep - minStep)) * plotW;
    const yOf = (pct: number): number =>
      padT + plotH - (Math.max(0, Math.min(100, pct)) / 100) * plotH;

    zone.addEventListener('mousemove', (e: MouseEvent) => {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return;
      const svgX = ((e.clientX - rect.left) / rect.width) * width;
      const targetStep = minStep + Math.max(0, Math.min(1, (svgX - padL) / plotW)) * (maxStep - minStep);

      let nearest = history[0];
      let bestDiff = Math.abs(nearest.global_step - targetStep);
      for (let i = 1; i < history.length; i++) {
        const diff = Math.abs(history[i].global_step - targetStep);
        if (diff < bestDiff) {
          bestDiff = diff;
          nearest = history[i];
        }
      }

      const cx = xOf(nearest.global_step);
      const cyWin = yOf(nearest.win_rate * 100);
      const cySk = yOf(nearest.self_kill_rate * 100);

      crosshair.setAttribute('x1', cx.toFixed(1));
      crosshair.setAttribute('x2', cx.toFixed(1));
      crosshair.setAttribute('visibility', 'visible');
      dotWin.setAttribute('cx', cx.toFixed(1));
      dotWin.setAttribute('cy', cyWin.toFixed(1));
      dotWin.setAttribute('visibility', 'visible');
      dotSk.setAttribute('cx', cx.toFixed(1));
      dotSk.setAttribute('cy', cySk.toFixed(1));
      dotSk.setAttribute('visibility', 'visible');

      tooltip.innerHTML = `
        <strong>Update #${nearest.update}</strong> · Step ${nearest.global_step.toLocaleString('en-US')} (Stage ${nearest.stage})<br />
        Win Rate: <b>${(nearest.win_rate * 100).toFixed(1)}%</b> · Suicide: <b>${(nearest.self_kill_rate * 100).toFixed(1)}%</b><br />
        Return: ${nearest.avg_return.toFixed(2)} · Entropy: ${nearest.entropy.toFixed(3)} · ${nearest.sps.toFixed(0)} sps
      `;
      tooltip.hidden = false;
      const leftPct = (cx / width) * 100;
      tooltip.style.left = leftPct > 58 ? `${Math.max(8, leftPct - 36)}%` : `${Math.min(62, leftPct + 2)}%`;
    });

    zone.addEventListener('mouseleave', () => {
      crosshair.setAttribute('visibility', 'hidden');
      dotWin.setAttribute('visibility', 'hidden');
      dotSk.setAttribute('visibility', 'hidden');
      tooltip.hidden = true;
    });
  }

  private render(data: ExperimentMetricsData): void {
    const rows = this.buildComparisonRows(data);
    const rlHard = data.rl_models?.['rl_hard'];
    const laikaVsRule = data.baselines?.['LaikaBot_vs_RuleBasedBot'];
    const history = data.training_history ?? [];
    const totalTrainSteps = history.length > 0 ? history[history.length - 1].global_step : 0;

    this.container.innerHTML = `
      <div class="metrics-header-bar panel-card">
        <div>
          <h2>Báo cáo Thực nghiệm Khoa học (AI Metrics)</h2>
          <p class="subtitle">
            Nguồn: <code>web_app/public/models/metrics.json</code> · Cập nhật: ${formatTimestamp(data.generated_at)}
            · Đánh giá cố định seed: <strong>${data.eval_matches} trận / cặp đấu</strong>
          </p>
        </div>
        <button id="metrics-refresh-btn" type="button" class="btn">Tải lại số liệu</button>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <span class="kpi-label">RL Hard vs RandomBot</span>
          <strong class="kpi-value accent-blue">${pctStr(rlHard?.vs_RandomBot?.win_rate)}</strong>
          <small>Self-kill: ${pctStr(rlHard?.vs_RandomBot?.self_kill_rate)} · TB ${rlHard?.vs_RandomBot?.avg_episode_length_sec ?? '—'}s/trận</small>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">RL Hard vs Rule-Based AI</span>
          <strong class="kpi-value accent-green">${pctStr(rlHard?.vs_RuleBasedBot?.win_rate)}</strong>
          <small>Self-kill: ${pctStr(rlHard?.vs_RuleBasedBot?.self_kill_rate)} (vs Laika Pro: ${pctStr(laikaVsRule?.win_rate)})</small>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">RL Hard vs Laika Pro</span>
          <strong class="kpi-value accent-purple">${pctStr(rlHard?.vs_LaikaBot?.win_rate)}</strong>
          <small>Self-kill: ${pctStr(rlHard?.vs_LaikaBot?.self_kill_rate)} · TB ${rlHard?.vs_LaikaBot?.avg_episode_length_sec ?? '—'}s/trận</small>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Quy mô huấn luyện PPO</span>
          <strong class="kpi-value">${history.length} updates</strong>
          <small>${totalTrainSteps.toLocaleString('en-US')} bước · Mạng 104 → 384×384×192 → [3,3,2]</small>
        </div>
      </div>

      <div class="charts-grid">
        <div class="panel-card chart-card">
          <div class="panel-header">
            <h3>Đường cong học: Win Rate &amp; Suicide Rate</h3>
            <span class="pill-small">Di chuột vào biểu đồ để soi điểm</span>
          </div>
          ${this.renderLearningCurveSvg(history)}
        </div>

        <div class="panel-card chart-card">
          <div class="panel-header">
            <h3>So sánh Tỷ lệ thắng (${data.eval_matches} trận / đối thủ)</h3>
            <span class="pill-small">Baselines vs PPO</span>
          </div>
          ${this.renderComparisonBarSvg(rows)}
        </div>
      </div>

      <div class="panel-card">
        <div class="panel-header">
          <h3>Bảng đối chứng chi tiết (${data.eval_matches} trận cố định seed)</h3>
          <span class="pill-small">SK = Tỷ lệ tự bắn trúng mình</span>
        </div>
        <div class="table-scroll">
          <table class="metrics-table">
            <thead>
              <tr>
                <th>Tác nhân / Checkpoint</th>
                <th class="num">vs RandomBot</th>
                <th class="num">vs Rule-Based AI</th>
                <th class="num">vs Laika Pro</th>
                <th class="num">Thời lượng TB (vs Rule / Laika)</th>
              </tr>
            </thead>
            <tbody>
              ${rows
                .map((row) => {
                  const durRule = row.vsRule ? `${row.vsRule.avg_episode_length_sec.toFixed(2)}s` : '—';
                  const durLaika = row.vsLaika ? `${row.vsLaika.avg_episode_length_sec.toFixed(2)}s` : '—';
                  return `
                    <tr class="${row.highlight ? 'row-highlight' : ''}">
                      <td>
                        <strong>${row.label}</strong>
                        <small class="row-sub">${row.sublabel}</small>
                      </td>
                      ${this.renderCellStats(row.vsRandom)}
                      ${this.renderCellStats(row.vsRule)}
                      ${this.renderCellStats(row.vsLaika)}
                      <td class="num muted">${durRule} / ${durLaika}</td>
                    </tr>
                  `;
                })
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div class="panel-card">
        <h3>Tóm tắt kiến trúc &amp; phương pháp khoa học</h3>
        <div class="methodology-grid">
          <div class="method-item">
            <strong>1. Mô hình hóa MDP (Ego-Centric 104 chiều)</strong>
            <p>
              Bao gồm 12 tia cảm biến tường, 3 tia ngắm nảy tường tối đa 3 lần nảy, đường dẫn ngắn nhất BFS/A*,
              Top-6 đạn nguy hiểm kèm radar dự báo nảy tường 0–2 lần, và trạng thái nòng an toàn.
              Hành động đồng thời <code>MultiDiscrete([3, 3, 2])</code>.
            </p>
          </div>
          <div class="method-item">
            <strong>2. Động lực học 2D &amp; Parity Python–TS &lt; 1e-5</strong>
            <p>
              Bước mô phỏng cố định <code>dt = 1/30s</code>, gia tốc CPU bằng <code>Numba @njit</code>,
              PRNG mê cung <code>Mulberry32</code> và engine <code>TypeScript</code> đọc chung <code>shared/config.json</code>,
              đạt sai số khớp tuyệt đối <code>&lt; 1e-5</code> trên Vitest 100 bước.
            </p>
          </div>
          <div class="method-item">
            <strong>3. Huấn luyện Hybrid BC + Mixed-League PPO</strong>
            <p>
              Khởi tạo từ Behavioral Cloning lọc trận thắng rồi tinh chỉnh bằng PPO trên GPU RTX 4050 CUDA,
              giảm dần KL anchor về 0 trong giải đấu hỗn hợp (Laika Pro, Rule AI, Self-Play Pool).
            </p>
          </div>
        </div>
      </div>
    `;

    this.container.querySelector('#metrics-refresh-btn')?.addEventListener('click', () => {
      void this.ensureLoaded(true);
    });
    this.attachLearningCurveInteractions(history);
  }
}
