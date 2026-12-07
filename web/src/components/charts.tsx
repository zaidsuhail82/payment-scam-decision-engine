import { scaleBand, scaleLinear, scaleLog, scaleTime } from "d3-scale";
import { line as d3line } from "d3-shape";
import type { Action, DailyStat, Reason } from "../api";
import { money, prob } from "../format";

export const ACTION_COLOUR: Record<Action, string> = { ALLOW: "var(--allow)", WARN: "var(--warn)", HOLD: "var(--hold)" };

interface Axis {
  domain: [number, number];
  log?: boolean;
  label?: string;
  ticks?: number[];
  format?: (v: number) => string;
}
interface Series {
  name: string;
  colour: string;
  points: [number, number][];
  dash?: string;
  width?: number;
  dots?: boolean;
}

/** Multi-series line chart. Axes are drawn as hairlines with mono labels. */
export function LineChart({ series, x, y, width = 640, height = 300, diagonal = false, refY }: {
  series: Series[]; x: Axis; y: Axis; width?: number; height?: number; diagonal?: boolean;
  refY?: { value: number; label: string };
}) {
  const m = { top: 12, right: 16, bottom: 38, left: 52 };
  const sx = (x.log ? scaleLog() : scaleLinear()).domain(x.domain).range([m.left, width - m.right]);
  const sy = (y.log ? scaleLog() : scaleLinear()).domain(y.domain).range([height - m.bottom, m.top]);
  const xt = x.ticks ?? sx.ticks(6);
  const yt = y.ticks ?? sy.ticks(5);
  const fx = x.format ?? ((v: number) => String(v));
  const fy = y.format ?? ((v: number) => String(v));
  const path = d3line<[number, number]>().x((d) => sx(d[0])).y((d) => sy(d[1]));
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img">
      <g className="grid">
        {yt.map((t) => <line key={`gy${t}`} x1={m.left} x2={width - m.right} y1={sy(t)} y2={sy(t)} />)}
      </g>
      <g className="axis">
        <line x1={m.left} x2={width - m.right} y1={height - m.bottom} y2={height - m.bottom} />
        {xt.map((t) => (
          <g key={`x${t}`} transform={`translate(${sx(t)},${height - m.bottom})`}>
            <line y2={4} />
            <text y={16} textAnchor="middle">{fx(t)}</text>
          </g>
        ))}
        {yt.map((t) => <text key={`y${t}`} x={m.left - 8} y={sy(t) + 3} textAnchor="end">{fy(t)}</text>)}
      </g>
      {x.label && <text x={(m.left + width - m.right) / 2} y={height - 4} textAnchor="middle">{x.label}</text>}
      {y.label && <text transform={`translate(12,${(m.top + height - m.bottom) / 2}) rotate(-90)`} textAnchor="middle">{y.label}</text>}
      {diagonal && (
        <line x1={sx(Math.max(x.domain[0], y.domain[0]))} y1={sy(Math.max(x.domain[0], y.domain[0]))}
          x2={sx(Math.min(x.domain[1], y.domain[1]))} y2={sy(Math.min(x.domain[1], y.domain[1]))}
          stroke="var(--rule-strong)" strokeDasharray="3 3" />
      )}
      {refY && (
        <g>
          <line x1={m.left} x2={width - m.right} y1={sy(refY.value)} y2={sy(refY.value)} stroke="var(--ink)" strokeDasharray="4 3" />
          <text x={width - m.right} y={sy(refY.value) - 5} textAnchor="end" style={{ fill: "var(--ink)" }}>{refY.label}</text>
        </g>
      )}
      {series.map((s) => (
        <g key={s.name}>
          <path d={path(s.points) ?? ""} fill="none" stroke={s.colour} strokeWidth={s.width ?? 1.6} strokeDasharray={s.dash} />
          {s.dots && s.points.map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={2.6} fill={s.colour} />)}
        </g>
      ))}
    </svg>
  );
}

export function Legend({ items }: { items: { name: string; colour: string; dash?: boolean; square?: boolean }[] }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.name}>
          <i className={i.square ? "sq" : ""} style={{ background: i.dash ? `repeating-linear-gradient(90deg, ${i.colour} 0 4px, transparent 4px 7px)` : i.colour }} />
          {i.name}
        </span>
      ))}
    </div>
  );
}

/** Warnings and holds per day as two aligned panels, each on its own scale, with analyst capacity on the holds. */
export function DailyActions({ data, capacity, width = 900 }: { data: DailyStat[]; capacity: number; width?: number }) {
  if (!data.length) return null;
  const m = { left: 44, right: 8 };
  const panel = 92;
  const gap = 30;
  const height = panel * 2 + gap + 26;
  const sx = scaleBand<string>().domain(data.map((d) => d.date)).range([m.left, width - m.right]).padding(0.22);
  const warnY = scaleLinear().domain([0, Math.max(...data.map((d) => d.WARN)) * 1.1]).range([panel, 14]).nice();
  const holdTop = panel + gap;
  const holdY = scaleLinear().domain([0, Math.max(capacity, ...data.map((d) => d.HOLD)) * 1.25]).range([holdTop + panel, holdTop + 14]).nice();
  const every = Math.ceil(data.length / 9);
  const w = sx.bandwidth();
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Warnings and holds per day">
      <text className="title" x={m.left} y={8}>Warnings</text>
      <g className="grid">{warnY.ticks(3).map((t) => <line key={t} x1={m.left} x2={width - m.right} y1={warnY(t)} y2={warnY(t)} />)}</g>
      {warnY.ticks(3).map((t) => <text key={`w${t}`} x={m.left - 8} y={warnY(t) + 3} textAnchor="end">{t}</text>)}
      {data.map((d) => <rect key={`w${d.date}`} x={sx(d.date)} width={w} y={warnY(d.WARN)} height={warnY(0) - warnY(d.WARN)} fill="var(--warn)" />)}

      <text className="title" x={m.left} y={holdTop + 8}>Holds</text>
      <g className="grid">{holdY.ticks(3).map((t) => <line key={t} x1={m.left} x2={width - m.right} y1={holdY(t)} y2={holdY(t)} />)}</g>
      {holdY.ticks(3).map((t) => <text key={`h${t}`} x={m.left - 8} y={holdY(t) + 3} textAnchor="end">{t}</text>)}
      {data.map((d) => <rect key={`h${d.date}`} x={sx(d.date)} width={w} y={holdY(d.HOLD)} height={holdY(0) - holdY(d.HOLD)} fill="var(--hold)" />)}
      <line x1={m.left} x2={width - m.right} y1={holdY(capacity)} y2={holdY(capacity)} stroke="var(--ink)" strokeDasharray="4 3" />
      <text x={width - m.right} y={holdY(capacity) - 4} textAnchor="end" style={{ fill: "var(--ink)" }}>analyst capacity {capacity} per day</text>
      {data.map((d, i) => i % every === 0 && <text key={`d${d.date}`} x={(sx(d.date) ?? 0) + w / 2} y={height - 4} textAnchor="middle">{d.date.slice(5)}</text>)}
    </svg>
  );
}

/** Reason codes as rows: the fact on the left, a diverging bar of its log-odds contribution on the right.
 * Plain HTML rather than SVG so the text wraps on narrow screens. */
export function Contributions({ reasons }: { reasons: Reason[]; width?: number }) {
  if (!reasons.length) return <p className="note">No single factor moved this score by much.</p>;
  const max = Math.max(...reasons.map((r) => Math.abs(r.contribution)), 0.5);
  return (
    <div className="reasons" role="list" aria-label="Factors behind the risk score">
      {reasons.map((r) => {
        const share = (Math.abs(r.contribution) / max) * 50;
        const up = r.contribution > 0;
        return (
          <div className="reason" role="listitem" key={r.feature}>
            <div className="reason-text"><b>{r.label}</b><span>{r.text}</span></div>
            <div className="reason-bar" aria-hidden="true">
              <i className={up ? "up" : "down"} style={up ? { left: "50%", width: `${share}%` } : { right: "50%", width: `${share}%` }} />
            </div>
            <div className="reason-value">{up ? "+" : "−"}{Math.abs(r.contribution).toFixed(2)}</div>
          </div>
        );
      })}
      <div className="reason legend-row" aria-hidden="true">
        <div />
        <div className="reason-axis"><span>reduces risk</span><span>increases risk</span></div>
        <div />
      </div>
    </div>
  );
}

/** Horizontal bars with values on the right. */
export function HBars({ items, format, width = 520, colour = "var(--ink)", highlight }: {
  items: { label: string; value: number }[]; format: (v: number) => string; width?: number; colour?: string; highlight?: string;
}) {
  const row = 24;
  const labelW = width * 0.42;
  const max = Math.max(...items.map((i) => i.value), 1e-9);
  const sx = scaleLinear().domain([0, max]).range([0, width - labelW - 70]);
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${items.length * row + 4}`} role="img" style={{ maxWidth: width }}>
      {items.map((it, i) => (
        <g key={it.label} transform={`translate(0,${i * row})`}>
          <text x={labelW - 10} y={15} textAnchor="end" style={{ fill: "var(--ink-2)", fontFamily: "var(--sans)", fontSize: 11.5 }}>{it.label}</text>
          <rect x={labelW} y={6} width={Math.max(sx(it.value), 1)} height={11} fill={it.label === highlight ? "var(--hold)" : colour} />
          <text x={labelW + sx(it.value) + 6} y={15}>{format(it.value)}</text>
        </g>
      ))}
    </svg>
  );
}

/** Feature-by-week heatmap of population stability index. */
export function Heatmap({ rows, cols, values, width = 900 }: { rows: string[]; cols: string[]; values: number[][]; width?: number }) {
  const labelW = 300;
  const cell = 26;
  const cw = (width - labelW - 10) / Math.max(cols.length, 1);
  const shade = (v: number) =>
    v < 0.1 ? "var(--paper-sunk)" : v < 0.25 ? "var(--warn-tint)" : v < 0.5 ? "#d99c6a" : "var(--hold)";
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${rows.length * cell + 30}`} role="img" aria-label="Population stability index by feature and week">
      {cols.map((c, j) => <text key={c} x={labelW + j * cw + cw / 2} y={12} textAnchor="middle">{c}</text>)}
      {rows.map((r, i) => (
        <g key={r} transform={`translate(0,${20 + i * cell})`}>
          <text x={labelW - 10} y={cell / 2 + 4} textAnchor="end" style={{ fill: "var(--ink-2)", fontFamily: "var(--sans)", fontSize: 11.5 }}>{r}</text>
          {cols.map((c, j) => {
            const v = values[i][j];
            return (
              <g key={c}>
                <rect x={labelW + j * cw + 1} y={1} width={cw - 2} height={cell - 2} fill={shade(v)} />
                <text x={labelW + j * cw + cw / 2} y={cell / 2 + 4} textAnchor="middle"
                  style={{ fill: v >= 0.5 ? "var(--paper)" : "var(--ink-2)" }}>{v.toFixed(2)}</text>
              </g>
            );
          })}
        </g>
      ))}
    </svg>
  );
}

/** Powers of ten inside the domain, plus 2x and 5x steps when the domain spans less than two decades. */
export function logTicks([lo, hi]: [number, number]): number[] {
  const out: number[] = [];
  const steps = Math.log10(hi / lo) < 2 ? [1, 2, 5] : [1];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const s of steps) {
      const v = s * 10 ** e;
      if (v >= lo && v <= hi) out.push(v);
    }
  }
  return out;
}

/** A customer's recent payments over time on a log amount scale. */
export function PaymentTimeline({ payments, current, width = 640, height = 190 }: {
  payments: { decision_id: string; created_at: string; amount: number; action: Action }[]; current: string; width?: number; height?: number;
}) {
  if (payments.length < 2) return <p className="note">Not enough payment history to draw.</p>;
  const m = { top: 12, right: 12, bottom: 26, left: 58 };
  const times = payments.map((p) => new Date(p.created_at));
  const amounts = payments.map((p) => p.amount);
  const sx = scaleTime().domain([Math.min(...times.map(Number)), Math.max(...times.map(Number))]).range([m.left, width - m.right]);
  const sy = scaleLog().domain([Math.max(Math.min(...amounts) * 0.8, 1), Math.max(...amounts) * 1.25]).range([height - m.bottom, m.top]);
  const ticks = logTicks(sy.domain() as [number, number]);
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Customer payment history">
      <g className="grid">{ticks.map((t) => <line key={t} x1={m.left} x2={width - m.right} y1={sy(t)} y2={sy(t)} />)}</g>
      {ticks.map((t) => <text key={`a${t}`} x={m.left - 8} y={sy(t) + 3} textAnchor="end">{money(t, true)}</text>)}
      {sx.ticks(5).map((t) => <text key={String(t)} x={sx(t)} y={height - 8} textAnchor="middle">{t.toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })}</text>)}
      {payments.map((p, i) => {
        const isCurrent = p.decision_id === current;
        return (
          <g key={p.decision_id}>
            {isCurrent && <line x1={sx(times[i])} x2={sx(times[i])} y1={m.top} y2={height - m.bottom} stroke="var(--ink)" strokeDasharray="2 3" />}
            <rect x={sx(times[i]) - (isCurrent ? 5 : 3)} y={sy(p.amount) - (isCurrent ? 5 : 3)} width={isCurrent ? 10 : 6} height={isCurrent ? 10 : 6}
              fill={p.action === "ALLOW" ? "var(--ink-2)" : ACTION_COLOUR[p.action]} stroke={isCurrent ? "var(--ink)" : "none"} />
          </g>
        );
      })}
    </svg>
  );
}

export function ProbabilityScale({ value, floor }: { value: number; floor: number }) {
  const width = 360;
  const sx = scaleLog().domain([1e-5, 1]).range([8, width - 8]).clamp(true);
  const ticks = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1];
  return (
    <svg className="chart" viewBox={`0 0 ${width} 54`} role="img" aria-label="Calibrated scam probability">
      <line x1={8} x2={width - 8} y1={22} y2={22} stroke="var(--rule-strong)" />
      {ticks.map((t) => (
        <g key={t}><line x1={sx(t)} x2={sx(t)} y1={18} y2={26} stroke="var(--rule-strong)" /><text x={sx(t)} y={42} textAnchor="middle">{prob(t)}</text></g>
      ))}
      <line x1={sx(floor)} x2={sx(floor)} y1={8} y2={30} stroke="var(--warn)" strokeDasharray="2 2" />
      <text x={sx(floor)} y={6} textAnchor="middle" style={{ fill: "var(--warn)" }}>risk floor</text>
      <rect x={sx(value) - 6} y={16} width={12} height={12} fill="var(--ink)" />
    </svg>
  );
}
