import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, type Decision, type Page } from "../api";
import { DailyActions } from "../components/charts";
import { ErrorNote, Figures, Loading, PageHead, Section, useAsync } from "../components/layout";
import { count, dateOnly, dateTime, maskAccount, money, pct, prob, TYPOLOGY_TITLES } from "../format";

const TABS = {
  open: { label: "Open holds", params: { action: "HOLD", status: "OPEN", sort: "priority" } },
  reviewed: { label: "All holds", params: { action: "HOLD", sort: "time" } },
  warned: { label: "Warnings", params: { action: "WARN", sort: "time" } },
  all: { label: "All decisions", params: { sort: "time" } },
} as const;
type Tab = keyof typeof TABS;

export function DecisionTable({ page, showStatus = true }: { page: Page<Decision>; showStatus?: boolean }) {
  const navigate = useNavigate();
  if (!page.items.length) return <div className="empty">No payments here.</div>;
  return (
    <table className="ledger">
      <thead>
        <tr>
          <th>Time (UTC)</th>
          <th>Decision</th>
          <th className="hide-sm">Customer</th>
          <th>Payee</th>
          <th className="r">Amount</th>
          <th className="r">Scam risk</th>
          <th className="hide-sm">Likely type</th>
          <th className="hide-sm">Strongest reason</th>
          <th className="r hide-sm">Cost avoided</th>
          {showStatus && <th className="hide-sm">Status</th>}
        </tr>
      </thead>
      <tbody>
        {page.items.map((d) => (
          <tr key={d.decision_id} className="link" onClick={() => navigate(`/decisions/${d.decision_id}`)}>
            <td className="mono">{dateTime(d.created_at)}</td>
            <td><span className={`stamp ${d.action}`}>{d.action}</span></td>
            <td className="mono hide-sm">{d.customer_id}</td>
            <td>{d.payee_name ?? "Unknown payee"}<div className="sub mono">{maskAccount(d.payee_id)}</div></td>
            <td className="r">{money(d.amount)}</td>
            <td className="r">{prob(d.probability)}</td>
            <td className="hide-sm">{TYPOLOGY_TITLES[d.likely_typology] ?? d.likely_typology}</td>
            <td className="hide-sm wrap">{d.reasons.find((r) => r.direction === "increases_risk")?.text ?? "–"}</td>
            <td className="r hide-sm">{money(d.expected_costs.ALLOW - d.expected_costs[d.action])}</td>
            {showStatus && <td className="hide-sm"><span className="status">{d.status.replace("_", " ")}</span></td>}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function QueuePage() {
  const [params, setParams] = useSearchParams();
  const tab = (params.get("tab") as Tab) in TABS ? (params.get("tab") as Tab) : "open";
  const offset = Number(params.get("offset") ?? 0);
  const daily = useAsync(() => api.daily(35), []);
  const policy = useAsync(() => fetch("/api/v1/policy").then((r) => r.json()) as Promise<{ config: { holds_per_day: number } }>, []);
  const [page, setPage] = useState<Page<Decision> | null>(null);
  const [error, setError] = useState<string>();
  const [counts, setCounts] = useState<Record<string, number>>({});

  useEffect(() => {
    setPage(null);
    api.decisions({ ...TABS[tab].params, limit: 25, offset }).then(setPage).catch((e) => setError(e.message));
  }, [tab, offset]);
  useEffect(() => {
    Promise.all((Object.keys(TABS) as Tab[]).map((t) => api.decisions({ ...TABS[t].params, limit: 1 }).then((p) => [t, p.total] as const)))
      .then((entries) => setCounts(Object.fromEntries(entries)))
      .catch(() => undefined);
  }, []);

  const days = daily.data ?? [];
  const last = days[days.length - 1];
  const totals = days.reduce((acc, d) => ({ n: acc.n + d.ALLOW + d.WARN + d.HOLD, w: acc.w + d.WARN, h: acc.h + d.HOLD }), { n: 0, w: 0, h: 0 });
  const capacity = policy.data?.config.holds_per_day ?? 0;

  return (
    <>
      <PageHead num="01" title="Review queue"
        dek="Payments the engine has stopped or warned on. Held payments wait for an analyst to call the customer, ranked by the expected loss a hold avoids." />
      {daily.error && <ErrorNote message={daily.error} />}
      {last && (
        <Figures items={[
          { label: `Scored on ${dateOnly(last.date)}`, value: count(last.ALLOW + last.WARN + last.HOLD), foot: `${money(last.amount, true)} in outbound payments` },
          { label: "Held that day", value: count(last.HOLD), unit: `of ${capacity}`, foot: "analyst capacity per day" },
          { label: "Warned that day", value: count(last.WARN), foot: `${pct(last.WARN / Math.max(last.ALLOW + last.WARN + last.HOLD, 1), 2)} of payments` },
          { label: "Open holds", value: count(counts.open ?? 0), foot: "waiting for a call" },
          { label: `Last ${days.length} days`, value: pct((totals.w + totals.h) / Math.max(totals.n, 1), 2), foot: `of ${count(totals.n)} payments got an intervention` },
        ]} />
      )}
      <Section title="Interventions by day" aside="each panel on its own scale">
        {days.length ? <DailyActions data={days} capacity={capacity} /> : <Loading />}
      </Section>
      <Section title="Payments">
        <div className="tabs" role="tablist">
          {(Object.keys(TABS) as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={t === tab} className={t === tab ? "on" : ""}
              onClick={() => setParams({ tab: t })}>
              {TABS[t].label}{counts[t] !== undefined && <span className="count">{count(counts[t])}</span>}
            </button>
          ))}
        </div>
        {error && <ErrorNote message={error} />}
        {page ? <DecisionTable page={page} showStatus={tab !== "open"} /> : <Loading />}
        {page && page.total > page.limit && (
          <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 14 }}>
            <button className="btn" disabled={offset === 0} onClick={() => setParams({ tab, offset: String(Math.max(offset - 25, 0)) })}>Newer</button>
            <button className="btn" disabled={offset + 25 >= page.total} onClick={() => setParams({ tab, offset: String(offset + 25) })}>Older</button>
            <span className="note mono">{count(offset + 1)}–{count(Math.min(offset + 25, page.total))} of {count(page.total)}</span>
          </div>
        )}
      </Section>
    </>
  );
}
