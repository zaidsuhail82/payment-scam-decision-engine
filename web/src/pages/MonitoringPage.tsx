import { useState } from "react";
import { api } from "../api";
import { Heatmap, Legend, LineChart } from "../components/charts";
import { ErrorNote, Figures, Loading, PageHead, Section, useAsync } from "../components/layout";
import { count, dateOnly, fixed, pct, TYPOLOGY_TITLES } from "../format";

export function MonitoringPage() {
  const [tick, setTick] = useState(0);
  const [busy, setBusy] = useState(false);
  const snap = useAsync(() => api.monitoring(), [tick]);
  const refresh = async () => {
    setBusy(true);
    try { await api.refreshMonitoring(); setTick((t) => t + 1); } finally { setBusy(false); }
  };
  if (snap.error) return <ErrorNote message={snap.error} />;
  if (!snap.data) return <Loading />;
  const m = snap.data;
  const weeks = m.weeks;
  const top = m.features[0];
  const topWeek = top ? weeks.reduce((a, b) => (b.feature_psi[top.feature] > a.feature_psi[top.feature] ? b : a)) : undefined;
  const firstShift = top ? weeks.find((w) => w.feature_psi[top.feature] >= 0.25) : undefined;
  const reported = weeks.filter((w) => w.reported_no_intervention_share !== null);
  const worst = reported.reduce<typeof weeks[number] | undefined>((a, b) => (!a || (b.reported_no_intervention_share ?? 0) > (a.reported_no_intervention_share ?? 0) ? b : a), undefined);
  const missed: Record<string, number> = {};
  weeks.forEach((w) => Object.entries(w.missed_by_typology).forEach(([t, n]) => (missed[t] = (missed[t] ?? 0) + n)));
  const totalReported = weeks.reduce((a, w) => a + w.reported_scams, 0);
  const typologies = Object.keys(TYPOLOGY_TITLES);

  return (
    <>
      <PageHead num="05" title="Monitoring"
        dek="A weekly job compares live inputs with the calibration window and tracks outcomes as scam reports arrive. It reads only the bank's own records: decisions made and reports received so far."
        actions={m.refresh_enabled
          ? <button className="btn" onClick={refresh} disabled={busy}>{busy ? "Recomputing…" : "Recompute now"}</button>
          : <span className="note">Snapshot built when the demo data was loaded</span>} />
      <Figures items={[
        { label: "Weeks monitored", value: String(weeks.length), foot: `${dateOnly(weeks[0].start)} onwards` },
        { label: "Largest input shift", value: top ? fixed(top.peak_psi, 2) : "–", foot: top ? `PSI, ${top.label.toLowerCase()}` : "" },
        { label: "Scams reported so far", value: count(totalReported), foot: "late reports still to come" },
        { label: "Worst week, no intervention", value: worst ? pct(worst.reported_no_intervention_share, 0) : "–", foot: worst ? `week ${worst.week}, target ${pct(m.alpha, 0)}` : "" },
      ]} />

      {top && topWeek && (
        <div className="callout" style={{ marginTop: 26 }}>
          <p className="lead">
            {firstShift
              ? <>From week {firstShift.week} ({dateOnly(firstShift.start)}), <b>{top.label.toLowerCase()}</b> moved away from its reference distribution, peaking at a PSI of {fixed(top.peak_psi, 2)} in week {topWeek.week}.</>
              : <>No input moved beyond a PSI of 0.25. The largest shift was {top.label.toLowerCase()} at {fixed(top.peak_psi, 2)}.</>}
            {" "}Input drift is a reason to investigate, not proof the model is worse. The outcome tables below are the test of that.
          </p>
        </div>
      )}

      <Section title="Input stability" aside={`PSI against days ${m.reference_window[0]}–${m.reference_window[1]}; below 0.1 stable, above 0.25 a large shift`}>
        <Heatmap rows={m.features.map((f) => f.label)} cols={weeks.map((w) => `wk ${w.week}`)}
          values={m.features.map((f) => weeks.map((w) => w.feature_psi[f.feature]))} />
      </Section>

      <div className="cols half">
        <Section title="Score distribution" aside="PSI of the calibrated probability">
          <LineChart x={{ domain: [1, Math.max(weeks.length, 2)], label: "week", ticks: weeks.map((w) => w.week), format: (v) => String(v) }}
            y={{ domain: [0, Math.max(0.3, ...weeks.map((w) => w.score_psi)) * 1.1], label: "PSI", format: (v) => v.toFixed(2) }}
            series={[{ name: "score PSI", colour: "var(--ink)", points: weeks.map((w) => [w.week, w.score_psi]), dots: true }]}
            refY={{ value: 0.25, label: "large shift" }} height={240} />
        </Section>
        <Section title="Scams with no intervention" aside="among scams reported so far">
          <LineChart x={{ domain: [1, Math.max(weeks.length, 2)], label: "week", ticks: weeks.map((w) => w.week), format: (v) => String(v) }}
            y={{ domain: [0, Math.max(0.3, ...reported.map((w) => w.reported_no_intervention_share ?? 0)) * 1.1], label: "share", format: (v) => pct(v, 0) }}
            series={[{ name: "no intervention", colour: "var(--hold)", points: reported.map((w) => [w.week, w.reported_no_intervention_share ?? 0]), dots: true }]}
            refY={{ value: m.alpha, label: `alpha ${pct(m.alpha, 0)}` }} height={240} />
          <Legend items={[{ name: "reported scams that were allowed with no warning or hold", colour: "var(--hold)" }]} />
        </Section>
      </div>

      <Section title="Outcomes by week" aside="reports arrive late; recent weeks are incomplete">
        <table className="ledger">
          <thead>
            <tr><th>Week</th><th className="r">Payments</th><th className="r">Mean risk</th><th className="r">Reported scams</th>
              <th className="r">Held</th><th className="r">No intervention</th>
              {typologies.map((t) => <th key={t} className="r hide-sm">{TYPOLOGY_TITLES[t]}</th>)}</tr>
          </thead>
          <tbody>
            {weeks.map((w) => (
              <tr key={w.week}>
                <td>{w.week} <span className="sub">from {dateOnly(w.start)}</span></td>
                <td className="r">{count(w.payments)}</td>
                <td className="r">{pct(w.mean_probability, 3)}</td>
                <td className="r">{w.reported_scams}</td>
                <td className="r">{pct(w.reported_held_share, 0)}</td>
                <td className="r">{pct(w.reported_no_intervention_share, 0)}</td>
                {typologies.map((t) => (
                  <td key={t} className="r hide-sm">{w.reported_by_typology[t] ?? 0}{w.missed_by_typology[t] ? <span className="sub"> ({w.missed_by_typology[t]} missed)</span> : null}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="figure-caption">
          Missed scams so far by type: {Object.entries(missed).sort((a, b) => b[1] - a[1]).map(([t, n]) => `${TYPOLOGY_TITLES[t]} ${n}`).join(", ") || "none"}.
          Investment and romance scams are often reported weeks later, so their numbers for recent weeks will rise.
        </p>
      </Section>
    </>
  );
}
