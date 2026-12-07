import { api, type ModelMetrics } from "../api";
import { HBars, Legend, LineChart } from "../components/charts";
import { ErrorNote, Figures, Loading, PageHead, Section, useAsync } from "../components/layout";
import { count, fixed, pct, TYPOLOGY_TITLES } from "../format";

const SERIES = [
  { key: "lightgbm", name: "LightGBM", colour: "var(--hold)" },
  { key: "logistic", name: "Logistic regression", colour: "var(--slate)" },
  { key: "rules", name: "Rule points", colour: "var(--warn)" },
];

const FEATURE_TEXT: Record<string, string> = {
  payee_confidence: "Payee confidence score", pair_escalation: "Increase on last payment to payee",
  cust_outflow_24h_share: "Share of balance sent in 24h", confirm_dwell_log: "Time on confirmation screen",
  amount_log: "Amount", payee_first_seen_days: "Days since payee first seen", pair_days_since_first: "Days since first paid payee",
  session_seconds_log: "Session length", cust_amount_z: "Amount versus usual", payee_added_minutes_log: "Minutes since payee added",
  hour_cos: "Time of day (cos)", hour_sin: "Time of day (sin)", cust_tenure_years: "Customer tenure", cust_amount_to_max: "Amount versus largest",
  amount_to_balance: "Share of balance", active_call: "Phone call active", payee_inflow_7d_log: "Payee inflow, 7 days",
  payee_fanin_7d: "Payee fan-in, 7 days", payee_first_payer_share_7d: "Payee first-time payer share", is_new_payee: "New payee",
  cop_no_match: "CoP no match", cop_match: "CoP match", remote_access: "Remote access", cust_age_band: "Age band",
  pair_recent_count: "Recent payments to payee", pair_recent_sum_log: "Recent amount sent to payee", cust_payments_30d: "Payments in 30 days",
  cust_days_since_last: "Days since last payment", device_known: "Known device", ref_goods: "Reference: goods",
  ref_personal: "Reference: personal", ref_safe: "Reference: safe account", ref_investment: "Reference: investing",
  ref_crypto: "Reference: crypto", ref_fee: "Reference: fee", ref_empty: "Reference empty", cust_payments_24h: "Payments in 24h",
  cust_new_payees_7d: "New payees in 7 days", cust_vulnerable: "Vulnerable", is_weekend: "Weekend", channel_web: "Web channel",
  cop_close_match: "CoP close match", cop_unavailable: "CoP unavailable",
};

function MetricsRow({ name, m }: { name: string; m: ModelMetrics }) {
  return (
    <tr className={name === "lightgbm" ? "emph" : ""}>
      <td>{m.title}</td>
      <td className="r">{fixed(m.pr_auc)}{m.pr_auc_ci && <div className="sub">{fixed(m.pr_auc_ci.low)}–{fixed(m.pr_auc_ci.high)}</div>}</td>
      <td className="r hide-sm">{fixed(m.roc_auc, 4)}</td>
      <td className="r">{pct(m.at_1pct.recall)}</td>
      <td className="r hide-sm">{pct(m.at_1pct.precision)}</td>
      <td className="r">{pct(m.at_1pct.value_recall)}</td>
      <td className="r hide-sm">{pct(m.at_0_5pct.recall)}</td>
      <td className="r hide-sm">{m.ece !== undefined ? m.ece.toExponential(1) : "–"}</td>
    </tr>
  );
}

export function ModelsPage() {
  const card = useAsync(() => api.model(), []);
  if (card.error) return <ErrorNote message={card.error} />;
  if (!card.data) return <Loading />;
  const c = card.data;
  const base = ["rules", "logistic", "lightgbm"];
  const ablations = Object.keys(c.models).filter((k) => k.startsWith("lightgbm_without"));
  const rel = c.curves.reliability;
  // Bins with no observed scams cannot be drawn on a log axis, so they are left out.
  const relPoints = (k: string) => rel[k].filter((r) => r.observed > 0 && r.predicted > 0).map((r) => [r.predicted, r.observed] as [number, number]);
  const win = c.windows;
  const span = (k: string) => `days ${win[k][0]}–${win[k][1]}`;
  const before = c.periods.before_drift.lightgbm;
  const after = c.periods.after_drift.lightgbm;
  const weighted = Number(c.selection.chosen.scale_pos_weight) !== 1;

  return (
    <>
      <PageHead num="04" title="Models"
        dek={<>Three ways to rank payments by scam risk, trained on {span("train_days")} and compared on {span("test_days")}. Results are from the
          synthetic ledger, with scams far more common than in real banking ({pct(c.data.scam_payments / c.data.payments, 2)} of
          payments), so precision here is higher than it would be in practice. The comparisons between models are the point.</>} />
      <Figures items={[
        { label: "Payments", value: count(c.data.payments), foot: `${count(c.data.scam_payments)} scam payments` },
        { label: "Training window", value: count(c.data.splits.train.payments), foot: `${count(c.data.splits.train.scams)} scams` },
        { label: "Calibration window", value: count(c.data.splits.calibration.payments), foot: `${count(c.data.splits.calibration.scams)} scams` },
        { label: "Test window", value: count(c.data.splits.test.payments), foot: `${count(c.data.splits.test.scams)} scams` },
      ]} />

      <Section title="Comparison on the test window" aside="95% intervals from a day-level block bootstrap">
        <table className="ledger">
          <thead>
            <tr><th>Model</th><th className="r">PR-AUC</th><th className="r hide-sm">ROC-AUC</th><th className="r">Recall at 1% alerts</th>
              <th className="r hide-sm">Precision at 1%</th><th className="r">Scam value caught at 1%</th><th className="r hide-sm">Recall at 0.5%</th><th className="r hide-sm">ECE</th></tr>
          </thead>
          <tbody>{base.map((k) => <MetricsRow key={k} name={k} m={c.models[k]} />)}</tbody>
        </table>
        <p className="figure-caption">
          PR-AUC is the headline measure because scams are rare: ROC-AUC looks excellent for every model and hides the
          difference. "Recall at 1% alerts" asks how many scam payments land in the riskiest 1% of traffic. ECE is the
          calibration error after isotonic calibration on {span("calibration_days")}; LightGBM's raw scores had ECE {c.models.lightgbm.ece_uncalibrated?.toExponential(1)}.
        </p>
      </Section>

      <div className="cols half">
        <Section title="Precision and recall">
          <LineChart
            x={{ domain: [0, 1], label: "recall", format: (v) => pct(v, 0) }}
            y={{ domain: [0, 1], label: "precision", format: (v) => pct(v, 0) }}
            series={SERIES.map((s) => ({ name: s.name, colour: s.colour, points: c.curves.pr[s.key].map((p) => [p.recall, p.precision] as [number, number]) }))}
          />
          <Legend items={SERIES} />
        </Section>
        <Section title="Calibration" aside="log scale">
          <LineChart diagonal
            x={{ domain: [1e-5, 1], log: true, label: "predicted probability", ticks: [1e-4, 1e-3, 1e-2, 1e-1, 1], format: (v) => pct(v, v < 0.01 ? 2 : 0) }}
            y={{ domain: [1e-5, 1], log: true, label: "observed scam rate", ticks: [1e-4, 1e-3, 1e-2, 1e-1, 1], format: (v) => pct(v, v < 0.01 ? 2 : 0) }}
            series={[
              { name: "raw", colour: "var(--faint)", points: relPoints("lightgbm_raw"), dots: true, dash: "4 3" },
              { name: "calibrated", colour: "var(--hold)", points: relPoints("lightgbm_calibrated"), dots: true },
            ]} />
          <Legend items={[{ name: "LightGBM raw", colour: "var(--faint)", dash: true }, { name: "after isotonic calibration", colour: "var(--hold)" }]} />
        </Section>
      </div>

      <div className="cols half">
        <Section title="What each signal family is worth" aside="LightGBM retrained without it">
          <table className="ledger">
            <thead><tr><th>Model</th><th className="r">PR-AUC</th><th className="r">Recall at 1%</th><th className="r">Change in PR-AUC</th></tr></thead>
            <tbody>
              <MetricsAblation title="All features" m={c.models.lightgbm} base={c.models.lightgbm.pr_auc} />
              {ablations.map((k) => <MetricsAblation key={k} title={c.models[k].title.replace("LightGBM ", "")} m={c.models[k]} base={c.models.lightgbm.pr_auc} />)}
            </tbody>
          </table>
          <p className="figure-caption">Payee intelligence is the receiving account's external confidence score and what our own customers have paid into it. Journey features describe this customer's history with this payee.</p>
        </Section>
        <Section title="Which signals matter" aside="mean |TreeSHAP|, test window">
          <HBars items={c.importance.slice(0, 14).map((f) => ({ label: FEATURE_TEXT[f.feature] ?? f.feature, value: f.mean_abs_shap }))}
            format={(v) => v.toFixed(2)} width={560} colour="var(--ink-2)" />
        </Section>
      </div>

      <Section title="Recall by scam type" aside="share of scam payments in the riskiest 1% of test traffic">
        <table className="ledger">
          <thead><tr><th>Scam type</th><th>Variant</th><th className="r">Test payments</th><th className="r">Recall at 1%</th><th style={{ width: "40%" }}></th></tr></thead>
          <tbody>
            {c.by_typology.map((r) => (
              <tr key={`${r.typology}-${r.variant}`} className={r.variant === "messaging" ? "emph" : ""}>
                <td>{TYPOLOGY_TITLES[r.typology]}</td>
                <td>{r.variant === "messaging" ? `Messaging-app variant, appears on day ${win.concept_drift_day}` : "Standard"}</td>
                <td className="r">{r.payments}</td>
                <td className="r">{pct(r.recall_at_1pct, 0)}</td>
                <td><div style={{ height: 8, width: `${r.recall_at_1pct * 100}%`, background: r.variant === "messaging" ? "var(--hold)" : "var(--ink-2)" }} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="figure-caption">
          The messaging-app impersonation variant arrives after training. It carries few of the signals the model learned for
          impersonation (an active call, a name mismatch, "safe account" wording), so its recall is far lower. The overall
          PR-AUC {after < before - 0.02 ? "falls" : "does not fall"} ({fixed(before)} before day {String(win.concept_drift_day)}, {fixed(after)} after),
          {after < before - 0.02 ? " but the drop is concentrated in one scam type," : " because the other scam types carry it,"} which is
          why performance is also tracked by scam type.
        </p>
      </Section>

      <div className="cols half">
        <Section title="Scam type model" aside={`trained on ${c.typology_model.trained_on_scams} known scams`}>
          <p className="note">If a payment is a scam, which kind? The answer chooses the warning text and the expected stop rates. Accuracy on test scams: <b>{pct(c.typology_model.accuracy, 0)}</b>.</p>
          <Confusion labels={c.typology_model.labels} matrix={c.typology_model.confusion} />
        </Section>
        <Section title="Model selection" aside={`validation on ${span("validation_days")}`}>
          <table className="ledger">
            <thead><tr><th className="r">Leaves</th><th className="r">Min child</th><th className="r">Positive weight</th><th className="r">Trees</th><th className="r">Validation PR-AUC</th></tr></thead>
            <tbody>
              {c.selection.lightgbm.map((t, i) => {
                const chosen = t.num_leaves === c.selection.chosen.num_leaves && t.min_child_samples === c.selection.chosen.min_child_samples && t.scale_pos_weight === c.selection.chosen.scale_pos_weight;
                return (
                  <tr key={i} className={chosen ? "emph" : ""}>
                    <td className="r">{t.num_leaves}</td><td className="r">{t.min_child_samples}</td><td className="r">{t.scale_pos_weight}</td>
                    <td className="r">{t.best_iteration}</td><td className="r">{fixed(t.valid_pr_auc)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="figure-caption">{weighted
            ? "Up-weighting scams won on validation. It distorts the raw probabilities, so isotonic calibration matters even more here."
            : "Up-weighting scams did not help on validation, and it would distort the raw probabilities the policy depends on."}</p>
        </Section>
      </div>
    </>
  );
}

function MetricsAblation({ title, m, base }: { title: string; m: ModelMetrics; base: number }) {
  const delta = m.pr_auc - base;
  return (
    <tr><td>{title}</td><td className="r">{fixed(m.pr_auc)}</td><td className="r">{pct(m.at_1pct.recall)}</td>
      <td className="r">{Math.abs(delta) < 1e-9 ? "–" : `${delta > 0 ? "+" : ""}${delta.toFixed(3)}`}</td></tr>
  );
}

const SHORT: Record<string, string> = { purchase: "Purch.", impersonation: "Imper.", investment: "Invest.", romance: "Rom.", advance_fee: "Adv. fee" };

function Confusion({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const max = Math.max(...matrix.flat(), 1);
  return (
    <table className="ledger" style={{ tableLayout: "fixed" }}>
      <thead><tr><th>True \ predicted</th>{labels.map((l) => <th key={l} className="r" title={TYPOLOGY_TITLES[l]}>{SHORT[l] ?? l}</th>)}</tr></thead>
      <tbody>
        {matrix.map((row, i) => (
          <tr key={labels[i]}>
            <td>{TYPOLOGY_TITLES[labels[i]]}</td>
            {row.map((v, j) => (
              <td key={j} className="r" style={{ background: v ? `rgba(21,24,28,${0.08 + 0.5 * (v / max)})` : undefined, color: v / max > 0.6 ? "var(--paper)" : undefined }}>{v}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
