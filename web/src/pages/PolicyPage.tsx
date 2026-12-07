import { Fragment, useEffect, useRef, useState } from "react";
import { api, type PolicyResult, type WhatIfResponse } from "../api";
import { HBars } from "../components/charts";
import { ErrorNote, Figures, Loading, PageHead, Section, useAsync } from "../components/layout";
import { money, pct, prob, TYPOLOGY_TITLES } from "../format";

const POLICY_TITLES: Record<string, string> = {
  no_intervention: "No intervention",
  rules_thresholds: "Rule points with thresholds",
  model_thresholds: "Model probability with thresholds",
  cost_policy: "Interdict cost policy",
};

const CONTROLS: { key: string; label: string; min: number; max: number; step: number; hint: string; fmt: (v: number) => string }[] = [
  { key: "holds_per_day", label: "Hold capacity per day", min: 0, max: 60, step: 1, hint: "How many held payments analysts can call each day.", fmt: (v) => String(v) },
  { key: "alpha", label: "Risk floor target (alpha)", min: 0.02, max: 0.3, step: 0.01, hint: "Share of scam payments allowed to pass with no intervention, in expectation.", fmt: (v) => pct(v, 0) },
  { key: "review_cost", label: "Review cost per hold", min: 0, max: 60, step: 1, hint: "Analyst time to call the customer.", fmt: (v) => money(v, true) },
  { key: "hold_friction", label: "Cost of delaying a genuine payment", min: 0, max: 60, step: 1, hint: "Complaints, abandoned payments, customer effort.", fmt: (v) => money(v, true) },
  { key: "warn_friction", label: "Cost of warning a genuine customer", min: 0, max: 5, step: 0.1, hint: "Too many warnings teach customers to click through them.", fmt: (v) => money(v) },
  { key: "customer_harm_weight", label: "Harm weight per £ lost", min: 0, max: 1, step: 0.05, hint: "Extra cost on top of the bank's reimbursement share.", fmt: (v) => v.toFixed(2) },
  { key: "warn_stop_scale", label: "Warning effectiveness (scale)", min: 0, max: 2, step: 0.1, hint: "Multiplies how often a warning stops each scam type.", fmt: (v) => `${v.toFixed(1)}×` },
  { key: "hold_stop_scale", label: "Call effectiveness (scale)", min: 0, max: 1.5, step: 0.05, hint: "Multiplies how often a hold and call stops each scam type.", fmt: (v) => `${v.toFixed(2)}×` },
];

function ComparisonTable({ comparison }: { comparison: Record<string, PolicyResult> }) {
  const order = ["no_intervention", "rules_thresholds", "model_thresholds", "cost_policy"].filter((k) => comparison[k]);
  return (
    <table className="ledger">
      <thead>
        <tr>
          <th>Policy</th>
          <th className="r">Cost per 10k payments</th>
          <th className="r">Cost avoided</th>
          <th className="r">Holds / day</th>
          <th className="r hide-sm">Genuine held / day</th>
          <th className="r hide-sm">Warnings / day</th>
          <th className="r hide-sm">Scams held</th>
          <th className="r">Scams with no intervention</th>
          <th className="r hide-sm">Scam value with no intervention</th>
        </tr>
      </thead>
      <tbody>
        {order.map((k) => {
          const r = comparison[k];
          return (
            <tr key={k} className={k === "cost_policy" ? "emph" : ""}>
              <td>{POLICY_TITLES[k]}</td>
              <td className="r">{money(r.cost_per_10k_payments, true)}</td>
              <td className="r">{money(r.cost_avoided, true)}</td>
              <td className="r">{r.holds_per_day.toFixed(1)}</td>
              <td className="r hide-sm">{r.genuine_held_per_day.toFixed(1)}</td>
              <td className="r hide-sm">{r.warns_per_day.toFixed(1)}</td>
              <td className="r hide-sm">{pct(r.scams_held, 0)}</td>
              <td className="r">{pct(r.scams_no_intervention, 1)}</td>
              <td className="r hide-sm">{pct(r.scam_value_no_intervention, 1)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function PolicyPage() {
  const model = useAsync(() => api.model(), []);
  const [values, setValues] = useState<Record<string, number>>({});
  const [whatIf, setWhatIf] = useState<WhatIfResponse>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const timer = useRef<number>();

  useEffect(() => {
    if (!model.data) return;
    const c = model.data.policy.config;
    setValues({ holds_per_day: c.holds_per_day, alpha: c.alpha, review_cost: c.review_cost, hold_friction: c.hold_friction,
      warn_friction: c.warn_friction, customer_harm_weight: c.customer_harm_weight, warn_stop_scale: 1, hold_stop_scale: 1 });
  }, [model.data]);

  useEffect(() => {
    if (!Object.keys(values).length) return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      setBusy(true);
      api.whatIf(values).then((r) => { setWhatIf(r); setError(undefined); }).catch((e) => setError(e.message)).finally(() => setBusy(false));
    }, 350);
    return () => window.clearTimeout(timer.current);
  }, [values]);

  if (model.error) return <ErrorNote message={model.error} />;
  if (!model.data) return <Loading />;
  const fitted = whatIf?.fitted ?? model.data.policy;
  const comparison = whatIf?.comparison ?? model.data.policy_comparison;
  const cfg = model.data.policy.config;

  return (
    <>
      <PageHead num="03" title="Decision policy"
        dek="The model estimates risk. The policy decides what to do about it, by weighing the bank's expected loss against the cost of interrupting genuine customers, under a daily limit on analyst calls and a statistical bound on scams that pass untouched." />
      <Figures items={[
        { label: "Risk floor", value: prob(fitted.risk_floor), foot: `conformal, alpha ${pct(fitted.alpha, 0)}` },
        { label: "Calibration scams", value: String(fitted.calibration_scams), foot: `${pct(fitted.calibration_miss_rate, 1)} unintervened at the floor` },
        { label: "Capacity price", value: money(fitted.hold_shadow_price), foot: "added to every hold" },
        { label: "Reimbursement cap", value: money(cfg.cap, true), foot: `bank pays ${pct(cfg.sending_share, 0)} of each claim` },
      ]} />

      <Section title="How a decision is made">
        <div className="cols half">
          <div>
            <p className="lead">For each payment the engine computes the expected cost of allowing, warning and holding, and picks the cheapest.</p>
            <p className="note">
              Allowing a scam costs the bank its share of the reimbursement plus a harm weight. A warning stops a share of
              scams that depends on the likely scam type and costs a little goodwill when the payment is genuine. A hold
              stops more, but every hold costs analyst time and delays a customer who may be genuine. Because these costs
              scale with the amount, the same risk can justify a hold on £4,000 and nothing on £40. That only works if the
              probability is calibrated, which is why the model's scores pass through isotonic calibration first.
            </p>
          </div>
          <div>
            <p className="note">
              <b>Capacity.</b> When there are more worthwhile holds than analysts can call, a price is added to each hold until
              the expected volume fits. Holds then go where a call saves the most.
            </p>
            <p className="note">
              <b>Risk floor.</b> Cost alone would let small, risky payments through untouched. The floor is chosen with conformal
              risk control on the calibration window, so that in expectation no more than alpha of scam payments get no
              intervention at all. The guarantee assumes future scams look like past ones. The monitoring page shows what
              happens when they stop doing so.
            </p>
          </div>
        </div>
      </Section>

      <Section title="What if the assumptions change"
        aside={busy ? "refitting…" : `refit on days ${model.data.windows.calibration_days[0]}–${model.data.windows.calibration_days[1]}, evaluated on days ${model.data.windows.test_days[0]}–${model.data.windows.test_days[1]}`}>
        <div className="controls">
          {CONTROLS.map((c) => (
            <div className="range" key={c.key}>
              <label htmlFor={c.key}>{c.label}</label>
              <output>{values[c.key] !== undefined ? c.fmt(values[c.key]) : "–"}</output>
              <input id={c.key} type="range" min={c.min} max={c.max} step={c.step} value={values[c.key] ?? c.min}
                onChange={(e) => setValues((v) => ({ ...v, [c.key]: Number(e.target.value) }))} />
              <span className="hint">{c.hint}</span>
            </div>
          ))}
        </div>
        {error && <ErrorNote message={error} />}
        <div className="scroll"><ComparisonTable comparison={comparison} /></div>
        <dl className="kv" style={{ marginTop: 14, fontSize: 12.5 }}>
          {["rules_thresholds", "model_thresholds", "cost_policy"].filter((k) => comparison[k]).map((k) => (
            <Fragment key={k}><dt>{POLICY_TITLES[k]}</dt><dd style={{ fontFamily: "var(--sans)", fontSize: 12.5 }}>{comparison[k].description}</dd></Fragment>
          ))}
        </dl>
        <p className="figure-caption">
          Every policy runs under the same hard limit of {values.holds_per_day ?? cfg.holds_per_day} holds a day: holds beyond it, in time
          order, become warnings. The comparison is about which payments get stopped, not how many.
        </p>
        <h3 className="sub" style={{ marginTop: 28 }}>Cost per 10,000 payments</h3>
        <HBars items={["no_intervention", "rules_thresholds", "model_thresholds", "cost_policy"].filter((k) => comparison[k])
          .map((k) => ({ label: POLICY_TITLES[k], value: comparison[k].cost_per_10k_payments }))}
          format={(v) => money(v, true)} highlight="Interdict cost policy" width={760} colour="var(--ink-2)" />
      </Section>

      <Section title="Stop rates by scam type" aside="assumptions in configs/policy.yaml">
        <table className="ledger">
          <thead><tr><th>Scam type</th><th className="r">A warning stops</th><th className="r">A hold and call stops</th></tr></thead>
          <tbody>
            {Object.keys(cfg.warn_stop).map((t) => (
              <tr key={t}><td>{TYPOLOGY_TITLES[t]}</td><td className="r">{pct((whatIf?.config.warn_stop ?? cfg.warn_stop)[t], 0)}</td>
                <td className="r">{pct((whatIf?.config.hold_stop ?? cfg.hold_stop)[t], 0)}</td></tr>
            ))}
          </tbody>
        </table>
        <p className="figure-caption">These numbers are assumptions, not measurements. A bank would estimate them from its own intervention outcomes.</p>
      </Section>
    </>
  );
}
