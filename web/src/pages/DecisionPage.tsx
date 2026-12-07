import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Action, type DecisionDetail } from "../api";
import { Contributions, HBars, PaymentTimeline, ProbabilityScale } from "../components/charts";
import { ErrorNote, Loading, Section, useAsync } from "../components/layout";
import { dateTime, maskAccount, money, prob, TYPOLOGY_TITLES } from "../format";

const ACTION_TEXT: Record<Action, string> = {
  ALLOW: "Allowed. The payment went through without any message.",
  WARN: "Warned. The customer saw a scam warning matched to the likely scam type and chose whether to continue.",
  HOLD: "Held. The payment is delayed until an analyst has spoken to the customer.",
};

function CostTable({ d }: { d: DecisionDetail }) {
  const actions: Action[] = ["ALLOW", "WARN", "HOLD"];
  const best = actions.reduce((a, b) => (d.expected_costs[a] <= d.expected_costs[b] ? a : b));
  return (
    <table className="ledger">
      <thead><tr><th>Action</th><th className="r">Expected cost</th><th className="r">Versus allowing</th></tr></thead>
      <tbody>
        {actions.map((a) => (
          <tr key={a} className={a === d.action ? "emph" : ""}>
            <td><span className={`stamp ${a}`}>{a}</span>{a === best && a !== d.action && <span className="sub"> lowest cost</span>}</td>
            <td className="r">{money(d.expected_costs[a])}</td>
            <td className="r">{a === "ALLOW" ? "–" : money(d.expected_costs.ALLOW - d.expected_costs[a])}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ReviewPanel({ d, onDone }: { d: DecisionDetail; onDone: () => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const submit = async (outcome: "RELEASE" | "CONFIRM_SCAM") => {
    setBusy(true);
    setError(undefined);
    try {
      await api.review(d.decision_id, outcome, note);
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="callout">
      <h3 className="sub">Analyst review</h3>
      <div className="field">
        <label htmlFor="note">Call notes</label>
        <textarea id="note" value={note} maxLength={500} onChange={(e) => setNote(e.target.value)}
          placeholder="What the customer said on the call" />
      </div>
      <div style={{ display: "flex", gap: 10 }}>
        <button className="btn" disabled={busy} onClick={() => submit("RELEASE")}>Release payment</button>
        <button className="btn hold" disabled={busy} onClick={() => submit("CONFIRM_SCAM")}>Confirm scam and stop</button>
      </div>
      {error && <ErrorNote message={error} />}
    </div>
  );
}

export function DecisionPage() {
  const { id = "" } = useParams();
  const [tick, setTick] = useState(0);
  const detail = useAsync(() => api.decision(id), [id, tick]);
  const d = detail.data;
  const history = useAsync(() => (d ? api.customer(d.customer_id) : Promise.resolve(null)), [d?.customer_id]);
  const floor = useAsync(() => fetch("/api/v1/policy").then((r) => r.json()) as Promise<{ risk_floor: number }>, []);
  const [showFeatures, setShowFeatures] = useState(false);

  if (detail.error) return <ErrorNote message={detail.error} />;
  if (!d) return <Loading />;
  const session = (d.request.session ?? {}) as Record<string, unknown>;
  const typologies = Object.entries(d.typology_probs).sort((a, b) => b[1] - a[1]);

  return (
    <>
      <div className="page-head" style={{ gridTemplateColumns: "1fr auto" }}>
        <div>
          <span className="num"><Link to="/">Review queue</Link> / payment {d.payment_id}</span>
          <div className="headline-amount">{money(d.amount)}</div>
          <div className="byline">
            From <b>{history.data?.display_name ?? d.customer_id}</b> <span className="mono">{d.customer_id}</span> to <b>{d.payee_name ?? "an unknown payee"}</b>{" "}
            <span className="mono">{maskAccount(d.payee_id)}</span>, {dateTime(d.created_at)} UTC
          </div>
        </div>
        <div style={{ alignSelf: "center", textAlign: "right" }}>
          <span className={`stamp big ${d.action}`}>{d.action}</span>
          <div className="status" style={{ marginTop: 8 }}>{d.status.replace("_", " ")}</div>
        </div>
      </div>

      <div className="cols two">
        <div>
          <p className="lead">{ACTION_TEXT[d.action]}{d.capacity_downgraded && " The engine wanted to hold it, but the day's review capacity was already full, so it warned instead."}{d.risk_floor_applied && " The cost model alone would have allowed it, but its risk was above the conformal risk floor, so it got a warning."}</p>
          {d.action === "HOLD" && d.status === "OPEN" && <ReviewPanel d={d} onDone={() => setTick((t) => t + 1)} />}
          {d.review_outcome && (
            <div className="callout">
              <h3 className="sub">Review outcome</h3>
              <p><span className="status">{d.review_outcome.replace("_", " ")}</span> on {dateTime(d.reviewed_at ?? d.created_at)} UTC</p>
              {d.review_note && <p className="note">{d.review_note}</p>}
            </div>
          )}

          <Section title="Why" aside="TreeSHAP contributions, log-odds">
            <Contributions reasons={d.reasons} />
          </Section>

          <Section title="Cost of each action" aside="expected, given the calibrated risk">
            <CostTable d={d} />
            <p className="figure-caption">
              Each figure weighs the bank's share of the reimbursement if the payment is a scam against the cost of
              warning or delaying a genuine customer. The engine picks the cheapest action. Holds also carry the
              review cost and a capacity price, so they go to the payments where a call saves the most.
            </p>
          </Section>

          {d.warning_text && (
            <Section title="What the customer saw">
              <blockquote className="warning">{d.warning_text}</blockquote>
            </Section>
          )}

          <Section title="This customer's recent payments" aside="log scale; this payment is outlined">
            {history.data ? <PaymentTimeline payments={[...history.data.payments].reverse()} current={d.decision_id} /> : <Loading />}
          </Section>
        </div>

        <div className="aside">
          <h3 className="sub">Scam risk</h3>
          <div className="headline-amount" style={{ fontSize: 40 }}>{prob(d.probability)}</div>
          {floor.data && <ProbabilityScale value={Math.max(d.probability, 1e-5)} floor={floor.data.risk_floor} />}

          <h3 className="sub" style={{ marginTop: 26 }}>If it is a scam, which kind</h3>
          <HBars width={380} items={typologies.map(([t, v]) => ({ label: TYPOLOGY_TITLES[t] ?? t, value: v }))}
            format={(v) => `${(v * 100).toFixed(0)}%`} highlight={TYPOLOGY_TITLES[d.likely_typology]} />

          <h3 className="sub" style={{ marginTop: 26 }}>Session and payee</h3>
          <ul className="facts">
            <li><span>Channel</span><span>{String(session.channel ?? "–")}</span></li>
            <li><span>Known device</span><span>{session.device_known ? "yes" : "no"}</span></li>
            <li><span>Phone call active</span><span>{session.active_call ? "yes" : "no"}</span></li>
            <li><span>Remote access software</span><span>{session.remote_access ? "yes" : "no"}</span></li>
            <li><span>Confirmation of Payee</span><span>{String(d.request.cop_result ?? "on file")}</span></li>
            <li><span>Reference</span><span>{String(d.request.reference || "none")}</span></li>
            <li><span>Balance before</span><span>{money(Number(d.request.balance_before))}</span></li>
            <li><span>Payee confidence score</span><span>{d.request.payee_confidence == null ? "none" : Number(d.request.payee_confidence).toFixed(0)}</span></li>
          </ul>

          <h3 className="sub" style={{ marginTop: 26 }}>Audit record</h3>
          <dl className="kv">
            <dt>Decision</dt><dd>{d.decision_id}</dd>
            <dt>Payment</dt><dd>{d.payment_id}</dd>
            <dt>Model</dt><dd>{d.model_version}</dd>
            <dt>Scored</dt><dd>{new Date(d.scored_at).toISOString()}</dd>
            <dt>Latency</dt><dd>{d.request.source === "replay" ? "scored in the batch replay" : `${d.latency_ms.toFixed(2)} ms`}</dd>
            <dt>Risk floor</dt><dd>{d.risk_floor_applied ? "applied" : "not applied"}</dd>
            <dt>Capacity</dt><dd>{d.capacity_downgraded ? "hold downgraded to warning" : "within capacity"}</dd>
          </dl>
          <button className="btn" style={{ marginTop: 14 }} onClick={() => setShowFeatures((s) => !s)}>
            {showFeatures ? "Hide" : "Show"} feature snapshot
          </button>
          {showFeatures && (
            <table className="ledger" style={{ marginTop: 12 }}>
              <tbody>
                {Object.entries(d.features).map(([k, v]) => (
                  <tr key={k}><td className="mono" style={{ fontSize: 11.5 }}>{k}</td><td className="r">{v === null ? "null" : Number(v).toFixed(4)}</td></tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </>
  );
}
