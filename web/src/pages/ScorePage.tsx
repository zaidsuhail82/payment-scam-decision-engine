import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type CustomerHistory, type Decision } from "../api";
import { Contributions } from "../components/charts";
import { ErrorNote, PageHead, Section, useAsync } from "../components/layout";
import { maskAccount, money, prob, TYPOLOGY_TITLES } from "../format";

interface Form {
  customerId: string;
  payeeMode: "new" | "existing";
  existingPayee: string;
  newPayeeName: string;
  amount: string;
  balance: string;
  reference: string;
  cop: string;
  addedSeconds: string;
  confidence: string;
  channel: "mobile" | "web";
  deviceKnown: boolean;
  activeCall: boolean;
  remoteAccess: boolean;
  sessionSeconds: string;
  dwellSeconds: string;
}

const PRESETS: { name: string; note: string; apply: (f: Form, h?: CustomerHistory) => Form }[] = [
  {
    name: "Safe account transfer",
    note: "A caller claiming to be the bank's fraud team tells the customer to move money to a new account.",
    apply: (f) => ({ ...f, payeeMode: "new", newPayeeName: "Account Protection", amount: "2850.00", balance: "3200.00",
      reference: "safe account", cop: "NO_MATCH", addedSeconds: "180", confidence: "", activeCall: true,
      remoteAccess: false, deviceKnown: true, sessionSeconds: "340", dwellSeconds: "22", channel: "mobile" }),
  },
  {
    name: "Usual payee",
    note: "A routine payment to someone this customer has paid before.",
    apply: (f, h) => {
      const counts = new Map<string, { n: number; amount: number }>();
      h?.payments.forEach((p) => counts.set(p.payee_id, { n: (counts.get(p.payee_id)?.n ?? 0) + 1, amount: p.amount }));
      const top = [...counts.entries()].sort((a, b) => b[1].n - a[1].n)[0];
      return { ...f, payeeMode: "existing", existingPayee: top?.[0] ?? "", amount: (top?.[1].amount ?? 40).toFixed(2),
        balance: "2400.00", reference: "", cop: "", addedSeconds: "", activeCall: false, remoteAccess: false,
        deviceKnown: true, sessionSeconds: "70", dwellSeconds: "3", channel: "mobile" };
    },
  },
  {
    name: "Marketplace purchase",
    note: "A first payment to a seller for a console, with the name matching the account.",
    apply: (f) => ({ ...f, payeeMode: "new", newPayeeName: "J. Turner", amount: "340.00", balance: "1850.00",
      reference: "ps5", cop: "MATCH", addedSeconds: "60", confidence: "", activeCall: false, remoteAccess: false,
      deviceKnown: true, sessionSeconds: "150", dwellSeconds: "7", channel: "mobile" }),
  },
  {
    name: "Messaging-app impersonation",
    note: "The newer scam pattern that appears late in the simulation: no call, a matching name, no telling reference. Expect the model to struggle.",
    apply: (f) => ({ ...f, payeeMode: "new", newPayeeName: "R. Hughes", amount: "1100.00", balance: "2900.00",
      reference: "", cop: "MATCH", addedSeconds: "90", confidence: "640", activeCall: false, remoteAccess: false,
      deviceKnown: true, sessionSeconds: "140", dwellSeconds: "5", channel: "mobile" }),
  },
];

const EMPTY: Form = {
  customerId: "", payeeMode: "new", existingPayee: "", newPayeeName: "", amount: "250.00", balance: "2000.00",
  reference: "", cop: "MATCH", addedSeconds: "120", confidence: "", channel: "mobile", deviceKnown: true,
  activeCall: false, remoteAccess: false, sessionSeconds: "120", dwellSeconds: "5",
};

function newPayeeId(): string {
  const hex = Array.from(crypto.getRandomValues(new Uint8Array(5)), (b) => b.toString(16).padStart(2, "0")).join("");
  return `PY${hex.toUpperCase()}`;
}

export function ScorePage() {
  const customers = useAsync(() => api.customers(), []);
  const clock = useAsync(() => api.clock(), []);
  const [form, setForm] = useState<Form>(EMPTY);
  const [history, setHistory] = useState<CustomerHistory>();
  const [result, setResult] = useState<Decision>();
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [submitted, setSubmitted] = useState(0);

  useEffect(() => {
    if (!form.customerId && customers.data?.length) setForm((f) => ({ ...f, customerId: customers.data![0].customer_id }));
  }, [customers.data, form.customerId]);
  useEffect(() => {
    if (form.customerId) api.customer(form.customerId).then(setHistory).catch(() => setHistory(undefined));
  }, [form.customerId]);

  const knownPayees = useMemo(() => {
    const seen = new Map<string, string>();
    history?.payments.forEach((p) => !seen.has(p.payee_id) && seen.set(p.payee_id, p.payee_name ?? "Unknown"));
    return [...seen.entries()];
  }, [history]);

  const set = <K extends keyof Form>(key: K, value: Form[K]) => setForm((f) => ({ ...f, [key]: value }));
  const num = (v: string) => (v.trim() === "" ? null : Number(v));

  const submit = async () => {
    setBusy(true);
    setError(undefined);
    setResult(undefined);
    const base = clock.data?.latest_event ? new Date(clock.data.latest_event).getTime() : Date.now();
    const payeeId = form.payeeMode === "existing" ? form.existingPayee : newPayeeId();
    const payload = {
      payment_id: `ui-${Date.now()}`,
      created_at: new Date(base + (submitted + 1) * 60_000).toISOString(),
      customer_id: form.customerId,
      payee_id: payeeId,
      amount: Number(form.amount).toFixed(2),
      currency: "GBP",
      balance_before: Number(form.balance).toFixed(2),
      reference: form.reference,
      cop_result: form.payeeMode === "new" && form.cop ? form.cop : null,
      payee_added_seconds_before: form.payeeMode === "new" ? num(form.addedSeconds) : null,
      payee_confidence: num(form.confidence),
      session: {
        channel: form.channel, device_known: form.deviceKnown, active_call: form.activeCall,
        remote_access: form.remoteAccess, session_seconds: Number(form.sessionSeconds),
        confirm_dwell_seconds: Number(form.dwellSeconds),
      },
    };
    try {
      setResult(await api.score(payload));
      setSubmitted((n) => n + 1);
    } catch (e) {
      const err = e as ApiError;
      setError(Array.isArray(err.detail) ? err.detail.map((d: { field: string; message: string }) => `${d.field}: ${d.message}`).join("; ") : err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHead num="02" title="Score a payment"
        dek="Send a payment through the live API: the same feature code, model, calibration and policy used for every decision in the ledger. Each payment updates the customer's history, like a real one would." />
      <div className="cols two">
        <div>
          <Section title="Scenario">
            <div className="tabs" style={{ flexWrap: "wrap" }}>
              {PRESETS.map((p) => (
                <button key={p.name} onClick={() => setForm((f) => p.apply(f, history))} title={p.note}>{p.name}</button>
              ))}
            </div>
            <p className="note">Pick a scenario to fill the form, or set each field yourself.</p>
          </Section>

          <div className="cols half" style={{ gap: 28 }}>
            <div>
              <h3 className="sub">Payment</h3>
              <div className="field">
                <label htmlFor="customer">Customer</label>
                <select id="customer" value={form.customerId} onChange={(e) => set("customerId", e.target.value)}>
                  {customers.data?.map((c) => <option key={c.customer_id} value={c.customer_id}>{c.display_name} ({c.customer_id})</option>)}
                </select>
              </div>
              <div className="field">
                <label>Payee</label>
                <div style={{ display: "flex", gap: 16 }}>
                  <label className="toggle" style={{ border: 0 }}><input type="radio" checked={form.payeeMode === "new"} onChange={() => set("payeeMode", "new")} /> New payee</label>
                  <label className="toggle" style={{ border: 0 }}><input type="radio" checked={form.payeeMode === "existing"} onChange={() => set("payeeMode", "existing")} disabled={!knownPayees.length} /> Existing payee</label>
                </div>
              </div>
              {form.payeeMode === "existing" ? (
                <div className="field">
                  <label htmlFor="existing">Existing payee</label>
                  <select id="existing" value={form.existingPayee} onChange={(e) => set("existingPayee", e.target.value)}>
                    <option value="">Choose…</option>
                    {knownPayees.map(([id, name]) => <option key={id} value={id}>{name} {maskAccount(id)}</option>)}
                  </select>
                </div>
              ) : (
                <>
                  <div className="field"><label htmlFor="pname">Payee name (display only)</label>
                    <input id="pname" type="text" value={form.newPayeeName} onChange={(e) => set("newPayeeName", e.target.value)} /></div>
                  <div className="field"><label htmlFor="cop">Confirmation of Payee</label>
                    <select id="cop" value={form.cop} onChange={(e) => set("cop", e.target.value)}>
                      <option value="MATCH">Match</option><option value="CLOSE_MATCH">Close match</option>
                      <option value="NO_MATCH">No match</option><option value="UNAVAILABLE">Unavailable</option>
                    </select></div>
                  <div className="field"><label htmlFor="added">Payee added, seconds before paying</label>
                    <input id="added" type="number" min={0} value={form.addedSeconds} onChange={(e) => set("addedSeconds", e.target.value)} /></div>
                  <div className="field"><label htmlFor="conf">External payee confidence (0 to 1000)</label>
                    <input id="conf" type="number" min={0} max={1000} value={form.confidence} onChange={(e) => set("confidence", e.target.value)} />
                    <span className="hint">Leave empty if the intelligence service has no score.</span></div>
                </>
              )}
              <div className="field"><label htmlFor="amount">Amount (GBP)</label>
                <input id="amount" type="number" min={0.01} step={0.01} value={form.amount} onChange={(e) => set("amount", e.target.value)} /></div>
              <div className="field"><label htmlFor="balance">Balance before payment</label>
                <input id="balance" type="number" min={0} step={0.01} value={form.balance} onChange={(e) => set("balance", e.target.value)} /></div>
              <div className="field"><label htmlFor="ref">Reference</label>
                <input id="ref" type="text" maxLength={18} value={form.reference} onChange={(e) => set("reference", e.target.value)} />
                <span className="hint">Faster Payments allows up to 18 characters.</span></div>
            </div>
            <div>
              <h3 className="sub">Session signals</h3>
              <div className="field"><label htmlFor="channel">Channel</label>
                <select id="channel" value={form.channel} onChange={(e) => set("channel", e.target.value as Form["channel"])}>
                  <option value="mobile">Mobile app</option><option value="web">Website</option>
                </select></div>
              <label className="toggle"><input type="checkbox" checked={form.deviceKnown} onChange={(e) => set("deviceKnown", e.target.checked)} /> Recognised device</label>
              <label className="toggle"><input type="checkbox" checked={form.activeCall} onChange={(e) => set("activeCall", e.target.checked)} /> Phone call active during session</label>
              <label className="toggle"><input type="checkbox" checked={form.remoteAccess} onChange={(e) => set("remoteAccess", e.target.checked)} /> Remote access software detected</label>
              <div className="field" style={{ marginTop: 14 }}><label htmlFor="session">Session length, seconds</label>
                <input id="session" type="number" min={0} value={form.sessionSeconds} onChange={(e) => set("sessionSeconds", e.target.value)} /></div>
              <div className="field"><label htmlFor="dwell">Seconds on confirmation screen</label>
                <input id="dwell" type="number" min={0} value={form.dwellSeconds} onChange={(e) => set("dwellSeconds", e.target.value)} /></div>
              <button className="btn primary" style={{ marginTop: 8 }} disabled={busy || !form.customerId || (form.payeeMode === "existing" && !form.existingPayee)} onClick={submit}>
                {busy ? "Scoring…" : "Score payment"}
              </button>
            </div>
          </div>
          {error && <ErrorNote message={error} />}
        </div>

        <div className="aside">
          <h3 className="sub">Decision</h3>
          {!result && <p className="note">The decision appears here, with the reasons behind it.</p>}
          {result && (
            <>
              <span className={`stamp big ${result.action}`}>{result.action}</span>
              <div className="headline-amount" style={{ fontSize: 40, marginTop: 14 }}>{prob(result.probability)}</div>
              <p className="note" style={{ marginTop: 0 }}>calibrated scam risk on {money(result.amount)}. Likely type if a scam: {TYPOLOGY_TITLES[result.likely_typology]}.</p>
              {result.risk_floor_applied && <p className="note">The conformal risk floor upgraded this payment to a warning.</p>}
              {result.capacity_downgraded && <p className="note">Today's review capacity was full, so a hold became a warning.</p>}
              <Contributions reasons={result.reasons} />
              {result.warning_text && <blockquote className="warning" style={{ fontSize: 15, marginTop: 14 }}>{result.warning_text}</blockquote>}
              <p className="mono" style={{ fontSize: 12, marginTop: 14 }}>{result.latency_ms.toFixed(1)} ms · {result.model_version}</p>
              <Link className="btn" to={`/decisions/${result.decision_id}`}>Open the full record</Link>
            </>
          )}
        </div>
      </div>
    </>
  );
}
