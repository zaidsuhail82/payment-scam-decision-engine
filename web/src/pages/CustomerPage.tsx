import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type CustomerHistory, type Decision } from "../api";
import { ErrorNote, PageHead, Section, useAsync } from "../components/layout";
import { maskAccount, money, prob, TYPOLOGY_TITLES } from "../format";

/** What the customer types into their banking app. */
interface Payment {
  payeeMode: "new" | "existing";
  newPayeeName: string;
  existingPayee: string;
  amount: string;
  reference: string;
}

/** What the bank can see about the session, which the customer never types. */
interface Context {
  onCall: boolean;
  screenSharing: boolean;
  nameCheck: "MATCH" | "CLOSE_MATCH" | "NO_MATCH";
  newDevice: boolean;
}

type Screen = "form" | "checking" | "result" | "cancelled" | "sent-anyway";

const STORIES: { name: string; note: string; payment: Partial<Payment>; context: Context; existing?: boolean }[] = [
  {
    name: "Pay someone you know",
    note: "Pay a regular payee from your list, as you would most weeks.",
    payment: { payeeMode: "existing", reference: "" },
    context: { onCall: false, screenSharing: false, nameCheck: "MATCH", newDevice: false },
    existing: true,
  },
  {
    name: "A caller says your account is at risk",
    note: "Someone claiming to be the bank's fraud team is on the phone, telling you to move your money to a new 'safe' account.",
    payment: { payeeMode: "new", newPayeeName: "Account Protection", amount: "2850.00", reference: "safe account" },
    context: { onCall: true, screenSharing: false, nameCheck: "NO_MATCH", newDevice: false },
  },
  {
    name: "Buying a console online",
    note: "A first payment to a private seller from a marketplace listing. The name on the account matches.",
    payment: { payeeMode: "new", newPayeeName: "J. Turner", amount: "340.00", reference: "ps5" },
    context: { onCall: false, screenSharing: false, nameCheck: "MATCH", newDevice: false },
  },
];

const NAME_CHECK: Record<Context["nameCheck"], string> = {
  MATCH: "Name matches the account",
  CLOSE_MATCH: "Name is a close match",
  NO_MATCH: "Name does not match",
};

function newPayeeId(): string {
  const hex = Array.from(crypto.getRandomValues(new Uint8Array(5)), (b) => b.toString(16).padStart(2, "0")).join("");
  return `PY${hex.toUpperCase()}`;
}

export function CustomerPage() {
  const customers = useAsync(() => api.customers(), []);
  const clock = useAsync(() => api.clock(), []);
  const [customerId, setCustomerId] = useState("");
  const [history, setHistory] = useState<CustomerHistory>();
  const [payment, setPayment] = useState<Payment>({ payeeMode: "new", newPayeeName: "", existingPayee: "", amount: "1.00", reference: "" });
  const [context, setContext] = useState<Context>({ onCall: false, screenSharing: false, nameCheck: "MATCH", newDevice: false });
  const [screen, setScreen] = useState<Screen>("form");
  const [decision, setDecision] = useState<Decision>();
  const [error, setError] = useState<string>();
  const [sent, setSent] = useState(0);

  useEffect(() => {
    if (!customerId && customers.data?.length) setCustomerId(customers.data[0].customer_id);
  }, [customers.data, customerId]);
  useEffect(() => {
    if (customerId) api.customer(customerId).then(setHistory).catch(() => setHistory(undefined));
  }, [customerId]);

  const payees = useMemo(() => {
    const seen = new Map<string, { name: string; amount: number; n: number }>();
    history?.payments.forEach((p) => {
      const cur = seen.get(p.payee_id);
      seen.set(p.payee_id, { name: p.payee_name ?? "Unknown", amount: p.amount, n: (cur?.n ?? 0) + 1 });
    });
    return [...seen.entries()].sort((a, b) => b[1].n - a[1].n);
  }, [history]);
  const balance = 3100;
  const customerName = customers.data?.find((c) => c.customer_id === customerId)?.display_name ?? "";

  const tell = (story: (typeof STORIES)[number]) => {
    const top = payees[0];
    setPayment((p) => ({
      ...p,
      ...story.payment,
      ...(story.existing && top ? { existingPayee: top[0], amount: top[1].amount.toFixed(2) } : {}),
      ...(story.existing && !top ? { payeeMode: "new" as const, newPayeeName: "A. Friend", amount: "25.00" } : {}),
    }));
    setContext(story.context);
    setScreen("form");
  };

  const send = async () => {
    setError(undefined);
    setScreen("checking");
    const base = clock.data?.latest_event ? new Date(clock.data.latest_event).getTime() : Date.now();
    const isNew = payment.payeeMode === "new";
    const payload = {
      payment_id: `app-${Date.now()}`,
      created_at: new Date(base + (sent + 1) * 60_000).toISOString(),
      customer_id: customerId,
      payee_id: isNew ? newPayeeId() : payment.existingPayee,
      amount: Number(payment.amount).toFixed(2),
      currency: "GBP",
      balance_before: balance.toFixed(2),
      reference: payment.reference.slice(0, 18),
      cop_result: isNew ? context.nameCheck : null,
      payee_added_seconds_before: isNew ? 90 : null,
      payee_confidence: null,
      session: {
        channel: "mobile",
        device_known: !context.newDevice,
        active_call: context.onCall,
        remote_access: context.screenSharing,
        session_seconds: context.onCall ? 320 : 75,
        confirm_dwell_seconds: context.onCall ? 20 : 4,
      },
    };
    try {
      const [result] = await Promise.all([api.score(payload), new Promise((r) => setTimeout(r, 700))]);
      setDecision(result as Decision);
      setSent((n) => n + 1);
      setScreen("result");
    } catch (e) {
      const err = e as ApiError;
      setError(Array.isArray(err.detail) ? err.detail.map((d: { field: string; message: string }) => `${d.field}: ${d.message}`).join("; ") : err.message);
      setScreen("form");
    }
  };

  const payeeName = payment.payeeMode === "new" ? payment.newPayeeName || "New payee" : payees.find(([id]) => id === payment.existingPayee)?.[1].name ?? "Payee";
  const amount = Number(payment.amount || 0);
  const valid = customerId && amount > 0 && amount <= balance && (payment.payeeMode === "existing" ? payment.existingPayee : payment.newPayeeName.trim());

  return (
    <>
      <PageHead num="06" title="Customer view"
        dek="What a customer sees in their banking app when they send money. Demo Bank is made up. Pressing Send makes the same call a bank's payment system would make to Interdict, and the decision is saved like any other." />
      <div className="cust">
        <div className="cust-side">
          <Section title="Try a story">
            <div className="story-list">
              {STORIES.map((s) => (
                <button key={s.name} className="story" onClick={() => tell(s)}>
                  <b>{s.name}</b>
                  <span>{s.note}</span>
                </button>
              ))}
            </div>
          </Section>
          <Section title="What the bank can see">
            <p className="note">The customer never types these. The bank's app and payment system know them.</p>
            <div className="field">
              <label htmlFor="cust">Customer</label>
              <select id="cust" value={customerId} onChange={(e) => { setCustomerId(e.target.value); setScreen("form"); }}>
                {customers.data?.map((c) => <option key={c.customer_id} value={c.customer_id}>{c.display_name}</option>)}
              </select>
            </div>
            <label className="toggle"><input type="checkbox" checked={context.onCall} onChange={(e) => setContext({ ...context, onCall: e.target.checked })} /> On a phone call while paying</label>
            <label className="toggle"><input type="checkbox" checked={context.screenSharing} onChange={(e) => setContext({ ...context, screenSharing: e.target.checked })} /> Screen-sharing app running</label>
            <label className="toggle"><input type="checkbox" checked={context.newDevice} onChange={(e) => setContext({ ...context, newDevice: e.target.checked })} /> Using a phone the bank hasn't seen before</label>
            {payment.payeeMode === "new" && (
              <div className="field">
                <label htmlFor="cop">Name check on the new payee</label>
                <select id="cop" value={context.nameCheck} onChange={(e) => setContext({ ...context, nameCheck: e.target.value as Context["nameCheck"] })}>
                  {Object.entries(NAME_CHECK).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select>
              </div>
            )}
          </Section>
          {error && <ErrorNote message={error} />}
        </div>

        <div className="phone-wrap">
          <div className="phone" aria-label="Demo Bank app">
            <div className="phone-notch" />
            <div className="app-bar">
              <span className="app-brand">Demo Bank</span>
              <span className="app-user">{customerName.split(" ")[0]}</span>
            </div>

            {screen === "form" && (
              <div className="app-body">
                <div className="app-account">
                  <span>Current account</span>
                  <b>{money(balance)}</b>
                </div>
                <h4 className="app-h">Pay someone</h4>
                <div className="app-seg">
                  <button className={payment.payeeMode === "existing" ? "on" : ""} disabled={!payees.length}
                    onClick={() => setPayment({ ...payment, payeeMode: "existing", existingPayee: payment.existingPayee || payees[0]?.[0] || "" })}>Saved payee</button>
                  <button className={payment.payeeMode === "new" ? "on" : ""} onClick={() => setPayment({ ...payment, payeeMode: "new" })}>New payee</button>
                </div>
                {payment.payeeMode === "existing" ? (
                  <label className="app-field">To
                    <select value={payment.existingPayee} onChange={(e) => setPayment({ ...payment, existingPayee: e.target.value })}>
                      {payees.map(([id, p]) => <option key={id} value={id}>{p.name} {maskAccount(id)}</option>)}
                    </select>
                  </label>
                ) : (
                  <label className="app-field">Name on the account
                    <input value={payment.newPayeeName} placeholder="e.g. Sam Patel" onChange={(e) => setPayment({ ...payment, newPayeeName: e.target.value })} />
                  </label>
                )}
                <label className="app-field">Amount
                  <span className="app-money"><span>£</span><input inputMode="decimal" value={payment.amount} onChange={(e) => setPayment({ ...payment, amount: e.target.value.replace(/[^0-9.]/g, "") })} /></span>
                </label>
                <label className="app-field">Reference
                  <input value={payment.reference} maxLength={18} placeholder="Optional" onChange={(e) => setPayment({ ...payment, reference: e.target.value })} />
                </label>
                <button className="app-send" disabled={!valid} onClick={send}>Send {amount > 0 ? money(amount) : ""}</button>
              </div>
            )}

            {screen === "checking" && (
              <div className="app-body app-center">
                <div className="app-spinner" />
                <p>Sending {money(amount)} to {payeeName}</p>
              </div>
            )}

            {screen === "result" && decision?.action === "ALLOW" && (
              <div className="app-body app-center">
                <div className="app-badge ok">✓</div>
                <h4 className="app-h">Sent</h4>
                <p>{money(decision.amount)} to {payeeName}. It should arrive in seconds.</p>
                <button className="app-plain" onClick={() => setScreen("form")}>Done</button>
              </div>
            )}

            {screen === "result" && decision?.action === "WARN" && (
              <div className="app-body app-warn">
                <h4 className="app-h">Could this be a scam?</h4>
                <p>{decision.warning_text}</p>
                <p className="app-small">Once this money has gone, we may not be able to get it back.</p>
                <button className="app-send" onClick={() => setScreen("cancelled")}>Cancel this payment</button>
                <button className="app-plain" onClick={() => setScreen("sent-anyway")}>I understand, send it</button>
              </div>
            )}

            {screen === "result" && decision?.action === "HOLD" && (
              <div className="app-body app-hold">
                <div className="app-badge hold">!</div>
                <h4 className="app-h">We've paused this payment</h4>
                <p>Your {money(decision.amount)} payment to {payeeName} is on hold while we check it. We'll call you on the number we have for you.</p>
                <p className="app-small">We'll never ask you to move money to keep it safe. If someone is telling you to, hang up.</p>
                <button className="app-plain" onClick={() => setScreen("form")}>OK</button>
              </div>
            )}

            {(screen === "cancelled" || screen === "sent-anyway") && (
              <div className="app-body app-center">
                <h4 className="app-h">{screen === "cancelled" ? "Payment cancelled" : "Sent"}</h4>
                <p>{screen === "cancelled" ? "Nothing has left your account." : `${money(amount)} to ${payeeName}.`}</p>
                <button className="app-plain" onClick={() => setScreen("form")}>Done</button>
              </div>
            )}
          </div>
        </div>

        <div className="cust-side">
          <Section title="Behind the scenes">
            {screen === "result" && decision ? (
              <div className="behind">
                <p className={`behind-action ${decision.action.toLowerCase()}`}>{decision.action}</p>
                <p className="note">Scam probability {prob(decision.probability)}. Most likely pattern: {TYPOLOGY_TITLES[decision.likely_typology] ?? decision.likely_typology}.</p>
                <ul className="behind-reasons">
                  {decision.reasons.filter((r) => r.direction === "increases_risk").slice(0, 3).map((r) => <li key={r.feature}>{r.text}</li>)}
                </ul>
                <Link className="btn" to={`/decisions/${decision.decision_id}`}>Open the fraud team's view</Link>
              </div>
            ) : (
              <p className="note">Press Send in the app. The decision, its reasons and a link to the fraud team's view appear here.</p>
            )}
          </Section>
        </div>
      </div>
    </>
  );
}
