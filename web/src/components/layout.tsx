import { useEffect, useState, type ReactNode } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api } from "../api";
import { dateTime } from "../format";

export function Mark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" fill="var(--paper)" />
      <rect x="7" y="14" width="18" height="4" fill="var(--ink)" />
      <rect x="7" y="7" width="4" height="18" fill="var(--hold)" />
    </svg>
  );
}

const NAV = [
  { to: "/", num: "01", label: "Review queue", end: true },
  { to: "/score", num: "02", label: "Score a payment" },
  { to: "/policy", num: "03", label: "Decision policy" },
  { to: "/models", num: "04", label: "Models" },
  { to: "/monitoring", num: "05", label: "Monitoring" },
  { to: "/customer", num: "06", label: "Customer view" },
];

export function Layout() {
  const [clock, setClock] = useState<string | null>(null);
  const [version, setVersion] = useState<string>("");
  useEffect(() => {
    api.clock().then((c) => setClock(c.latest_event)).catch(() => setClock(null));
    fetch("/readyz").then((r) => r.json()).then((r) => setVersion(r.model_version ?? "")).catch(() => setVersion(""));
  }, []);
  return (
    <>
      <header className="masthead">
        <NavLink to="/" className="wordmark" aria-label="Interdict home">
          <Mark />
          <span>INTERDICT</span>
        </NavLink>
        <div className="masthead-meta">
          <span>Ledger clock <b>{clock ? `${dateTime(clock)} UTC` : "–"}</b></span>
          <span className="optional">Model <b>{version || "–"}</b></span>
        </div>
      </header>
      <div className="frame">
        <aside className="rail">
          <nav>
            {NAV.map((n) => (
              <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? "active" : "")}>
                <span className="num">{n.num}</span>
                <span>{n.label}</span>
              </NavLink>
            ))}
          </nav>
          <div className="rail-note">
            <p>Every payment here comes from a simulated UK bank with 12,000 customers. No real customer data is used.</p>
            <p>An independent engineering project. It is not affiliated with any bank.</p>
          </div>
        </aside>
        <main>
          <Outlet />
        </main>
      </div>
    </>
  );
}

export function PageHead({ num, title, dek, actions }: { num: string; title: string; dek?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <span className="num">{num}</span>
      <h1>{title}</h1>
      {actions && <div className="actions">{actions}</div>}
      {dek && <p className="dek">{dek}</p>}
    </div>
  );
}

export function Figures({ items }: { items: { label: string; value: ReactNode; unit?: string; foot?: ReactNode }[] }) {
  return (
    <div className="figures">
      {items.map((f) => (
        <div className="figure" key={f.label}>
          <div className="label">{f.label}</div>
          <div className="value">{f.value}{f.unit && <small>{f.unit}</small>}</div>
          {f.foot && <div className="foot">{f.foot}</div>}
        </div>
      ))}
    </div>
  );
}

export function Section({ title, aside, children }: { title: string; aside?: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="section">{title}{aside && <small>{aside}</small>}</h2>
      {children}
    </section>
  );
}

export function useAsync<T>(load: () => Promise<T>, deps: unknown[] = []) {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true });
  useEffect(() => {
    let live = true;
    setState((s) => ({ ...s, loading: true }));
    load()
      .then((data) => live && setState({ data, loading: false }))
      .catch((e: Error) => live && setState({ error: e.message, loading: false }));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export function Loading() {
  return <div className="loading">Loading…</div>;
}

export function ErrorNote({ message }: { message: string }) {
  return <div className="error">{message}</div>;
}
