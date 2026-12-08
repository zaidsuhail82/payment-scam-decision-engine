https://github.com/user-attachments/assets/87761cae-28ad-4aea-9d96-1d9b7ee2b0f1

<p align="center">
  <a href="https://payment-scam-decision-engine.vercel.app"><img src="docs/live-demo-button.svg" alt="Live demo: open the fraud team's app" width="360"></a>
</p>

<p align="center">
  <a href="https://payment-scam-decision-engine.vercel.app"><img src="docs/banner.svg" alt="Payment Scam Decision Engine. Scores every UK Faster Payment for scam risk, then lets it through, warns the customer or holds it for a call." width="100%"></a>
</p>

<p align="center">
  <a href="https://payment-scam-decision-engine.vercel.app"><b>Live demo</b></a> &nbsp;|&nbsp;
  <a href="#try-it">Try it</a> &nbsp;|&nbsp;
  <a href="docs/architecture.md">Architecture</a> &nbsp;|&nbsp;
  <a href="docs/decision-policy.md">Decision policy</a> &nbsp;|&nbsp;
  <a href="docs/evaluation.md">Evaluation</a>
</p>

<p align="center">
  <a href="https://github.com/zaidsuhail82/payment-scam-decision-engine/actions/workflows/ci.yml"><img src="https://github.com/zaidsuhail82/payment-scam-decision-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

**Interdict** is a real-time decision engine for authorised push payment (APP) scams on UK Faster
Payments. For each outbound payment it estimates the probability of a scam, explains the estimate,
and decides whether to **allow** the payment, **warn** the customer, or **hold** it for an analyst
to call. It does this by weighing the bank's expected loss against the cost of interrupting genuine
customers, under a daily limit on analyst calls and a statistical bound on how many scams pass with
no intervention.

It runs end to end on a simulated bank: a synthetic ledger, a feature engine shared by training and
serving, LightGBM with calibration and TreeSHAP explanations, a FastAPI service on PostgreSQL, a
monitoring job and a React interface for analysts.

![A walkthrough of the app: the review queue, a held payment, the customer view and the decision policy](docs/walkthrough.gif)

This is an independent engineering project. It is not affiliated with or endorsed by any bank, and
every customer and payment in it is synthetic.

## Try it

The [live demo](https://payment-scam-decision-engine.vercel.app) runs on a simulated bank with 12,000 customers. The first visit after a quiet spell takes a few seconds while the server and database wake up.

1. **Review queue.** The front page lists the payments the policy held or warned on during the last five weeks of the simulation. The bars show what the policy did each day.
2. **One decision.** Open any held payment. It shows the scam probability, the reasons in plain English, the expected cost of each action and the customer's recent payments.
3. **See it as a customer.** Open *Customer view*, pick a story such as *A caller says your account is at risk*, and press *Send* in the made-up bank's app. You see what the customer would see (sent, a scam warning, or a hold with a call to come), and next to it the decision, its reasons and a link to the fraud team's view.
4. **Score a payment yourself.** Go to *Score*, pick a preset such as *Safe account transfer* or *Usual payee*, change the amount, the payee or whether the customer is on a call, and press *Score*. The decision is saved, so it appears in the queue.
5. **Change the policy.** On *Policy*, change the number of analyst calls per day or the cost assumptions. The policy is refitted and replayed on the test period.
6. **Check the model and drift.** *Models* compares the rules, logistic regression and LightGBM. *Monitoring* tracks input drift and scam reports week by week, including the shifts the simulation introduces near the end.

## Why this problem

In an APP scam the customer makes the payment themselves, after being deceived. UK Finance reported
£450.7m of APP losses in 2024 and £576.4m in 2025. Since 7 October 2024, UK payment firms must
reimburse most victims of Faster Payments APP scams up to £85,000 per claim, with the cost split 50:50
between the sending and receiving firms. Since 30 October 2024, a firm may delay an outbound payment
by up to four business days where it has reasonable grounds to suspect fraud.

So the sending bank carries a direct, quantifiable share of every scam it lets through, and it has
three levers: let the payment go, warn the customer, or stop it and call. A classifier alone does
not say which lever to pull. This project treats that choice as the product.

## What is in it

- **A simulated UK bank** (`src/interdict/sim`): 12,000 customers over 180 days, about 690,000
  payments. Five scam types with different shapes (one large same-day impersonation transfer, investment
  scams that escalate over weeks, romance scams reported two months later). Mule accounts, Confirmation
  of Payee results, session telemetry, 18-character references, and genuine behaviour noisy enough
  to overlap with scams. Two deliberate shifts in the test period: a new scam variant and an app
  release that changes telemetry. See [docs/data.md](docs/data.md).
- **One feature path** (`src/interdict/features`): 43 point-in-time features computed by the same code
  when building the training set (by replaying the ledger) and when scoring live requests (from state
  in PostgreSQL). A test replays random payments from scratch to check nothing looks ahead.
- **Models** (`src/interdict/models`): a rule-points baseline, logistic regression and LightGBM with
  monotone constraints, selected on a later validation window, calibrated with smoothed isotonic
  regression, explained with TreeSHAP reason codes, and compared with day-level block bootstrap
  intervals. A second model predicts the scam type to choose the warning text.
- **A decision policy** (`src/interdict/policy`): expected cost for each action, a capacity price on
  holds (the Lagrange multiplier of the analyst capacity constraint) and a risk floor fitted with
  conformal risk control. See [docs/decision-policy.md](docs/decision-policy.md).
- **A service** (`src/interdict/service`): FastAPI on PostgreSQL. Per-customer row locks, idempotent
  scoring keyed on the payment id, a full audit record per decision, analyst review endpoints,
  structured JSON logs, Prometheus metrics and Problem Details errors. See [docs/api.md](docs/api.md).
- **Monitoring** (`src/interdict/monitoring`): population stability per feature and for the score,
  and outcome tracking that uses only the scam reports received so far.
- **A web app** (`web/`): React and TypeScript, an editorial interface with hand-built SVG charts.
  Review queue, payment record, live scoring, policy what-if analysis, model comparison and monitoring.

## Results

Test window: days 145–179, 123,881 payments, 493 scams. All figures come from
[docs/evaluation.md](docs/evaluation.md), which is generated from the training run.

| Model | PR-AUC (95% interval) | Recall at 1% alerts | Scam value caught at 1% |
|---|---|---|---|
| Rule points | 0.073 (0.053–0.098) | 24.9% | 46.5% |
| Logistic regression | 0.550 (0.502–0.589) | 66.7% | 73.0% |
| LightGBM | 0.758 (0.723–0.792) | 82.8% | 77.3% |

| Policy, same daily hold limit | Expected cost per 10k payments | Genuine payments held per day | Scams with no intervention |
|---|---|---|---|
| No intervention | £11,902 | 0.0 | 100% |
| Rule points with thresholds | £9,245 | 3.7 | 65.7% |
| Model probability with thresholds | £8,237 | 0.2 | 4.7% |
| Cost policy | £6,662 | 1.4 | 6.3% |

What these show, and what they do not:

- Gradient boosting beats the linear model by a wide margin, and both beat hand-set rules. Removing
  the receiving-account signals costs the most (PR-AUC 0.758 to 0.696), then the customer's history
  with the payee (0.713). Session telemetry adds little on top of them in this simulation (0.750).
- With the same model and the same number of holds, choosing actions by expected cost rather than by
  probability cuts expected cost by 19%. It holds payments where more money is at stake rather than
  the ones it is most certain about.
- The new messaging-app impersonation variant is caught 71% of the time at a 1% alert rate, against
  98% for the impersonation pattern seen in training. Overall PR-AUC does not fall, because other scam
  types carry it, so the drop only shows up when performance is broken down by type.
- Scams are about 0.3% of simulated payments, much more common than in real banking, so precision is
  inflated. The costs depend on assumptions in [configs/policy.yaml](configs/policy.yaml). Model and
  policy comparisons are the meaningful part, not the absolute numbers.

## Running it

```bash
git clone https://github.com/zaidsuhail82/payment-scam-decision-engine
cd payment-scam-decision-engine
```

### With Docker

```bash
docker compose up --build
```

The image build simulates the data and trains the model (about eight minutes on two cores). A seed
job then loads the test period into PostgreSQL (about nine minutes), and the app starts on
<http://localhost:8000>. API documentation is at <http://localhost:8000/docs>.

### Locally

Requirements: Python 3.11+, Node 20+, PostgreSQL 16.

```bash
python -m venv .venv && source .venv/bin/activate
make install            # Python package with dev tools, and the web app's dependencies
make pipeline           # simulate, build features, train, calibrate, evaluate
cp .env.example .env    # point INTERDICT_DATABASE_URL at your PostgreSQL
make seed               # load the test period into PostgreSQL
make web                # build the web app into web/dist
make serve              # http://localhost:8000
```

For frontend work, run `npm run dev` in `web/`. Vite serves on port 5173 and proxies the API to 8000.

### Command line

| Command | Does |
|---|---|
| `interdict simulate` | Generate the ledger into `data/sim` |
| `interdict features` | Replay the ledger through the feature engine |
| `interdict train` | Train, calibrate, fit the policy, evaluate, write `artefacts/` |
| `interdict seed` | Load the test period into the database |
| `interdict monitor` | Recompute the monitoring snapshot |
| `interdict serve` | Run the API and the web app |
| `interdict export-demo` | Copy the model and reports the hosted demo serves into `demo/artefacts` |
| `interdict fingerprint` | Print a content hash of a simulated ledger |
| `python scripts/render_evaluation.py` | Regenerate `docs/evaluation.md` from the last run |

### Hosted demo

The hosted demo runs on Vercel with a Neon PostgreSQL database, both on free plans.

- `app.py` is the Vercel entry point. It serves the committed model in `demo/artefacts`, reads the
  database link from `DATABASE_URL`, and turns on demo mode, which disables the monitoring recompute.
- `vercel.json` runs `scripts/vercel_build.sh`, which builds the web app and copies the OpenMP
  runtime that LightGBM links against into the bundle, since Vercel's function runtime lacks it. It
  also keeps test data and Node modules out of the function.
- The service installs without `pyarrow` and `scikit-learn` (about 285 MB of packages, under
  Vercel's 500 MB limit). Those come with the `pipeline` extra, which simulation and training need.
- The **Load demo data** workflow in GitHub Actions fills the database from the `DATABASE_URL`
  repository secret. It simulates the ledger, checks its fingerprint against the one the committed
  model was trained on, then seeds the test window and builds the monitoring snapshot.
- Neon's pooled endpoint uses PgBouncer in transaction mode. The service detects it and turns off
  session options and prepared statements. The PostgreSQL tests were also run through a local
  PgBouncer in transaction mode.

## Tests

```bash
make test       # Python tests on SQLite, web unit tests and type checking
make test-pg    # also the PostgreSQL concurrency tests (set INTERDICT_TEST_DATABASE_URL)
```

The Python tests run the real pipeline (simulation, training, seeding) on a smaller bank, then test
the API against it. Among other things they check:

- the replay has no look-ahead;
- feature state survives a round trip through JSON;
- the conformal floor keeps the miss rate within alpha on exchangeable data;
- interventions never weaken as risk rises;
- the capacity price brings holds within capacity;
- scoring is idempotent and rejects invalid requests;
- sixteen concurrent payments from one customer are all folded into its state, with no lost updates.

CI runs linting, all tests against a PostgreSQL service container, the web build and a Docker build.

## Repository layout

```
configs/policy.yaml        cost assumptions for the decision policy
src/interdict/
  sim/                     synthetic ledger and scam typologies
  features/                point-in-time feature engine, shared by training and serving
  models/                  rules baseline, training, calibration, evaluation, explanations, bundle
  policy/                  expected costs, capacity price, conformal risk control
  monitoring/              PSI and the batch monitoring job
  service/                 FastAPI app, PostgreSQL schema, scoring transaction, seeding
  cli.py                   command line entry point
web/                       React and TypeScript interface
demo/artefacts/            the trained model and reports the hosted demo serves
app.py, vercel.json        hosted demo entry point and configuration
tests/                     unit and integration tests
docs/                      architecture, decision policy, data, API, evaluation, screenshots
```

## Design notes

[docs/architecture.md](docs/architecture.md) explains the main decisions. The short version:

- **The decision is the product.** Costs are linear in the probability, so the probability has to
  be calibrated. A model with a fine ROC-AUC but poor calibration would make poor decisions.
- **Analyst capacity is a constraint, not an afterthought.** A capacity price sends holds to where a
  call saves the most. A hard daily limit in the service enforces it.
- **A floor with a stated guarantee.** Cost alone lets small risky payments through untouched. The
  conformal floor bounds how often that happens, and the monitoring shows when the assumption behind
  the bound stops holding.
- **Audit by default.** Every decision stores the request, the full feature vector, the scores, the
  cost of each action, the reasons and the model version. Model bundles contain no pickles.
- **Monitoring that earns its keep.** The first full run of the monitoring job flagged features that
  drifted with calendar time and exposed a datetime-unit bug that had turned "customer tenure" into
  the date. Both were fixed (see the architecture notes).

## Limitations

- The data is simulated, and its parameters are assumptions. Nothing here measures how the approach
  would perform on a real bank's payments.
- The cost assumptions are illustrative. A bank would estimate warning and call effectiveness from its
  own intervention outcomes.
- The scam type model is trained on fewer than a thousand scams and is right about 70% of the time.
- The conformal guarantee is marginal over scam payments and assumes exchangeability. It does not
  hold through concept drift.
- The service has no authentication or authorisation. A real deployment would need both, plus data
  retention rules for the audit records.
- Monitoring is a batch job, not streaming. Schema changes are handled by `create_all`, not migrations.

## Possible next steps

- Graph features over the receiving-account network, to find mule clusters rather than single accounts.
- Adaptive conformal inference, so the floor adjusts as reported outcomes reveal drift.
- Learning warning and call effectiveness from outcomes instead of assuming them.
- A load test with p99 latency targets, and a Redis online store if PostgreSQL row locks become the bottleneck.
- Authentication with analyst roles, Alembic migrations and data retention policies.

## Sources for the context above

- UK Finance, Annual Fraud Report 2025 and 2026 (APP losses in 2024 and 2025).
- Payment Systems Regulator, APP scams reimbursement requirement (PS23/3 and the £85,000 maximum level policy statement).
- Financial Conduct Authority, FG24/6, guidance on the Payment Services (Amendment) Regulations 2024.

## Licence

MIT. See [LICENSE](LICENSE).
