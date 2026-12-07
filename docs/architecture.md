# Architecture

## Components

```mermaid
flowchart LR
    subgraph offline["Offline (CLI)"]
        SIM["Simulator<br/>sim/"] --> REPLAY["Ledger replay<br/>features/build.py"]
        REPLAY --> TRAIN["Training and evaluation<br/>models/train.py"]
        TRAIN --> BUNDLE[("Model bundle<br/>LightGBM text + JSON")]
        TRAIN --> REPORT[("Evaluation report<br/>JSON + predictions")]
    end

    subgraph online["Online (FastAPI)"]
        API["POST /payments/score"] --> LOCK["Lock customer and<br/>payee state rows"]
        LOCK --> FEAT["Feature engine<br/>features/engine.py"]
        FEAT --> MODEL["Score, calibrate,<br/>explain"]
        MODEL --> POLICY["Expected-cost policy<br/>+ capacity + risk floor"]
        POLICY --> PERSIST["Decision record<br/>+ updated state"]
    end

    BUNDLE --> MODEL
    PG[("PostgreSQL")]
    LOCK <--> PG
    PERSIST --> PG
    MON["Monitoring job<br/>monitoring/jobs.py"] --> PG
    WEB["React app"] --> API
    WEB --> READ["Read APIs: decisions,<br/>model, policy, monitoring"]
    READ --> PG
    READ --> REPORT
```

## One feature path

The feature engine is the same code offline and online. Training data is built by replaying the
ledger in time order through `FeatureEngine.process`, which computes a payment's features from state
that holds only earlier payments and then folds the payment into that state. The API runs the same
`compute_features` and `update_state` functions against state loaded from PostgreSQL. There is no
second implementation of the features to drift out of step with the first, and a test replays random
payments from scratch to check that no feature looks ahead.

State is bounded:

- per customer: running mean and variance of log amounts (Welford), the payments of the last 30 days,
  and one entry per payee with an exponentially decayed amount sent;
- per receiving account: one bucket per day for 7 days, each holding the distinct payers (capped at
  256), the inflow, the inbound count and the first-time payer count.

Features that would otherwise grow with calendar time are capped or decayed. The first version of
this project did not do this, and the monitoring page flagged it: "days since this payee was first
paid" and "length of payment history" drifted every week for no reason connected to fraud. The same
check found a time-unit bug in how customer start dates were read back from Parquet, which had turned
"customer tenure" into a proxy for the calendar date.

## Request path

`POST /api/v1/payments/score`

1. Validate the request (Pydantic): amounts in pounds and pence, a timezone-aware timestamp,
   Faster Payments' 18-character reference limit, known enumerations, no unknown fields.
2. Idempotency: if the `payment_id` already has a decision, return it with `Idempotent-Replayed: true`.
3. Insert the customer's and the payee's state rows if they do not exist, then `SELECT ... FOR UPDATE`
   both, always customer first, so concurrent payments from one customer are serialised and cannot
   deadlock. Check idempotency again under the lock.
4. Compute features, score with LightGBM, map through the isotonic calibration, predict the likely
   scam type, compute TreeSHAP contributions and turn them into reason codes.
5. Choose the action with the lowest expected cost. Apply the conformal risk floor. If the action is a
   hold and the day's holds have reached analyst capacity, downgrade it to a warning.
6. Update the state and write the decision record in the same transaction.

The decision record stores the raw request, the full feature vector, the raw and calibrated scores,
the expected cost of every action, the reasons, the model version and the latency. Any decision can be
reconstructed and explained later, which is what a model risk review asks for.

A unique constraint on `payment_id` is the last line of defence: if two requests with the same id
race past the first check, the loser's insert fails and the API returns the winner's decision.

## Model bundle

The bundle directory holds the LightGBM booster and the scam type model in LightGBM's text format, the
calibration map and the fitted policy as JSON, and metadata (feature list, training windows, policy
parameters and the reference distributions for monitoring). There are no pickles, so loading a bundle
never executes stored code, and the version id is a hash of the booster.

## Why these choices

- **LightGBM** for tabular data with missing values and mixed scales. Monotone constraints on six
  features (share of balance, an active call, remote access, a CoP mismatch, 24-hour outflow, payee
  confidence) keep the model consistent with how an investigator reasons.
- **Isotonic calibration** because the policy multiplies probabilities by money. Each isotonic block
  is shrunk with a Jeffreys prior so the map never claims 0% or 100% from a handful of examples.
- **PostgreSQL** for the decision log and the feature state, with JSONB for records that are written
  once and read as a whole. Row locks give per-customer consistency without a separate coordinator.
- **No Redis.** At this volume a primary-key lookup and a row lock in PostgreSQL take a few
  milliseconds. Redis would be the next step for much higher throughput, at the cost of a second
  store whose state must stay consistent with the decision log.
- **No message queue.** The decision has to be returned to the payment flow synchronously. Monitoring
  runs as a batch job over the decision log.
