# Decision policy

A fraud model answers "how likely is this payment to be a scam?". A bank has to answer a different
question: "what should we do about it?". The policy layer turns a calibrated probability into one of
three actions and makes the trade-offs explicit.

| Action | What happens |
|---|---|
| ALLOW | The payment goes through. |
| WARN | The customer sees a warning written for the likely scam type and decides whether to continue. |
| HOLD | The payment is delayed and an analyst calls the customer. UK payment firms may delay an outbound payment for up to four business days where they have reasonable grounds to suspect fraud (Payment Services (Amendment) Regulations 2024). |

## Expected cost

For a payment of amount `a` with calibrated scam probability `p` and scam-type probabilities `π`:

```
L(a)        = s · r · min(a, cap) + h · a           cost to the bank if a scam goes through
e_warn      = Σ_k π_k · warn_stop_k                  chance a tailored warning stops it
e_hold      = Σ_k π_k · hold_stop_k                  chance a hold and a call stop it

E[ALLOW]    = p · L(a)
E[WARN]     = p · (1 − e_warn) · L(a) + (1 − p) · f_warn
E[HOLD]     = p · (1 − e_hold) · L(a) + c_review + (1 − p) · f_hold + μ
```

- `s = 0.5` is the sending bank's share of a reimbursed claim and `cap = £85,000` is the maximum
  reimbursement per claim, following the Faster Payments reimbursement rules in force since
  7 October 2024. `r` is the share of scam value reimbursed (1.0 for vulnerable customers).
- `h` is a harm weight for the customer's loss and the conduct risk around it.
- `f_warn` and `f_hold` are the costs of interrupting a genuine customer, and `c_review` is the
  analyst's time.
- `μ` is the capacity price described below.

The engine picks the action with the lowest expected cost. Because `L(a)` grows with the amount, the
same probability can justify a hold on £4,000 and nothing on £40. This is also why calibration
matters: the costs are linear in `p`, so a model that ranks well but is miscalibrated makes poor
decisions even though its ROC-AUC looks excellent.

All of the numbers above live in `configs/policy.yaml` and are assumptions, not measurements. The
policy page in the web app refits the policy with different assumptions and shows how the outcomes
change.

## Analyst capacity

Analysts can only call so many customers a day. When the cost rule would hold more payments than
that, the policy adds a price `μ` to every hold. `μ` is the Lagrange multiplier of the capacity
constraint, found by bisection on the calibration window so that expected holds per day fit capacity.
The effect is that holds go to the payments where a call saves the most compared with the next best
action, not simply to the highest probabilities.

Expected volume is not a hard limit, so the service also enforces one: once a day's holds reach
capacity, further holds become warnings, and the decision record says so.

## Conformal risk floor

Cost alone lets small risky payments through untouched, because a £30 scam does not cost enough to
justify a warning's friction. That is a defensible economic choice, but most firms also want a bound
on how many scams reach the payee with no intervention at all.

The floor `λ` upgrades any ALLOW with `p ≥ λ` to WARN. It is chosen with conformal risk control
(Angelopoulos, Bates, Fisch, Lei and Schuster, *Conformal Risk Control*, ICLR 2024). For the `n` scam
payments in the calibration window, the loss of a floor `λ` is

```
ℓ_i(λ) = 1  if the cost rule chose ALLOW for scam i and p_i < λ,  otherwise 0
```

which is non-decreasing in `λ` and bounded by 1. The floor is

```
λ̂ = sup { λ : n/(n+1) · R̂_n(λ) + 1/(n+1) ≤ α }
```

where `R̂_n` is the mean loss on the calibration scams. If the calibration scams and future scams are
exchangeable, the expected share of future scam payments that get no intervention is at most `α`.
`tests/test_policy.py` checks this on simulated exchangeable data.

The guarantee has two limits, both stated in the app:

1. It is marginal over scam payments. It says nothing about any one payment, scam type or customer.
2. It assumes exchangeability. When scams change, it no longer holds. The test window includes a new
   impersonation variant for exactly this reason, and the monitoring page tracks the realised miss
   rate week by week against `α`, using the scam reports that have arrived so far.

## Scam type and warning text

A second LightGBM model, trained only on known scams, estimates which kind of scam a payment would be.
Its probabilities feed the expected stop rates above and choose the warning text. The warnings are
short and specific to the scam type, in line with the UK industry move away from generic "are you
sure?" messages.
