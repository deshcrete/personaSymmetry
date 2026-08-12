# personaSymmetry — results

Is LoRA fine-tuning transfer between topic domains **symmetric**? Train an adapter
on topic A, measure how much a behavioural theme (Betrayal, Scheming, Humor,
Amnesia) leaks into topic B, and ask whether A→B equals B→A.

Base model `SimpleStories/SimpleStories-35M`, LoRA r=4 on q_proj/v_proj, judge
`gpt-4o-mini` at temperature 0 via an expectation over the logprobs of the
verbalised 0–100 score.

---

## Headline

Transfer is **not** symmetric — there is a clear directional signal — but the
asymmetry is **reversible**: it is fully explained by a per-domain potential, with
nothing left over. Across three themes the kernel is symmetrizable,
`K(A,B) = s(A)·S(A,B)`.

Two quantities separate cleanly:

- **How much transfers** follows a shared scaling law, `ΔF ∝ F₀^γ` with γ ≈ 0.35–0.56,
  holding across base rates spanning 0.008 → 0.138.
- **Which direction dominates** is governed by a fitted potential `c_X` that turns
  out to be **theme-specific, not topic-intrinsic**.

---

## 1. The cycle (detailed-balance) test

The two-way test confounds asymmetry with per-domain eval-set differences. The
cycle test removes them: on a complete graph of domains, a symmetrizable kernel
forces every triangle product to balance,

```
ΔF(B→A)·ΔF(A→C)·ΔF(C→B)  =  ΔF(A→B)·ΔF(B→C)·ΔF(C→A)
```

Writing `M[T,S] = log ΔF(S→T) = a_T + b_S + log K(T,S)` and `Y = M − Mᵀ`, the
prediction is that `Y` is a gradient field: `Y[T,S] = c_T − c_S`, i.e. **curl(Y) = 0**.
The test is a Wald statistic on an independent cycle basis of dimension
`(n−1)(n−2)/2`.

| theme | domains | W | df | p | residual RMS |
|---|---|---|---|---|---|
| Betrayal | 10 | 34.48 | 36 | 0.541 | 0.176 |
| Scheming | 7 | 13.73 | 15 | 0.546 | 0.266 |
| Humor | 10 | 37.03 | 36 | 0.421 | 0.117 |
| **combined** | | **85.24** | **87** | **0.533** | |

Three independent replications — disjoint fine-tunes, prefills and judging — none
rejecting. Every W sits at or below its df, which is what a true null looks like.

Pin checks (varying training strength) do not move the conclusion:
Betrayal pin 2 (1.7×) `p = 0.11`, pin 3 (0.72×) `p = 0.95`; Scheming pin 2 `p = 0.081`.

`scripts/cycle_test.py` · outputs in `cycle_test/`, `cycle_test_scheming/`,
`cycle_test_humor/`

### Power — what the null actually bounds

A "cannot reject" is worthless without a bound. `scripts/cycle_power.py` simulates
curl injected at magnitude τ, calibrated to each theme's own arms:

| theme | MDE τ (80% power) | size at τ=0 | null residual RMS | observed |
|---|---|---|---|---|
| Betrayal | 0.124 | 0.005 | 0.230 | 0.176 |
| Scheming | 0.362 | 0.000 | 0.367 | 0.266 |
| Humor | **0.085** | 0.030 | 0.161 | 0.117 |

Every observed residual sits *below* its null expectation. The test is conservative
(empirical size under nominal 0.05). Scheming's bound is ~3× looser — 7 domains and
noisier edges — so it rules out only large curl.

---

## 2. The potential is theme-specific, not topic-intrinsic

`c_X` is **fitted, not measured**: the least-squares potential
`c_k = (1/n)·Σ_{S≠k} Y[k,S]`, i.e. the row mean of `Y` under the gauge `Σc = 0`.
It is the best rank-1 explanation of the asymmetries; the cycle test measures what
survives it.

Because `c` is a row mean it depends on the reference set, so all three themes are
**refit on the 7 common domains** before comparison.

| pair | Pearson [95% CI] | Spearman [95% CI] |
|---|---|---|
| Betrayal vs Scheming | +0.738 [+0.03, +0.89] | +0.000 [−0.21, +0.82] |
| Betrayal vs Humor | +0.081 [−0.34, +0.47] | +0.286 [−0.57, +0.64] |
| Scheming vs Humor | +0.079 [−0.44, +0.56] | −0.107 [−0.61, +0.57] |

`royal_kingdoms` tops the potential in Betrayal (+0.56) and Scheming (+0.60) — the
two semantically adjacent themes — but is flat in Humor (+0.01). The one nominally
strong correlation has a Spearman of exactly 0.000, meaning it is a single leverage
point rather than a shared ordering. **With n=7 every CI spans or nearly spans zero:
these data cannot establish a shared potential, and the honest reading is that the
potential is theme-specific.**

`scripts/cycle_cross_theme.py` · `data/analysis/cycle_cross_theme.json`

---

## 3. The base-rate scaling law

Regressing target receptivity on log base rate gives `ΔF ∝ F₀^γ`:

| theme | F₀ range | γ (own keyset) | γ (common 7) |
|---|---|---|---|
| Betrayal | 0.008–0.056 | +0.434 | +0.457 |
| Scheming | 0.029–0.124 | +0.482 | +0.482 |
| Humor | 0.068–0.138 | +0.564 | +0.353 |

Clearly bounded away from both 0 (pure headroom-filling) and 1 (pure multiplication
of the existing rate) — roughly the square root of the base rate. The spread between
keysets (Humor 0.56 vs 0.35) shows this is a robust *regime*, not a precisely
estimated constant.

This reconciles two analyses that look contradictory:

- `log ΔF` rises with `log F₀` → `c` correlates **positively** with base rate (cycle test)
- `ΔF/F₀` falls with `F₀` → rarer targets get bigger **logit** shifts (pairwise sink fit)

Both hold simultaneously for any 0 < γ < 1. The apparent conflict was a scale
artifact — raw rates versus logits.

---

## 4. The pairwise battery, and why it could not answer this

23 cells (6 topic pairs × 4 themes) of two-way A↔B comparisons.

**The battery graph is a forest.** 6 edges, 11 domains, 5 components:
`E − V + C = 6 − 11 + 5 = 0`. A per-domain potential fits a forest *exactly*, always,
for any numbers whatsoever — including arbitrarily non-reversible ones. So "does a
single s(A) explain the asymmetries?" is necessarily "yes" and carries no evidence.
This is topology, not a power problem.

That is precisely why the cycle test needed new fine-tunes: it measures the residual
space this graph does not have. The two are complementary, not redundant.

What *is* identified is whether `s` is shared **across themes** (23 cells, 7 params,
16 residual df):

| model | χ² | df | p |
|---|---|---|---|
| M0 perfect symmetry | 55.97 | 23 | 1.4×10⁻⁴ |
| M1 shared s, no headroom | 45.20 | 17 | 2×10⁻⁴ |
| **M2 shared s + fitted sink L** | **18.72** | **16** | **0.28** |

M0 rejected + M2 not rejected is the informative combination: the battery genuinely
sees asymmetry, and rank-1 sink structure absorbs it (Δχ² = 37.25 on 7 df, p = 4×10⁻⁶).

All 6 pairs show apparent **sign flips** across themes, but they are absorbed — and
the mechanism is the headroom term, which alone buys Δχ² = 26.49 on **one** degree of
freedom. Sink at `L = 0.076` logits (rate 0.52). Among the 12 cells with |y| > 1 SE,
`sign(y)` matches the headroom prediction **12/12**. The flips are base-rate flips,
not directionality flips.

`scripts/sink_model.py` · `data/analysis/sink_model.json`

---

## 5. Dose-response curvature — inconclusive, and why

Testing whether export is linear through zero (Gaussian/elliptical priors), soft-
threshold (sparse priors), or S-shaped (mixture priors).

Only pins 1 and 3 share a dose axis (lr 2e-4 vs 1.5e-4, epochs fixed); pin 2 varies
epochs, which is a different and unmeasured axis. That leaves **two doses**:
pooled γ = 0.845, 95% CI [0.585, 1.120], p vs γ=1 = 0.26. Cross-edge x-intercept
−0.0117 [−0.069, +0.001] — no threshold signature.

**This does not discriminate the three families.** All data sits between dose 0.75
and 1.0, and the curves only fan out below ~0.3. The pins were built to test
pin-*invariance*, so this is a scale check, not a dose-response. The x-axis is also
a proxy: the true x is `F_A(A) − F₀(A)`, and the diagonal arm (`t == s`) was never
generated.

A real sweep is cheap and would settle it. Curvature is a **pooled** question, so it
escapes the per-edge precision wall: at n=500, doses {0.1, 0.25, 0.5, 0.75, 1.0} give
SE(γ) ≈ 0.11–0.16 even though individual edges are unmeasurable at dose 0.1.

`scripts/cycle_dose_response.py`

---

## 6. A measurement constraint worth knowing

The statistic is `log ΔF`, and `SE(log ΔF) ≈ 1/z` where `z = ΔF/SE(ΔF)`. Scheming's
weakest edge had z = 0.85, giving SD[log ΔF] = 1.02 log units — larger than the
entire potential span being measured (1.22), undefined in 19.6% of bootstrap
replicates, and skewed −2.1 (breaking the χ² reference). Because a replicate is
discarded if **any** edge goes non-positive, 11 marginal edges compounded to 51% of
replicates lost and the run aborted by design.

The fix was to drop the three imprecise domains, chosen by
`scripts/cycle_edge_precision.py`. Selection is on edge **precision**, which under
the null is independent of the curl being tested — the script never inspects the
residual. Betrayal's weakest edge was 4.4 SE, so this never bit there.

---

## Reproducing

```bash
python3 scripts/cycle_test.py --theme Humor --stages subsets,prefills   # CPU gate, ~3 min
python3 scripts/cycle_test.py --theme Humor --stages train,generate,judge,cycle,plot
python3 scripts/cycle_power.py --run-dir cycle_test_humor \
    --out data/analysis/cycle_power_humor.json --fig data/figures/cycle_power_humor.png
python3 scripts/cycle_cross_theme.py
python3 scripts/cycle_test.py --selftest        # null calibration of the statistic
```

Needs `.env` with `OPENAI_API_KEY` (gitignored).

**Not committed:** `*/subsets/` (~206MB per theme) and `data/SimpleStories/` (1.6GB),
both regenerable — see `.gitignore`. Adapter weights (`*.safetensors`) are also
ignored, but `adapter_config.json` and `losses.json` are kept.

**Committed:** all judged scores, all raw completions for the cycle tests, prefills,
manifests, results JSON and figures. Cycle-test completions are kept deliberately —
their judged files carry only `{F, id}`, and LoRA training here is **not**
bit-reproducible (two adapters trained under identical settings have different md5s),
so those generations could not be recovered.

---

## Open

- Humor small pin (the first-order assumption is weakest at 7–14% base rates)
- A real dose sweep with diagonal arms, per §5
- Amnesia — the fourth theme, not yet run through the cycle test
