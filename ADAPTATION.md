# Predictable policies with incomplete distribution information

[Source](src/strategic_rc/adaptation.py) · [Deterministic checks](tests/test_adaptation.py) · [Boundary and disclosure checks](tests/test_feedback_revision.py)

The historical account in the main theorem and the predictable benchmarks in the proof companion answer different questions. The former is selected by the standard verification command. The latter are opt-in policies that keep the same feasible stake interval, multiplier, monitoring rule and paid deadline. They may start immediately. They do not require fitting a distribution to future observations.

## Running a check

This extension uses mpmath 1.3 or later in addition to the basic package. To avoid loading an optional binary arithmetic backend on Windows, set `$env:MPMATH_NOGMPY="1"` before starting Python. Each feedback account uses a private precision context. From the code directory, set `$env:PYTHONPATH="src"` and run the following Python example.

```python
from strategic_rc.history import Design
from strategic_rc.adaptation import adaptive_account, verify_adaptive

design = Design(n=16, m=3, alpha="0.5", beta="0.2", c="0.9")
stream = adaptive_account(design, U=1)
stake_before_first_pair = stream.next_stake
state = stream.observe(-10)
assert state.approved and state.labels == 1

waiting = verify_adaptive(design, 1, [0, 0, 0, -10], pilot=design.m)
assert waiting.approved and waiting.labels == 4
```

This example checks a crossing identity on a specified score prefix. Choose the information regime, cap, precision, pilot and multiplier before requesting the first pair. Do not combine successful decisions from multiple policies. Each score must be the paired contrast $Z$ with the same precommitted upper bound $U$. The command-line lock for a scalar file must declare `"score_convention": "raw_contrast"` at the top level. The declared level is local. Any family-level application still needs a fixed valid family procedure.

## Information supplied to the algorithm

| Keyword arguments | Procedure | Companion pages |
|---|---|---|
| None | Immediate block rule using estimates from completed blocks | CII–CXIX |
| `pilot=m` | Pay for a cash prefix, then use either the block rule or a pilot estimate with a separate final-block correction | CXCI–CCII |
| `v_star=v, xi=xi` | Direct corrected feedback using two disclosed scalar inputs | CXLII–CXLIII |
| `v_star=v` | Estimate higher tilted moments during active betting and average corrected actions over tilt strengths | CXXXIV–CXLI, CLXI–CLXVII |
| `v_star=v, pilot=m` | Use the scale-only grid for a short pilot or a pilot-weighted integral thereafter | CCIII–CCXIII |

All variants accept `raw=True` for the original unclipped multiplier. The default uses lower clipping. The choice changes the settlement of capital and can consequently change later actions. Use the separate historical `Account(..., raw=True)` for the pathwise same-stake comparison of the main theorem.

The supplied $v_\star$ is the second moment of $Z$ under the **centered exponential tilt** of its law. The correction $\xi$ is the signed combination of tilted skewness, tilt strength and residual dispersion on page CXLII. These inputs are not ordinary response moments. When both are supplied, a declared pilot only delays the first bet. The active rule already has both required inputs.

### Locking disclosed quantities

For a **known external law**, derive the desired inputs before testing. The following example passes just the scale, in squared $Z$ units. It illustrates the data interface.

```python
from fractions import Fraction
import json
from strategic_rc.adaptation import adaptive_account, feedback_inputs
from strategic_rc.history import Design
from strategic_rc.rates import dynamic_terms

law = [(-1, Fraction(3, 4)), (1, Fraction(1, 4))]
terms = dynamic_terms(law)
settings = feedback_inputs(terms, disclose_xi=False)
assert "xi" not in settings
account = adaptive_account(Design(16, 1, "0.5", "0.2"), 1, **settings)
assert account.feedback_status["information"] == "scale"
assert json.loads(json.dumps(settings)) == settings
```

For the two-input comparison choose `disclose_xi=True`. The helper exports only the disclosed scalars and the source tag `dynamic_terms_binary64`. Its decimal strings preserve the exact binary64 ratios with zero additional conversion error. The estimation or numerical error relative to the population inputs is unknown. Record the law and solver separately for the comparison. Passing the two Python floats explicitly via `v_star=terms.variance, xi=terms.xi` records `external_binary64`. Other supplied exact scalar inputs have the tag `supplied`. The tag records the declared provenance and cannot verify it. The scalar conversion exception applies only to these parameters. Scores, bounds and design inputs still use the exact input contract.

For an unknown law omit both parameters. The tag is `undisclosed`. The optional pilot then uses paid observations according to the locked strategy. The outer finite-law evaluator never supplies the law to this account. Deriving parameters from the same future verification scores would violate predictability. Using approximate inputs also requires a separate error argument before applying results that assume the true tilted quantities.

### Which observations enter an action

The total budget is `design.n`. The optional `pilot` count defaults to zero, independent of the historical rule’s `design.m`. Every pilot row uses a zero stake. The eligible horizon is the difference between the total and pilot counts. All pilot observations are charged, including any that the estimator does not use. The block update operates on $X=-Z/U$ with block-specific truncation for the virtual history. The capital used for the approval decision is settled on the original score. Virtual gains alone never authorize approval.

`block_lengths` mirrors two dyadic wings around the central block. The pilot-based rule requires a pilot at least as large as the eligible horizon to the three-quarter power. It uses the smaller of the pilot count and the integer part of a quarter of the eligible horizon. The centered root, scale and corrections are estimated from this prefix alone. A missing positive root leaves the main holding in cash and keeps the auxiliary holding active. The last block restores the original pilot estimate. Its sensitivity uses the derivative at that saved estimate, after the current bounded score has settled. The derivative cannot affect the stake on that score.

The scale-only integral uses at most the integer part of the logarithm of the eligible horizon. It requires an effective pilot at least as large as the square root of that logarithm. A failed anchor uses unit tilt and zero pilot precision, as specified on page CCV. The first active observations still estimate higher tilted moments. For small horizons with an empty late grid, the earlier common-scale grid on page CXXXVII is used. The integral branch uses a mode-centered quadrature on the prescribed interval. It truncates the two tails by a log-density drop chosen from working precision.

### Numerical actions and wealth

The first interior action without a reserve at $\alpha=1/2$ has $z=0$ and $H=1$. Its proposed fraction $a$ on $X=-Z/U$ satisfies

$$
a^2\pi=d,\qquad d=2\beta^2/N,
$$

where $\beta=1$ for the first unknown-law block and $\beta=U/\sqrt{v_\star}$ for the two-input rule. This $\beta$ is a scale factor. Given rational bounds $l\le\pi\le h$, the condition $d\le c^2 l$ certifies $a\le c$, and $d>c^2 h$ certifies $a>c$. The code narrows the bracket using Machin's identity and alternating series before deciding whether the proposed action is feasible. The output `centered_initial_cap_feasible` reports this comparison and is null when it was not used. The fixed edge continuation also uses an exact squared comparison, including equality at the closed cap.

Other numerical cap comparisons and several interior branch tests screen for near ties. When a comparison is too close, the policy replays the virtual history once at increased precision, retaining all paid rows and every executed rational stake. A remaining ambiguous action raises `ActionUnresolved`. The stream stops before requesting the next score. Finite-law enumeration propagates the error without assigning a miss to that path or discarding its mass.

The status `action_check="guarded_numerical"` describes this policy. `action_refined` and `action_dps` report replay and working precision. `refinement_probability` gives the mass of paths requiring virtual replay in the finite-law evaluator. The flags `settlement_unresolved` and its alias `unresolved` address only passage of **executed** bets. The guards do not supply a uniform enclosure for all real-arithmetic feedback branches.

### Numerical conventions and scope

- The upper comparison shape uses the exponents on page CII, odd degree 513 and band constant 32. The latter satisfies the margin on page CIV. The shape integral is evaluated by its hypergeometric antiderivative. The terminal sensitivity and both edge continuations have separate checks.
- In the reserve constructions, an infeasible initial split holds cash. This includes a local level at or below the reciprocal square root of the eligible horizon. The pilot rule also holds cash when a whole quarter of that horizon is empty. Infeasible actions and skipped bands follow the companion's cash conventions. These can matter appreciably at ordinary budgets.
- The feedback uses rounded numerical estimates. The executed fraction is converted to a rational and checked against the exact closed cap. The actual wealth and running p-value use the directed enclosures in `Account`. A possibly crossed prefix is checked by multiplying its exact rational factors before allowing another stake. The reported decision still requires a certified lower wealth bound. A straddling interval can remain unresolved.
- Near the upper virtual-capital endpoint the normal survival coordinate can reach the negative band while the capital itself rounds to unity. If the current precision cannot separate this endpoint reliably, the policy recomputes the virtual state from settled observations at higher precision. It retains every executed rational stake and the original wealth ledger. A second unresolved endpoint raises an arithmetic error and invalidates the stream. Ordinary paths keep their original precision. This safeguard does not establish a uniform error bound on every policy decision.
- `pilot_tilt(scores, U)` reports a numerical estimate from the specified prefix, or `None` if it lacks a unique positive root. It does not infer the validity of a pilot from its values. Never use this function to select an input retrospectively on the tested prefix.
- Inference requires the same conditional sampling assumptions as the main test. The logarithmic loss results concern the real-arithmetic policies at fixed alternatives and corresponding information regimes. Floating-point approximation of the normal coordinate, grid weights and integrals has no proved uniform rate transfer here. The separate precision bound for the historical account does not apply to these comparisons. The procedures supply executable policies and no empirical power estimates.

## Independent checks

Run `python -B -W error -m pytest -p no:cacheprovider -q tests/test_adaptation.py tests/test_advanced.py tests/test_feedback_revision.py`. The tests compare the pilot estimates with analytically tilted finite laws, the first and later stakes with independent normal-coordinate formulas, the last-block sensitivity with numerical differentiation, and the monetary updates with direct rational products along every path of a short centered law. They also check exact block exhaustion, the corrected length inequality, guard conditions, both edge continuations and a sharply concentrated integral with a known mean.

The boundary checks use a second arctangent identity for $\pi$. They place rational caps on either side of $1/\sqrt{\pi}$, enumerate both two-draw trees and verify that a persistent ambiguity on a later proposal prevents any further score read. Separate checks cover the parameter bridge, source tags and restricted disclosure.
