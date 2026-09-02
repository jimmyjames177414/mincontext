"""The probabilistic oracle: does this subset of the context still break?

Why the default is not K-of-N
-----------------------------
The obvious design is the one the literature ships: run N trials, call the subset
failure-inducing if at least K of them fail. Groce & Holmes (QRS 2020,
https://agroce.github.io/qrs20-2.pdf) show that this is unsound in a specific and practical
way:

    "Delta-debugging can easily act as a flakiness multiplier. ... we have often observed
    delta-debugging taking a test that had such a high probability of failure that we were
    unaware it was 'flaky' ... and transforming it into a test that only failed once in every
    10 to 20 executions."

Their diagnosis is publication bias inside the reducer. A reduction runs thousands of
candidate evaluations, so sooner or later *some* candidate gets a lucky over-estimate of its
failure probability. ddmin accepts it and never backtracks, and from then on the reducer is
stuck with a weaker failure than the one it started from. Nothing in the run looks wrong.

Their fix, implemented here as the default, is dynamic sampling with M replications, biased
deliberately toward false negatives:

    verdict(subset):
        for round in 0 .. M-1:
            T = failures over N fresh evaluations
            if T / N < p:  return NOT_REPRODUCED     # cheap early exit
        return REPRODUCED

A lucky round is cheap. Three independent lucky rounds are not: at p = 0.8, N = 10 and a true
failure probability of 0.45, one round passes about 2.7% of the time and three consecutive
rounds about 0.002% of the time. ``tests/test_flakiness_multiplier.py`` runs both modes
against the same seeded landscape and shows the difference in outcomes rather than asserting
it in prose.

``--stats-mode kofn`` restores the single-round behaviour, so the two can be compared on the
same failure. It is not the default.

Two honest caveats about this implementation
--------------------------------------------
**Verdicts are memoised by subset.** Asking about the same set of surviving units twice
returns the first answer rather than re-sampling. That is a large cost saving and standard
practice, but it does mean a lucky verdict is reused rather than getting a second chance to be
caught. M x N makes a lucky verdict very unlikely in the first place; it does not make it
impossible.

**The inconclusive count is conservative.** The within-round early exit stops as soon as the
threshold is unreachable, which can happen before any failure has been observed. Such a round
is recorded as a plain "did not reproduce" rather than as inconclusive, so the reported
flakiness fraction is a lower bound on how grey the search really was.
"""

from __future__ import annotations

import enum
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .cache import ResponseCache, cache_key
from .cxs import ModelDescriptor, Outcome, Trial, new_ulid, utc_now
from .errors import BudgetExhausted
from .predicate import FailurePredicate
from .providers import Provider, ProviderResponse
from .stats import format_rate, wilson_interval
from .units import ContextTree

# A heuristic, not a measurement: above this share of inconclusive verdicts the report says
# the failure is too flaky to minimise rather than presenting a confident-looking result.
INCONCLUSIVE_WARN_FRACTION = 0.25


class Verdict(enum.Enum):
    REPRODUCED = "reproduced"
    NOT_REPRODUCED = "not_reproduced"
    #: Some trials failed, but not enough to clear the threshold. Treated as NOT_REPRODUCED
    #: for reduction safety, counted and reported separately because a run full of these
    #: means the failure is too flaky to minimise honestly.
    INCONCLUSIVE = "inconclusive"


@dataclass
class OracleResult:
    """What one subset evaluation observed. Never aggregated in place."""

    verdict: Verdict
    intervention_id: str
    failures: int
    trials: int
    rounds_run: int
    round_failures: list[int] = field(default_factory=list)
    responses: list[str] = field(default_factory=list)
    #: Per-response outcome, parallel to ``responses``. Kept so callers never have to
    #: re-evaluate the predicate, which for a ``script`` predicate would re-run a command.
    outcomes: list[bool] = field(default_factory=list)
    trial_ids: list[str] = field(default_factory=list)
    complete: bool = False

    @property
    def reproduced(self) -> bool:
        return self.verdict is Verdict.REPRODUCED

    def failing_responses(self) -> list[str]:
        return [text for text, failed in zip(self.responses, self.outcomes, strict=True) if failed]

    @property
    def rate(self) -> float:
        return self.failures / self.trials if self.trials else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.failures, self.trials)

    def describe(self) -> str:
        return format_rate(self.failures, self.trials)


@dataclass
class CallBudget:
    """A hard stop on real model calls. Cache hits do not count; they cost nothing."""

    max_calls: int | None = None
    used: int = 0

    def spend(self) -> None:
        if self.max_calls is not None and self.used >= self.max_calls:
            raise BudgetExhausted(
                f"--max-calls {self.max_calls} reached; stopping and reporting the best "
                "reduction found so far"
            )
        self.used += 1


TrialSink = Callable[[Trial, Outcome], None]


def intervention_id_for(removed: frozenset[str]) -> str:
    """A stable id for "the context with exactly these units removed"."""
    if not removed:
        return "noop"
    digest = hashlib.sha256("|".join(sorted(removed)).encode("utf-8")).hexdigest()
    return f"remove-{digest[:12]}"


class Oracle:
    """Turns a set of surviving unit ids into a verdict, and records every trial it runs.

    The reducer never sees a provider, a cache or a predicate; it sees this object. That is
    what lets the whole reduction algorithm be tested with no network at all.
    """

    def __init__(
        self,
        tree: ContextTree,
        provider: Provider,
        predicate: FailurePredicate,
        *,
        cache: ResponseCache | None = None,
        budget: CallBudget | None = None,
        trials: int = 10,
        threshold: int = 8,
        rounds: int = 3,
        stats_mode: str = "mxn",
        stochastic: bool = True,
        experiment_id: str = "",
        sink: TrialSink | None = None,
    ) -> None:
        if stats_mode not in {"mxn", "kofn"}:
            raise ValueError("stats_mode must be 'mxn' or 'kofn'")
        if trials < 1:
            raise ValueError("trials (N) must be at least 1")
        if not 1 <= threshold <= trials:
            raise ValueError("threshold (K) must be between 1 and trials (N)")
        if rounds < 1:
            raise ValueError("rounds (M) must be at least 1")

        self.tree = tree
        self.provider = provider
        self.predicate = predicate
        self.cache = cache or ResponseCache(enabled=False)
        self.budget = budget or CallBudget()
        self.n = trials
        self.k = threshold
        self.m = rounds if stats_mode == "mxn" else 1
        self.stats_mode = stats_mode
        self.stochastic = stochastic
        self.experiment_id = experiment_id or new_ulid()
        self.sink = sink

        self.evaluations = 0
        self.inconclusive = 0
        self.memo: dict[frozenset[str], OracleResult] = {}
        #: intervention id -> the unit ids it removed. Every trial references one of these,
        #: so the emitted ``interventions.json`` covers every trial in ``trials.jsonl``.
        self.interventions: dict[str, frozenset[str]] = {}
        self._all_ids = tree.all_ids()
        self._descriptor: ModelDescriptor = provider.describe()

    # -- public API ----------------------------------------------------------------

    def evaluate(
        self, kept: frozenset[str], *, complete: bool = False, repeat_offset: int = 0
    ) -> OracleResult:
        """Decide whether the context restricted to ``kept`` still reproduces the failure.

        ``complete=True`` disables the within-round early exit so every trial actually runs.
        Used for the baseline gate and the final result, where the reported rate has to be
        computed on complete data rather than on a search shortcut.

        ``repeat_offset`` shifts the repeat indices, and therefore the cache keys, so a
        caller can draw genuinely fresh samples. The final verification uses it: re-scoring
        the winning subset on the same samples that caused it to win would reproduce in
        miniature exactly the publication bias this module exists to avoid.
        """
        memoise = not complete and repeat_offset == 0
        if memoise and kept in self.memo:
            return self.memo[kept]

        removed = frozenset(self._all_ids - kept)
        intervention = intervention_id_for(removed)
        self.interventions.setdefault(intervention, removed)
        needed = self.k

        round_failures: list[int] = []
        responses: list[str] = []
        outcomes: list[bool] = []
        trial_ids: list[str] = []
        total_failures = 0
        total_trials = 0
        verdict = Verdict.REPRODUCED

        for round_index in range(self.m):
            failures = 0
            for j in range(self.n):
                repeat_index = repeat_offset + round_index * self.n + j
                text, trial_id, reproduced = self._one_trial(kept, intervention, repeat_index)
                responses.append(text)
                outcomes.append(reproduced)
                trial_ids.append(trial_id)
                total_trials += 1
                if reproduced:
                    failures += 1
                remaining = self.n - j - 1
                if not complete and failures + remaining < needed:
                    break  # this round can no longer clear the threshold
            round_failures.append(failures)
            total_failures += failures
            if failures < needed:
                verdict = Verdict.INCONCLUSIVE if failures > 0 else Verdict.NOT_REPRODUCED
                if not complete:
                    break

        if complete and verdict is not Verdict.REPRODUCED:
            # With early exit disabled every round ran, so decide on all of them.
            verdict = (
                Verdict.REPRODUCED
                if all(f >= needed for f in round_failures)
                else (Verdict.INCONCLUSIVE if total_failures > 0 else Verdict.NOT_REPRODUCED)
            )

        result = OracleResult(
            verdict=verdict,
            intervention_id=intervention,
            failures=total_failures,
            trials=total_trials,
            rounds_run=len(round_failures),
            round_failures=round_failures,
            responses=responses,
            outcomes=outcomes,
            trial_ids=trial_ids,
            complete=complete,
        )
        self.evaluations += 1
        if verdict is Verdict.INCONCLUSIVE:
            self.inconclusive += 1
        if memoise:
            self.memo[kept] = result
        return result

    @property
    def verification_offset(self) -> int:
        """Repeat offset that guarantees fresh samples for a final verification."""
        return self.m * self.n

    def test(self, kept: frozenset[str]) -> bool:
        """The boolean the reducer sees. INCONCLUSIVE counts as "did not reproduce"."""
        return self.evaluate(kept).reproduced

    @property
    def inconclusive_fraction(self) -> float:
        return self.inconclusive / self.evaluations if self.evaluations else 0.0

    @property
    def too_flaky(self) -> bool:
        return self.inconclusive_fraction > INCONCLUSIVE_WARN_FRACTION

    def describe_settings(self) -> str:
        if self.stats_mode == "mxn":
            return (
                f"M x N dynamic sampling (Groce & Holmes): {self.m} rounds of {self.n} trials, "
                f"each round needs >= {self.k}/{self.n} failures"
            )
        return f"K-of-N: {self.k} of {self.n} trials must fail"

    # -- internals -----------------------------------------------------------------

    def _one_trial(
        self, kept: frozenset[str], intervention_id: str, repeat_index: int
    ) -> tuple[str, str, bool]:
        request = self.tree.render(kept)
        prompt_sha = request.sha256()
        key = cache_key(self._descriptor, prompt_sha, repeat_index, include_repeat=self.stochastic)

        cached = self.cache.get(key)
        error: str | None = None
        if cached is not None:
            response: ProviderResponse | None = cached
        else:
            self.budget.spend()
            try:
                response = self.provider.complete(request, repeat_index=repeat_index)
            # A provider failure is data about this trial, not a reason to abandon the run:
            # it is recorded on the Trial as an error and scored as 'did not reproduce'.
            except Exception as exc:
                response = None
                error = f"{type(exc).__name__}: {exc}"
            if response is not None:
                self.cache.put(key, response)

        text = response.text if response is not None else ""
        trial_id = new_ulid()
        # Evaluated exactly once per trial: a `script` predicate runs a real command, and
        # running it twice would double the cost and any side effect it has.
        reproduced, detail = self.predicate.evaluate(text)
        if self.sink is not None:
            trial = Trial(
                trial_id=trial_id,
                experiment_id=self.experiment_id,
                intervention_id=intervention_id,
                item_id=self.tree.trace_id,
                repeat_index=repeat_index,
                model=self._descriptor,
                prompt_sha256=prompt_sha,
                response_text=text if error is None else None,
                cached=cached is not None,
                observed_at=utc_now(),
                latency_ms=None if cached is not None or response is None else response.latency_ms,
                usage=response.usage if response is not None else None,
                error=error,
            )
            outcome = Outcome(
                trial_id=trial_id,
                scorer=self.predicate.scorer_id,
                score=1.0 if reproduced else 0.0,
                passed=reproduced,
                detail=_shrink_detail(detail),
            )
            self.sink(trial, outcome)
        return text, trial_id, reproduced


def _shrink_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """Keep outcome detail small; trials.jsonl already holds the full response."""
    out: dict[str, Any] = {}
    for key, value in detail.items():
        out[key] = value[:200] if isinstance(value, str) else value
    return out
