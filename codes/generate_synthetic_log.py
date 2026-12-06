import pm4py
from pm4py.objects.process_tree.obj import ProcessTree, Operator
from pm4py.algo.simulation.playout.process_tree import algorithm as tree_playout
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.objects.log.obj import EventLog, Trace, Event
from datetime import datetime, timedelta
import random
import os

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DEMOGRAPHIC_ATTRIBUTE = "protected"

POSITIVE_OUTCOME_ACTIVITY = "Receive Offer Acceptance"

# ── RESOURCE POOL ─────────────────────────────────────────────────────────────
# Shared pool of resources from which one is sampled per event.
# When no resource bias is configured, all resources are equally likely.
# Resource bias is injected by passing a different weight distribution per group.

RESOURCE_POOL = [
    "Officer A",
    "Officer B",
    "Officer C",
    "Officer D",
]

# ══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════

random.seed(42)


# ── HELPER: build a leaf node ────────────────────────────────────────────────

def leaf(label):
    return ProcessTree(label=label)


# ── BUILD THE PROCESS TREE 1 ───────────────────────────────────────────────────


def build_hiring_tree():
    """
    Hiring process:
    Receive Application →
        LOOP(Screen CV, Request CV Revision) →
        XOR(
            Reject Application,
            Conduct Phone Interview → XOR(
                Reject Application,
                Conduct Technical Assessment → XOR(
                    Reject Application,
                    Conduct Hiring Manager Interview →
                        PARALLEL(Perform Background Check,
                                 Perform Reference Check) →
                        Extend Offer →
                        XOR(Receive Offer Acceptance,
                            Receive Offer Rejection)
                )
            )
        )
    """

    # Offer outcome
    offer_outcome = ProcessTree(operator=Operator.XOR)
    offer_outcome.children = [
        leaf("Receive Offer Acceptance"),
        leaf("Receive Offer Rejection"),
    ]
    for c in offer_outcome.children:
        c.parent = offer_outcome

    # Offer sequence
    offer_seq = ProcessTree(operator=Operator.SEQUENCE)
    offer_seq.children = [
        leaf("Extend Offer"),
        offer_outcome,
    ]
    for c in offer_seq.children:
        c.parent = offer_seq

    # Parallel checks
    parallel_checks = ProcessTree(operator=Operator.PARALLEL)
    parallel_checks.children = [
        leaf("Perform Background Check"),
        leaf("Perform Reference Check"),
    ]
    for c in parallel_checks.children:
        c.parent = parallel_checks

    # Hiring manager branch
    post_hm_seq = ProcessTree(operator=Operator.SEQUENCE)
    post_hm_seq.children = [
        leaf("Conduct Hiring Manager Interview"),
        parallel_checks,
        offer_seq,
    ]
    for c in post_hm_seq.children:
        c.parent = post_hm_seq

    # XOR after technical assessment
    xor_after_tech = ProcessTree(operator=Operator.XOR)
    xor_after_tech.children = [
        leaf("Reject Application"),
        post_hm_seq,
    ]
    for c in xor_after_tech.children:
        c.parent = xor_after_tech

    # Technical assessment branch
    tech_seq = ProcessTree(operator=Operator.SEQUENCE)
    tech_seq.children = [
        leaf("Conduct Technical Assessment"),
        xor_after_tech,
    ]
    for c in tech_seq.children:
        c.parent = tech_seq

    # XOR after phone interview
    xor_after_phone = ProcessTree(operator=Operator.XOR)
    xor_after_phone.children = [
        leaf("Reject Application"),
        tech_seq,
    ]
    for c in xor_after_phone.children:
        c.parent = xor_after_phone

    # Phone interview branch
    phone_seq = ProcessTree(operator=Operator.SEQUENCE)
    phone_seq.children = [
        leaf("Conduct Phone Interview"),
        xor_after_phone,
    ]
    for c in phone_seq.children:
        c.parent = phone_seq

    # XOR after CV screening loop
    xor_after_cv = ProcessTree(operator=Operator.XOR)
    xor_after_cv.children = [
        leaf("Reject Application"),
        phone_seq,
    ]
    for c in xor_after_cv.children:
        c.parent = xor_after_cv

    # CV screening loop
    cv_loop = ProcessTree(operator=Operator.LOOP)
    cv_loop.children = [
        leaf("Screen CV"),
        leaf("Request CV Revision"),
    ]
    for c in cv_loop.children:
        c.parent = cv_loop

    # Root sequence
    root = ProcessTree(operator=Operator.SEQUENCE)
    root.children = [
        leaf("Receive Application"),
        cv_loop,
        xor_after_cv,
    ]
    for c in root.children:
        c.parent = root

    return root

# ── BUILD THE PROCESS TREE 2 ───────────────────────────────────────────────────


def build_loan_tree():
    """
    Loan application process:

    Receive Application →
        LOOP(Verify Documents, Request Document Resubmission) →
        Assess Credit →
        XOR(
            Reject Application,                              ← early rejection
            SEQUENCE(
                Evaluate Risk,
                XOR(
                    Reject Application,                      ← mid rejection
                    SEQUENCE(
                        PARALLEL(Check Collateral, Verify Employment),
                        XOR(
                            Reject Application,              ← late rejection
                            SEQUENCE(
                                Approve Loan,
                                XOR(
                                    SEQUENCE(
                                        Record Loan Agreement Signature,
                                        Disburse Funds,
                                    ),
                                    Receive Loan Offer Decline,
                                )
                            )
                        )
                    )
                )
            )
        )
    """

    # ── leaf helper (local, mirrors the module-level one) ─────────────────
    def _leaf(label):
        return ProcessTree(label=label)

    # ── Positive end: Record Loan Agreement Signature → Disburse Funds ───
    completion_seq = ProcessTree(operator=Operator.SEQUENCE)
    completion_seq.children = [
        _leaf("Record Loan Agreement Signature"),
        _leaf("Disburse Funds"),
    ]
    for c in completion_seq.children:
        c.parent = completion_seq

    # ── XOR: customer accepts or declines the approved offer ─────────────
    offer_xor = ProcessTree(operator=Operator.XOR)
    offer_xor.children = [
        completion_seq,
        _leaf("Receive Loan Offer Decline"),
    ]
    for c in offer_xor.children:
        c.parent = offer_xor

    # ── Sequence after approval ───────────────────────────────────────────
    post_approval_seq = ProcessTree(operator=Operator.SEQUENCE)
    post_approval_seq.children = [
        _leaf("Approve Loan"),
        offer_xor,
    ]
    for c in post_approval_seq.children:
        c.parent = post_approval_seq

    # ── PARALLEL: Check Collateral || Verify Employment ──────────────────
    parallel_checks = ProcessTree(operator=Operator.PARALLEL)
    parallel_checks.children = [
        _leaf("Check Collateral"),
        _leaf("Verify Employment"),
    ]
    for c in parallel_checks.children:
        c.parent = parallel_checks

    # ── XOR after parallel checks ─────────────────────────────────────────
    xor_after_parallel = ProcessTree(operator=Operator.XOR)
    xor_after_parallel.children = [
        _leaf("Reject Application"),
        post_approval_seq,
    ]
    for c in xor_after_parallel.children:
        c.parent = xor_after_parallel

    # ── Sequence: parallel checks → XOR ──────────────────────────────────
    parallel_seq = ProcessTree(operator=Operator.SEQUENCE)
    parallel_seq.children = [
        parallel_checks,
        xor_after_parallel,
    ]
    for c in parallel_seq.children:
        c.parent = parallel_seq

    # ── XOR after Evaluate Risk ───────────────────────────────────────────
    xor_after_risk = ProcessTree(operator=Operator.XOR)
    xor_after_risk.children = [
        _leaf("Reject Application"),
        parallel_seq,
    ]
    for c in xor_after_risk.children:
        c.parent = xor_after_risk

    # ── Sequence: Evaluate Risk → XOR ────────────────────────────────────
    risk_seq = ProcessTree(operator=Operator.SEQUENCE)
    risk_seq.children = [
        _leaf("Evaluate Risk"),
        xor_after_risk,
    ]
    for c in risk_seq.children:
        c.parent = risk_seq

    # ── XOR after Assess Credit ───────────────────────────────────────────
    xor_after_credit = ProcessTree(operator=Operator.XOR)
    xor_after_credit.children = [
        _leaf("Reject Application"),
        risk_seq,
    ]
    for c in xor_after_credit.children:
        c.parent = xor_after_credit

    # ── Verify Documents loop ─────────────────────────────────────────────
    # LOOP(body=Verify Documents, redo=Request Document Resubmission)
    doc_loop = ProcessTree(operator=Operator.LOOP)
    doc_loop.children = [
        _leaf("Verify Documents"),
        _leaf("Request Document Resubmission"),
    ]
    for c in doc_loop.children:
        c.parent = doc_loop

    # ── Root sequence ─────────────────────────────────────────────────────
    root = ProcessTree(operator=Operator.SEQUENCE)
    root.children = [
        _leaf("Receive Application"),
        doc_loop,
        _leaf("Assess Credit"),
        xor_after_credit,
    ]
    for c in root.children:
        c.parent = root

    return root

# ── OUTCOME HELPERS ──────────────────────────────────────────────────────────

def get_last_activity(trace):
    if len(trace) == 0:
        return None
    return trace[-1]["concept:name"]


def is_positive(trace):
    return get_last_activity(trace) == POSITIVE_OUTCOME_ACTIVITY


def partition_by_outcome(simulated_log):
    positive = []
    negative = []
    for trace in simulated_log:
        if is_positive(trace):
            positive.append(trace)
        else:
            negative.append(trace)
    return positive, negative


def resample_to_outcome_rate(simulated_log, num_traces, outcome_rate):
    positive, negative = partition_by_outcome(simulated_log)

    n_positive = round(num_traces * outcome_rate)
    n_negative = num_traces - n_positive

    if len(positive) == 0 and n_positive > 0:
        raise ValueError("No positive-outcome traces found.")
    if len(negative) == 0 and n_negative > 0:
        raise ValueError("No negative-outcome traces found.")

    sampled_positive = (
        random.choices(positive, k=n_positive) if n_positive > 0 else []
    )
    sampled_negative = (
        random.choices(negative, k=n_negative) if n_negative > 0 else []
    )

    combined = sampled_positive + sampled_negative
    random.shuffle(combined)
    return combined


# ── ACTIVITY BIAS HELPERS ────────────────────────────────────────────────────

def count_activity_occurrences(trace, activity):
    """Return the number of times activity appears in trace."""
    return sum(1 for event in trace if event["concept:name"] == activity)


def get_activity_rate_distribution(simulated_log, activity):
    """
    Print the distribution of per-trace occurrence counts for a given activity.
    Call this on a discovery playout to understand what count values are
    available before setting activity_bias_activity and activity_target_mean_rate.

    Returns
    -------
    dict: count -> number of traces with that count
    """
    counts = {}
    for trace in simulated_log:
        n = count_activity_occurrences(trace, activity)
        counts[n] = counts.get(n, 0) + 1

    print(f"\nOccurrence distribution for activity '{activity}':")
    for k in sorted(counts):
        print(f"  count={k} : {counts[k]} traces")
    print()

    return counts


def resample_to_activity_rate(simulated_log, num_traces, activity, target_mean_rate):
    """
    Draw num_traces traces from simulated_log such that the mean per-case
    occurrence count of `activity` across the sampled traces is as close as
    possible to target_mean_rate.

    This matches the normalized activity bias definition:
        n_bar_{e,g} = (1 / N_g) * sum_{c in S_g} #(e, c)

    Bias between two groups is detected when the ratio of their mean rates
    falls below theta_a.  By setting different target_mean_rate values for
    S1 and S2, the caller controls how far apart the two group means end up.

    Strategy: assign each trace a sampling weight proportional to how close
    its own occurrence count is to target_mean_rate, then draw a weighted
    sample.  This avoids hard partitioning and works even when the activity
    appears in every trace (e.g. 'Application Received').

    Parameters
    ----------
    simulated_log    : list of Trace
    num_traces       : int
    activity         : str
    target_mean_rate : float >= 0
        Desired mean number of times `activity` should appear per trace.
        Values between the min and max occurrence counts in the pool are
        most reliable.

    Returns
    -------
    list of Trace, length == num_traces, shuffled.
    """
    if target_mean_rate < 0:
        raise ValueError(
            f"target_mean_rate must be >= 0, got {target_mean_rate}"
        )

    # Compute per-trace occurrence counts
    occurrence_counts = [
        count_activity_occurrences(trace, activity)
        for trace in simulated_log
    ]

    max_count = max(occurrence_counts) if occurrence_counts else 0

    if max_count == 0:
        raise ValueError(
            f"Activity '{activity}' does not appear in any trace in the pool. "
            f"Cannot bias towards a non-zero mean rate."
        )

    # Build sampling weights: traces whose count is closer to target_mean_rate
    # receive higher weight.  We use a Gaussian-shaped weight so that traces
    # exactly at the target get weight 1 and weight decays smoothly away from
    # it.  The bandwidth sigma is set to half the count range so that even
    # traces far from the target still have non-zero weight (avoiding empty
    # pools for extreme targets).
    sigma = max(max_count / 2.0, 0.5)  # avoid division by zero for max_count==0
    weights = [
        max(
            1e-6,  # floor to keep every trace reachable
            # Gaussian weight centred on target_mean_rate
            # (using the import-free math expression below)
            (2.718281828 ** (-0.5 * ((c - target_mean_rate) / sigma) ** 2))
        )
        for c in occurrence_counts
    ]

    sampled = random.choices(simulated_log, weights=weights, k=num_traces)

    # Verify and report achieved mean for transparency
    achieved_mean = sum(
        count_activity_occurrences(t, activity) for t in sampled
    ) / len(sampled)

    print(
        f"  activity='{activity}': target mean rate={target_mean_rate:.3f}, "
        f"achieved mean rate={achieved_mean:.3f} over {num_traces} traces"
    )

    random.shuffle(sampled)
    return sampled


# ── RESOURCE BIAS HELPERS ─────────────────────────────────────────────────────

def build_resource_weights(resource_pool, biased_resource, biased_resource_weight):
    """
    Build a probability weight list over resource_pool such that
    biased_resource receives biased_resource_weight and all other
    resources share the remaining weight equally.

    Parameters
    ----------
    resource_pool          : list of str
        The shared pool of resource names.
    biased_resource        : str
        The resource to over- or underrepresent.
    biased_resource_weight : float  [0.0, 1.0]
        Probability mass assigned to biased_resource.
        Values > 1/len(resource_pool) overrepresent it;
        values < 1/len(resource_pool) underrepresent it.

    Returns
    -------
    list of float — unnormalized weights aligned with resource_pool.
    """
    if biased_resource not in resource_pool:
        raise ValueError(
            f"Resource '{biased_resource}' not found in resource pool: {resource_pool}"
        )
    if not (0.0 <= biased_resource_weight <= 1.0):
        raise ValueError(
            f"biased_resource_weight must be between 0.0 and 1.0, "
            f"got {biased_resource_weight}"
        )

    n_others = len(resource_pool) - 1
    remaining_weight = 1.0 - biased_resource_weight
    other_weight = remaining_weight / n_others if n_others > 0 else 0.0

    weights = []
    for r in resource_pool:
        if r == biased_resource:
            weights.append(biased_resource_weight)
        else:
            weights.append(other_weight)

    return weights


# ── VARIANT BIAS HELPERS ─────────────────────────────────────────────────────

def get_variant(trace):
    """
    Return the variant of a trace as a tuple of activity name strings,
    preserving the order in which events appear.

    This is the canonical variant representation used throughout this script.
    It matches the definition in your bias detection algorithms: a variant is
    a distinct sequence of activities.

    Note: because the process tree contains a PARALLEL node
    (Background Check || Reference Check), two traces that are semantically
    the same hiring path may differ in the order those two activities appear.
    Both orderings are treated as distinct variants here, consistent with
    standard process-mining practice.
    """
    return tuple(event["concept:name"] for event in trace)


def get_available_variants(simulated_log):
    """
    Print and return all unique variants found in simulated_log, sorted by
    frequency descending.

    Call this on a freshly generated playout before setting variant_bias_target
    to discover which exact tuples are available to target.

    Returns
    -------
    list of tuple of str  — unique variants, most frequent first.
    """
    counts = {}
    for trace in simulated_log:
        v = get_variant(trace)
        counts[v] = counts.get(v, 0) + 1

    sorted_variants = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    print("\nAvailable variants in playout (sorted by frequency):")
    for rank, (variant, count) in enumerate(sorted_variants, start=1):
        print(f"  [{rank:2d}] count={count:4d}  {list(variant)}")
    print()

    return [v for v, _ in sorted_variants]


def partition_by_variant(simulated_log, target_variant):
    """
    Split traces into those that exactly match target_variant and all others.

    Parameters
    ----------
    simulated_log  : list of Trace
    target_variant : tuple of str

    Returns
    -------
    matching : list of Trace
    other    : list of Trace
    """
    matching = []
    other    = []
    for trace in simulated_log:
        if get_variant(trace) == target_variant:
            matching.append(trace)
        else:
            other.append(trace)
    return matching, other


def resample_to_variant_rate(simulated_log, num_traces, target_variant, variant_rate):
    """
    Draw num_traces traces from simulated_log such that exactly
    round(num_traces * variant_rate) of them follow target_variant.

    This directly controls the within-variant group proportion p_{v,g} that
    appears in your Variant Bias detection condition:
        (max(p_{v,1}, p_{v,2}) - 0.5) > theta_v

    Parameters
    ----------
    simulated_log  : list of Trace
    num_traces     : int
    target_variant : tuple of str
    variant_rate   : float  [0.0, 1.0]

    Returns
    -------
    list of Trace, length == num_traces, shuffled.
    """
    if not (0.0 <= variant_rate <= 1.0):
        raise ValueError(
            f"variant_rate must be between 0.0 and 1.0, got {variant_rate}"
        )

    matching, other = partition_by_variant(simulated_log, target_variant)

    n_matching = round(num_traces * variant_rate)
    n_other    = num_traces - n_matching

    if len(matching) == 0 and n_matching > 0:
        raise ValueError(
            f"No traces found matching the target variant:\n"
            f"  {list(target_variant)}\n"
            f"Call get_available_variants() on your playout to see what exists."
        )
    if len(other) == 0 and n_other > 0:
        raise ValueError(
            "All traces match the target variant — "
            "cannot sample non-matching traces. Lower variant_rate."
        )

    sampled_matching = (
        random.choices(matching, k=n_matching) if n_matching > 0 else []
    )
    sampled_other = (
        random.choices(other, k=n_other) if n_other > 0 else []
    )

    combined = sampled_matching + sampled_other
    random.shuffle(combined)
    return combined


# ── CASE LENGTH BIAS HELPERS ─────────────────────────────────────────────────

def get_trace_length(trace):
    """Return the number of events (activities) in a trace."""
    return len(trace)


def get_length_distribution(simulated_log):
    """
    Print the distinct trace lengths present in simulated_log and their
    frequencies, then return the sorted list of unique lengths.

    Call this once on a discovery playout to understand the length range
    produced by your process tree before choosing min_length_threshold
    and max_length_threshold values.

    Returns
    -------
    list of int — unique trace lengths, sorted ascending.
    """
    counts = {}
    for trace in simulated_log:
        length = get_trace_length(trace)
        counts[length] = counts.get(length, 0) + 1

    print("\nTrace length distribution in playout:")
    for length in sorted(counts):
        print(f"  length {length:3d} : {counts[length]:5d} traces")
    print()

    return sorted(counts.keys())


def partition_by_length(simulated_log, min_length_threshold, max_length_threshold):
    """
    Split traces into those whose length falls within
    [min_length_threshold, max_length_threshold] (both inclusive) and those
    that do not.

    Pass None for either bound to leave that end open:
        min_length_threshold=None  →  no lower bound
        max_length_threshold=None  →  no upper bound

    Parameters
    ----------
    simulated_log         : list of Trace
    min_length_threshold  : int or None
    max_length_threshold  : int or None

    Returns
    -------
    within  : list of Trace  — traces whose length is inside the range
    outside : list of Trace  — all other traces
    """
    within  = []
    outside = []
    for trace in simulated_log:
        length    = get_trace_length(trace)
        too_short = (min_length_threshold is not None and length < min_length_threshold)
        too_long  = (max_length_threshold is not None and length > max_length_threshold)
        if too_short or too_long:
            outside.append(trace)
        else:
            within.append(trace)
    return within, outside


def resample_to_length_range(
    simulated_log,
    num_traces,
    min_length_threshold,
    max_length_threshold,
    length_range_rate,
):
    """
    Draw num_traces traces from simulated_log such that exactly
    round(num_traces * length_range_rate) of them have a trace length
    within [min_length_threshold, max_length_threshold].
    """
    if not (0.0 <= length_range_rate <= 1.0):
        raise ValueError(
            f"length_range_rate must be between 0.0 and 1.0, "
            f"got {length_range_rate}"
        )

    within, outside = partition_by_length(
        simulated_log, min_length_threshold, max_length_threshold
    )

    n_within  = round(num_traces * length_range_rate)
    n_outside = num_traces - n_within

    if len(within) == 0 and n_within > 0:
        raise ValueError(
            f"No traces found with length in "
            f"[{min_length_threshold}, {max_length_threshold}].\n"
            f"Call get_length_distribution() to see available lengths."
        )
    if len(outside) == 0 and n_outside > 0:
        raise ValueError(
            f"All traces have length in "
            f"[{min_length_threshold}, {max_length_threshold}] — "
            f"cannot sample outside-range traces. Lower length_range_rate."
        )

    sampled_within  = (
        random.choices(within,  k=n_within)  if n_within  > 0 else []
    )
    sampled_outside = (
        random.choices(outside, k=n_outside) if n_outside > 0 else []
    )

    combined = sampled_within + sampled_outside
    random.shuffle(combined)
    return combined


# ── PIPELINE: apply bias filters sequentially ─────────────────────────────────

def _apply_bias_pipeline(
    pool,
    num_traces,
    outcome_rate,
    activity_bias_activity,
    activity_target_mean_rate,
    variant_bias_target,
    variant_bias_rate,
    min_length_threshold,
    max_length_threshold,
    length_range_rate,
):
    """
    Apply each requested bias mechanism in sequence, in this fixed order:

        1. Outcome bias      (outcome_rate)
        2. Activity bias     (activity_bias_activity / activity_target_mean_rate)
        3. Variant bias      (variant_bias_target / variant_bias_rate)
        4. Case-length bias  (min/max_length_threshold / length_range_rate)

    Each active step re-samples from the pool that was produced by the
    previous step, so all four mechanisms compose freely.  Steps whose
    parameters are None are skipped entirely.

    The pool must be large enough to survive successive filtering rounds.
    simulate_log() generates a pool of max(num_traces * 4, 500) traces
    before calling this function, which is generally sufficient for two or
    three simultaneous biases.  Add more aggressive bias combinations may
    require increasing the multiplier in simulate_log().

    Parameters
    ----------
    pool       : list of Trace   — candidate traces from the playout
    num_traces : int             — desired output size at every step

    All other parameters mirror those of simulate_log() exactly.

    Returns
    -------
    list of Trace, length == num_traces, shuffled.
    """
    current = pool  # start with the full playout pool

    # ── Step 1: Outcome bias ──────────────────────────────────────────────
    if outcome_rate is not None:
        current = resample_to_outcome_rate(current, num_traces, outcome_rate)

    # ── Step 2: Activity bias ─────────────────────────────────────────────
    if activity_bias_activity is not None:
        if activity_target_mean_rate is None:
            raise ValueError(
                "activity_target_mean_rate must be set "
                "when activity_bias_activity is used. "
                "It now represents the desired mean occurrence count per trace, "
                "not a binary presence probability."
            )
        current = resample_to_activity_rate(
            current,
            num_traces,
            activity_bias_activity,
            activity_target_mean_rate,   # now interpreted as target_mean_rate
        )

    # ── Step 3: Variant bias ──────────────────────────────────────────────
    if variant_bias_target is not None:
        if variant_bias_rate is None:
            raise ValueError(
                "variant_bias_rate must be provided when variant_bias_target is set."
            )
        current = resample_to_variant_rate(
            current,
            num_traces,
            variant_bias_target,
            variant_bias_rate,
        )

    # ── Step 4: Case-length bias ──────────────────────────────────────────
    if length_range_rate is not None:
        current = resample_to_length_range(
            current,
            num_traces,
            min_length_threshold,
            max_length_threshold,
            length_range_rate,
        )

    # ── Fallback: no bias at all → uniform sample ─────────────────────────
    if (
        outcome_rate is None
        and activity_bias_activity is None
        and variant_bias_target is None
        and length_range_rate is None
    ):
        current = (
            random.sample(pool, num_traces)
            if len(pool) >= num_traces
            else random.choices(pool, k=num_traces)
        )

    return current


# ── SIMULATE LOG ─────────────────────────────────────────────────────────────

def simulate_log(
    tree,
    num_traces,
    demographic_value,
    outcome_rate=None,
    activity_bias_activity=None,
    activity_target_mean_rate=None,
    variant_bias_target=None,
    variant_bias_rate=None,
    min_length_threshold=None,
    max_length_threshold=None,
    length_range_rate=None,
    duration_multiplier=None,
    activity_durations=None,
    waiting_time_hours=24,
    start_date=None,
    resource_weights=None,
):
    """
    Simulate num_traces traces from the process tree and return a pm4py EventLog.

    All four structural bias mechanisms now compose freely — set any
    combination of them and each will be applied in sequence:

        1. outcome_rate
        2. activity_bias_activity / activity_target_mean_rate
        3. variant_bias_target / variant_bias_rate
        4. min/max_length_threshold / length_range_rate

    Each step re-samples from the output of the previous step, so the
    constraints stack.  The pipeline is implemented in _apply_bias_pipeline().

    Parameters
    ----------
    tree               : ProcessTree
    num_traces         : int
    demographic_value  : int (0 or 1)
        Written as a boolean case attribute (0 → False, 1 → True).
    outcome_rate       : float or None
        Fraction of traces ending with POSITIVE_OUTCOME_ACTIVITY.
    activity_bias_activity    : str or None
        Activity name to over-/underrepresent.
    activity_target_mean_rate : float or None
        Fraction of traces that should contain activity_bias_activity.
        Required when activity_bias_activity is set.
    variant_bias_target : tuple of str or None
        The exact activity sequence to over-/underrepresent.
        Use get_available_variants() to discover valid tuples from the playout.
    variant_bias_rate  : float or None
        Fraction of traces that should follow variant_bias_target.
        Required when variant_bias_target is set.
    min_length_threshold : int or None  (default None)
        Lower bound (inclusive) of the target trace-length range.
        Must be provided together with length_range_rate to take effect.
    max_length_threshold : int or None  (default None)
        Upper bound (inclusive) of the target trace-length range.
        Must be provided together with length_range_rate to take effect.
    length_range_rate : float or None  (default None)
        Fraction of returned traces whose length falls within
        [min_length_threshold, max_length_threshold].
        At least one of min/max_length_threshold must also be set.
    duration_multiplier : float or None  (default None)
        Scales every sampled duration and waiting time for this group.
        Independent of all structural bias parameters.
    activity_durations : dict or None
        Maps activity name → mean duration in hours (before any multiplier).
        Defaults to built-in hiring-process values if None.
    waiting_time_hours : float
        Mean waiting time between consecutive activities in hours.
    start_date         : datetime or None
        Earliest possible case start.  Defaults to 2023-01-01 08:00.
    """

    # ── Validation ────────────────────────────────────────────────────────
    if outcome_rate is not None and not (0.0 <= outcome_rate <= 1.0):
        raise ValueError("outcome_rate must be between 0.0 and 1.0")

    # Remove this block entirely, or replace with:
    if activity_target_mean_rate is not None and activity_target_mean_rate < 0:
        raise ValueError("activity_target_mean_rate (target mean rate) must be >= 0")

    if variant_bias_target is not None and variant_bias_rate is None:
        raise ValueError(
            "variant_bias_rate must be provided when variant_bias_target is set."
        )
    if variant_bias_rate is not None and variant_bias_target is None:
        raise ValueError(
            "variant_bias_target must be provided when variant_bias_rate is set."
        )
    if variant_bias_rate is not None and not (0.0 <= variant_bias_rate <= 1.0):
        raise ValueError("variant_bias_rate must be between 0.0 and 1.0")

    if length_range_rate is not None and not (0.0 <= length_range_rate <= 1.0):
        raise ValueError("length_range_rate must be between 0.0 and 1.0")

    if length_range_rate is not None and (
        min_length_threshold is None and max_length_threshold is None
    ):
        raise ValueError(
            "At least one of min_length_threshold or max_length_threshold "
            "must be provided when length_range_rate is set."
        )

    if (
        min_length_threshold is not None or max_length_threshold is not None
    ) and length_range_rate is None:
        raise ValueError(
            "length_range_rate must be provided when "
            "min_length_threshold or max_length_threshold is set."
        )

    if duration_multiplier is not None and duration_multiplier <= 0.0:
        raise ValueError(
            f"duration_multiplier must be > 0 when provided, "
            f"got {duration_multiplier}"
        )

    if start_date is None:
        start_date = datetime(2023, 1, 1, 8, 0, 0)

    # ── Default durations (mean hours, before any multiplier) ─────────────
    DEFAULT_DURATIONS = {
        # Shared
        "Receive Application":                  1,
        "Reject Application":                   2,

        # Hiring process
        "Screen CV":                            8,
        "Request CV Revision":                  8,
        "Conduct Phone Interview":             24,
        "Conduct Technical Assessment":        48,
        "Conduct Hiring Manager Interview":    24,
        "Perform Background Check":            72,
        "Perform Reference Check":             48,
        "Extend Offer":                         8,
        "Receive Offer Acceptance":             4,
        "Receive Offer Rejection":              4,

        # Loan process
        "Verify Documents":                    12,
        "Request Document Resubmission":       24,
        "Assess Credit":                       24,
        "Evaluate Risk":                       48,
        "Check Collateral":                    72,
        "Verify Employment":                   24,
        "Approve Loan":                         8,
        "Record Loan Agreement Signature":      4,
        "Disburse Funds":                      12,
        "Receive Loan Offer Decline":           4,
    }
    durations = (
        activity_durations if activity_durations is not None else DEFAULT_DURATIONS
    )

    # ── Apply duration multiplier only when explicitly provided ───────────
    if duration_multiplier is not None:
        effective_durations     = {k: v * duration_multiplier for k, v in durations.items()}
        effective_waiting_hours = waiting_time_hours * duration_multiplier
    else:
        effective_durations     = durations
        effective_waiting_hours = waiting_time_hours

    # ── Extensive playout ─────────────────────────────────────────────────
    # The pool is intentionally large so that successive bias filters have
    # enough diversity to work with.  Each active filter re-samples to
    # num_traces, so the pool only needs to survive the first filter.
    playout_size = max(num_traces * 4, 500)

    # ── Build pool by sampling with replacement from all valid paths ───────
    # EXTENSIVE playout enumerates every unique execution path exactly once.
    # We then sample from those paths with replacement to reach the desired
    # pool size, giving the bias filters enough diversity to work with.
    all_paths = list(tree_playout.apply(
        tree,
        variant=tree_playout.Variants.EXTENSIVE,
        parameters={"max_trace_length": 20},
    ))

    if len(all_paths) == 0:
        raise ValueError("Process tree playout produced no valid traces.")

    pool = random.choices(all_paths, k=playout_size)


    # ── Apply bias pipeline (all mechanisms compose freely) ───────────────
    selected_traces = _apply_bias_pipeline(
        pool=pool,
        num_traces=num_traces,
        outcome_rate=outcome_rate,
        activity_bias_activity=activity_bias_activity,
        activity_target_mean_rate=activity_target_mean_rate,
        variant_bias_target=variant_bias_target,
        variant_bias_rate=variant_bias_rate,
        min_length_threshold=min_length_threshold,
        max_length_threshold=max_length_threshold,
        length_range_rate=length_range_rate,
    )

    # ── Build EventLog with timestamps and case attributes ─────────────────
    output_log = EventLog()

    for i, trace in enumerate(selected_traces):
        new_trace = Trace()
        new_trace.attributes["concept:name"] = f"case_temp_{i}"
        new_trace.attributes[DEMOGRAPHIC_ATTRIBUTE]  = (demographic_value == 1)

        current_time = start_date + timedelta(days=random.randint(0, 90))

        for event in trace:
            activity = event["concept:name"]

            duration_hours = random.expovariate(
                1.0 / effective_durations.get(activity, 8)
            )
            wait_hours = random.expovariate(
                1.0 / effective_waiting_hours
            )

            current_time  += timedelta(hours=wait_hours)
            complete_time  = current_time + timedelta(hours=duration_hours)

            new_event = Event()
            new_event["concept:name"]   = activity
            new_event["time:timestamp"] = current_time
            new_event["org:resource"]   = (
                random.choices(RESOURCE_POOL, weights=resource_weights, k=1)[0]
                if resource_weights is not None
                else random.choice(RESOURCE_POOL)
            )

            new_trace.append(new_event)
            current_time = complete_time

        output_log.append(new_trace)

    return output_log


# ── SUMMARY HELPERS ───────────────────────────────────────────────────────────

def outcome_summary(log, label):
    total    = len(log)
    positive = sum(1 for t in log if is_positive(t))
    print(
        f"  {label}: {positive}/{total} positive outcomes "
        f"(rate = {positive / total:.2f})"
    )


def activity_summary(log, label, activity):
    total = len(log)
    total_occurrences = sum(
        count_activity_occurrences(t, activity) for t in log
    )
    mean_rate = total_occurrences / total if total > 0 else 0.0
    print(
        f"  {label}: mean occurrences of '{activity}' per case = {mean_rate:.3f} "
        f"(total={total_occurrences} across {total} traces)"
    )


def variant_summary(log, label, target_variant):
    total    = len(log)
    matching = sum(1 for t in log if get_variant(t) == target_variant)
    print(
        f"  {label}: {matching}/{total} traces follow target variant "
        f"(rate = {matching / total:.2f})"
    )


def duration_summary(log, label):
    """
    Print the mean case duration (first-to-last event timestamp) in hours.
    Requires that traces have at least two events with time:timestamp set.
    """
    durations_hours = []
    for trace in log:
        events_with_ts = [e for e in trace if "time:timestamp" in e]
        if len(events_with_ts) >= 2:
            delta = (
                events_with_ts[-1]["time:timestamp"]
                - events_with_ts[0]["time:timestamp"]
            )
            durations_hours.append(delta.total_seconds() / 3600.0)

    if len(durations_hours) == 0:
        print(f"  {label}: no duration data available")
        return

    mean_h = sum(durations_hours) / len(durations_hours)
    print(
        f"  {label}: mean case duration = {mean_h:.1f} h "
        f"over {len(durations_hours)} traces"
    )


def case_length_summary(log, label):
    """
    Print the mean, min, and max case length (number of events per trace).
    """
    lengths = [len(trace) for trace in log]
    if len(lengths) == 0:
        print(f"  {label}: no traces available")
        return
    mean_l = sum(lengths) / len(lengths)
    print(
        f"  {label}: mean case length = {mean_l:.2f} events "
        f"(min={min(lengths)}, max={max(lengths)}) "
        f"over {len(lengths)} traces"
    )


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    os.makedirs("output/hiring", exist_ok=True)

    tree = build_hiring_tree()

    print(f"Demographic attribute : '{DEMOGRAPHIC_ATTRIBUTE}'")
    print(f"Positive outcome      : '{POSITIVE_OUTCOME_ACTIVITY}'")

    # ── Discover available variants and length distribution ───────────────
    _discovery_playout = tree_playout.apply(
        tree,
        variant=tree_playout.Variants.EXTENSIVE,
        parameters={"max_trace_length": 20, "num_traces": 2000},
    )
    available = get_available_variants(_discovery_playout)
    get_length_distribution(_discovery_playout)

    TARGET_VARIANT = (
        "Receive Application",
        "Screen CV",
        "Reject Application",
    )

    # ── Example: ALL FOUR BIASES COMBINED ────────────────────────────────
    #
    # S1 (protected=True):
    #   - outcome_rate=0.05          → only 5 % receive an offer  (outcome bias)
    #   - activity_bias_activity     → 80 % of traces are rejected at CV stage
    #                                   (activity bias)
    #   - variant_bias_target        → 70 % follow the early-rejection variant
    #                                   (variant bias)
    #   - max_length_threshold=4,    → 90 % are short traces
    #     length_range_rate=0.90       (case-length bias)
    #   - duration_multiplier=0.5    → cases resolve ~2x faster  (duration bias)
    #
    # S2 (protected=False):
    #   - outcome_rate=0.40          → 40 % receive an offer
    #   - activity_bias_activity     → 80 % of traces reach Technical Assessment
    #   - variant_bias_target        → only 10 % follow the early-rejection variant
    #   - min_length_threshold=8,    → 90 % are long traces
    #     length_range_rate=0.90
    #   - duration_multiplier=2.0    → cases take ~2x longer
    #
    # Because _apply_bias_pipeline() applies each step sequentially, the
    # constraints stack.  Conflicting constraints (e.g. outcome_rate=0.40
    # combined with max_length_threshold=4) will reduce the effective pool
    # available to later filters; raise the playout_size multiplier in
    # simulate_log() if you encounter "no traces found" errors.

    activity_bias_activity_s1 = "Request CV Revision"
    activity_bias_activity_s2 = "Request CV Revision"
    # S1: target mean rate of 0.2 for Technical Assessment
    # (i.e. the activity appears in roughly 1 in 5 traces on average)
    log_s1 = simulate_log(
        tree,
        num_traces=750,
        demographic_value=1
    )

    log_s2 = simulate_log(
        tree,
        num_traces=250,
        demographic_value=0
    )

    # ── Merge ─────────────────────────────────────────────────────────────
    all_traces = list(log_s1) + list(log_s2)
    random.shuffle(all_traces)

    merged = EventLog()
    for i, trace in enumerate(all_traces):
        trace.attributes["concept:name"] = f"case_{i}"
        merged.append(trace)

# ── Statistics ────────────────────────────────────────────────────────
    s1_label = f"S1 (protected={log_s1[0].attributes[DEMOGRAPHIC_ATTRIBUTE]})"
    s2_label = f"S2 (protected={log_s2[0].attributes[DEMOGRAPHIC_ATTRIBUTE]})"

    print(f"\nMerged log: {len(merged)} traces total\n")

    print("Outcome bias:")
    outcome_summary(log_s1, s1_label)
    outcome_summary(log_s2, s2_label)

    if activity_bias_activity_s1 or activity_bias_activity_s2:
        activity = activity_bias_activity_s1 or activity_bias_activity_s2
        print(f"\nActivity bias ({activity}):")
        activity_summary(log_s1, s1_label, activity)
        activity_summary(log_s2, s2_label, activity)

    if TARGET_VARIANT:
        variant_label = " → ".join(TARGET_VARIANT)
        print(f"\nVariant bias ({variant_label}):")
        variant_summary(log_s1, s1_label, TARGET_VARIANT)
        variant_summary(log_s2, s2_label, TARGET_VARIANT)

    print("\nCase-length bias:")
    case_length_summary(log_s1, s1_label)
    case_length_summary(log_s2, s2_label)

    print("\nDuration bias:")
    duration_summary(log_s1, s1_label)
    duration_summary(log_s2, s2_label)

    # ── Export ────────────────────────────────────────────────────────────
    #xes_exporter.apply(log_s1,  "output/hiring/hiring_s1.xes")
    #xes_exporter.apply(log_s2,  "output/hiring/hiring_s2.xes")
    xes_exporter.apply(merged,  "output/hiring/hiring_representation.xes")

    print("\nDone. Files written to output/hiring/")
