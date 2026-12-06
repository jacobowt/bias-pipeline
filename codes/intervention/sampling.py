import pm4py
import pandas as pd
import math
import random
import os
from typing import Optional


def apply_sampling(
    log,
    bias_attribute: str,
    scale: float = 1.0,
    output_xes_path: Optional[str] = None,
    # Optional bias mitigation parameters
    target_activity: Optional[str] = None,
    case_length_flag: bool = False,
    duration_flag: bool = False,
    positive_outcome: Optional[str] = None,
    target_resource: Optional[str] = None,
    target_variant: Optional[tuple] = None,
    tolerance: float = 0.1,
    # Optional oversampling parameter
    min_group_size: Optional[int] = None,
):
    """
    Sample cases from an event log to mitigate one or more bias types.

    Parameters
    ----------
    log               : pm4py event log
    bias_attribute    : binary case attribute used to split groups (boolean)
    scale             : fraction of the smaller qualifying group to sample (0 < scale <= 1)
    output_xes_path   : if provided, write the sampled log to this XES file
    target_activity   : if set, equalise mean occurrence rate of this activity across groups
    case_length_flag  : if True, equalise mean case length (event count) across groups
    duration_flag     : if True, equalise mean case duration (seconds) across groups
    positive_outcome  : if set, equalise positive outcome rate of this activity across groups
    target_resource   : if set, equalise mean per-event occurrence rate of this resource
    target_variant    : if set (as a tuple of activity names), equalise the proportion of
                        cases following this variant across groups
    tolerance         : fractional tolerance used when iteratively trimming cases to match
                        means across groups (default 0.1 = 10%)
    min_group_size    : if set, oversample (with replacement) any group that has fewer than
                        this many cases after trimming, duplicating cases until the group
                        reaches min_group_size. Both groups are then sampled at
                        min_group_size * scale cases. If None, oversampling is skipped and
                        the behaviour is identical to the previous undersampling-only version.
    """

    if not (0 < scale <= 1):
        raise ValueError("Scale must be > 0 and <= 1.")

    if min_group_size is not None and min_group_size < 1:
        raise ValueError("min_group_size must be a positive integer or None.")

    # ------------------------------------------------------------------
    # 1. Build per-case summary DataFrame
    # ------------------------------------------------------------------
    df = pm4py.convert_to_dataframe(log)

    if bias_attribute not in df.columns:
        raise ValueError(f"Attribute '{bias_attribute}' not found.")

    # One row per case: bias attribute value
    case_attr = (
        df.drop_duplicates("case:concept:name")[["case:concept:name", bias_attribute]]
        .copy()
        .set_index("case:concept:name")
    )

    # Case length (event count)
    case_length = df.groupby("case:concept:name").size().rename("case_length")

    # Case duration (seconds from first to last event)
    case_duration = (
        df.groupby("case:concept:name")["time:timestamp"]
        .agg(lambda x: (x.max() - x.min()).total_seconds())
        .rename("case_duration")
    )

    # Activity occurrence count per case
    if target_activity is not None:
        activity_count = (
            df[df["concept:name"] == target_activity]
            .groupby("case:concept:name")
            .size()
            .rename("activity_count")
        )
    else:
        activity_count = pd.Series(dtype=float, name="activity_count")

    # Positive outcome flag per case (1 if last activity == positive_outcome)
    if positive_outcome is not None:
        last_activity = (
            df.sort_values("time:timestamp")
            .groupby("case:concept:name")["concept:name"]
            .last()
            .rename("last_activity")
        )
        outcome_flag = (last_activity == positive_outcome).astype(int).rename("outcome_flag")
    else:
        outcome_flag = pd.Series(dtype=float, name="outcome_flag")

    # Resource occurrence rate per case (occurrences / total events in case)
    if target_resource is not None:
        resource_count = (
            df[df["org:resource"] == target_resource]
            .groupby("case:concept:name")
            .size()
            .rename("resource_count")
        )
        resource_rate = (resource_count / case_length).fillna(0).rename("resource_rate")
    else:
        resource_rate = pd.Series(dtype=float, name="resource_rate")

    # Variant membership flag per case
    if target_variant is not None:
        variant_sequences = (
            df.sort_values("time:timestamp")
            .groupby("case:concept:name")["concept:name"]
            .apply(tuple)
            .rename("variant")
        )
        variant_flag = (variant_sequences == target_variant).astype(int).rename("variant_flag")
    else:
        variant_flag = pd.Series(dtype=float, name="variant_flag")

    # Combine all per-case features
    case_summary = (
        case_attr
        .join(case_length)
        .join(case_duration)
        .join(activity_count)
        .join(outcome_flag)
        .join(resource_rate)
        .join(variant_flag)
    )
    case_summary["activity_count"] = case_summary.get("activity_count", 0).fillna(0)
    case_summary["resource_rate"]  = case_summary.get("resource_rate",  0).fillna(0)
    case_summary["variant_flag"]   = case_summary.get("variant_flag",   0).fillna(0)
    case_summary["outcome_flag"]   = case_summary.get("outcome_flag",   0).fillna(0)

    # ------------------------------------------------------------------
    # 2. Split into groups
    # ------------------------------------------------------------------
    s1_df = case_summary[case_summary[bias_attribute] == True].copy()
    s2_df = case_summary[case_summary[bias_attribute] == False].copy()

    if s1_df.empty or s2_df.empty:
        raise ValueError("One of the demographic groups has no cases.")

    # ------------------------------------------------------------------
    # 3. Iteratively trim each group toward the shared target mean
    # ------------------------------------------------------------------
    def trim_to_match(s1: pd.DataFrame, s2: pd.DataFrame, column: str) -> tuple:
        """
        Iteratively remove the most extreme case from whichever group has
        the more deviant mean on `column` until both group means are within
        `tolerance` of their shared midpoint, or a group is exhausted.
        """
        s1, s2 = s1.copy(), s2.copy()
        for _ in range(max(len(s1), len(s2))):
            if s1.empty or s2.empty:
                break
            m1 = s1[column].mean()
            m2 = s2[column].mean()
            target_mean = (m1 + m2) / 2.0
            if target_mean == 0:
                break
            if abs(m1 - m2) / (abs(target_mean) + 1e-9) <= tolerance:
                break
            if m1 > m2:
                drop_idx = s1[column].idxmax()
                s1 = s1.drop(index=drop_idx)
            else:
                drop_idx = s2[column].idxmax()
                s2 = s2.drop(index=drop_idx)
        return s1, s2

    active_criteria = []

    if target_activity is not None:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "activity_count")
        active_criteria.append(f"activity occurrence rate of '{target_activity}'")

    if case_length_flag:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "case_length")
        active_criteria.append("case length")

    if duration_flag:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "case_duration")
        active_criteria.append("case duration")

    if positive_outcome is not None:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "outcome_flag")
        active_criteria.append(f"positive outcome rate ('{positive_outcome}')")

    if target_resource is not None:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "resource_rate")
        active_criteria.append(f"resource occurrence rate of '{target_resource}'")

    if target_variant is not None:
        s1_df, s2_df = trim_to_match(s1_df, s2_df, "variant_flag")
        active_criteria.append(f"variant occurrence rate of '{' -> '.join(target_variant)}'")

    # ------------------------------------------------------------------
    # 4. Optional oversampling step
    #    If min_group_size is set and a group has fewer cases than
    #    min_group_size after trimming, duplicate cases (with replacement)
    #    until the group reaches min_group_size.
    # ------------------------------------------------------------------
    s1_oversampled = False
    s2_oversampled = False

    if min_group_size is not None:

        def oversample_to_min(group_df: pd.DataFrame, target_size: int) -> pd.DataFrame:
            """
            Duplicate rows (with replacement) until group_df has target_size rows.
            Original rows are kept; only the deficit is filled by random draws.
            """
            current_size = len(group_df)
            if current_size >= target_size:
                return group_df
            deficit = target_size - current_size
            extra = group_df.sample(n=deficit, replace=True, random_state=None)
            # Give duplicated rows unique synthetic index values so they can be
            # tracked separately during sampling; the original case IDs are
            # preserved in the 'case:concept:name' column of the event DataFrame.
            extra.index = [f"{idx}_dup{i}" for i, idx in enumerate(extra.index)]
            return pd.concat([group_df, extra])

        if len(s1_df) < min_group_size:
            print(f"  Oversampling S1: {len(s1_df)} → {min_group_size} cases")
            s1_df = oversample_to_min(s1_df, min_group_size)
            s1_oversampled = True

        if len(s2_df) < min_group_size:
            print(f"  Oversampling S2: {len(s2_df)} → {min_group_size} cases")
            s2_df = oversample_to_min(s2_df, min_group_size)
            s2_oversampled = True


        # If oversampling was applied to either group, the effective pool
        # size is min_group_size for that group. Otherwise use the actual
        # pool size. Take the minimum across both groups as before.
        n_available = min(
            min_group_size if s1_oversampled else len(s1_df),
            min_group_size if s2_oversampled else len(s2_df),
        )
    else:
        n_available = min(len(s1_df), len(s2_df))


    n_sample = math.floor(n_available * scale)

    if n_sample == 0:
        raise ValueError(
            "No cases remain after applying the mitigation criteria at the given scale. "
            "Consider relaxing the tolerance, increasing min_group_size, or reducing scale."
        )

    # ------------------------------------------------------------------
    # 5. Draw equal-sized random samples from the (possibly oversampled)
    #    trimmed pools.
    #    For oversampled groups we sample with replacement (since the pool
    #    itself already contains duplicates); for pure undersampling we
    #    sample without replacement as before.
    # ------------------------------------------------------------------
    s1_sample_idx = random.choices(list(s1_df.index), k=n_sample) \
        if s1_oversampled else random.sample(list(s1_df.index), n_sample)
    s2_sample_idx = random.choices(list(s2_df.index), k=n_sample) \
        if s2_oversampled else random.sample(list(s2_df.index), n_sample)

    # Resolve synthetic oversampling indices back to real case IDs
    # (strip the "_dupN" suffix that was added during oversampling)
    def resolve_case_id(idx):
        return idx.split("_dup")[0] if "_dup" in str(idx) else idx

    s1_case_ids = [resolve_case_id(idx) for idx in s1_sample_idx]
    s2_case_ids = [resolve_case_id(idx) for idx in s2_sample_idx]

    sampled_cases = s1_case_ids + s2_case_ids
    random.shuffle(sampled_cases)

    # ------------------------------------------------------------------
    # 6. Filter original event log to sampled cases
    #    When a case appears multiple times (due to oversampling), include
    #    its events multiple times in the output log with a new unique
    #    case ID for each duplicate so the log remains well-formed.
    # ------------------------------------------------------------------
    from collections import Counter
    case_counts = Counter(sampled_cases)

    rows = []
    for case_id, count in case_counts.items():
        case_events = df[df["case:concept:name"] == case_id].copy()
        for copy_idx in range(count):
            case_copy = case_events.copy()
            if copy_idx > 0:
                # Rename duplicate copies to unique case IDs
                case_copy["case:concept:name"] = f"{case_id}_os{copy_idx}"
            rows.append(case_copy)

    sampled_df = pd.concat(rows).sort_values(
        ["case:concept:name", "time:timestamp"]
    ).reset_index(drop=True)

    sampled_log = pm4py.convert_to_event_log(sampled_df)

    # ------------------------------------------------------------------
    # 7. Summary
    # ------------------------------------------------------------------
    print("\n=== Sampling Applied ===")
    print(f"Bias attribute       : {bias_attribute}")
    print(f"Scale                : {scale:.2f}")
    print(f"Tolerance            : {tolerance:.0%}")
    print(f"Min group size       : {min_group_size if min_group_size is not None else 'N/A (no oversampling)'}")
    print(f"Active criteria      : {', '.join(active_criteria) if active_criteria else 'representation only'}")
    print(f"S1 pool after trim   : {len(s1_df)} cases  →  sampled {n_sample}"
          f"{'  [oversampled]' if s1_oversampled else ''}")
    print(f"S2 pool after trim   : {len(s2_df)} cases  →  sampled {n_sample}"
          f"{'  [oversampled]' if s2_oversampled else ''}")
    print(f"Total sampled cases  : {len(sampled_cases)}")

    # Per-criterion achieved means for verification (use original indices)
    s1_summary_sample = case_summary.loc[
        [resolve_case_id(i) for i in s1_sample_idx]
    ]
    s2_summary_sample = case_summary.loc[
        [resolve_case_id(i) for i in s2_sample_idx]
    ]

    if target_activity is not None:
        print(f"  Activity '{target_activity}' mean  —  "
              f"S1: {s1_summary_sample['activity_count'].mean():.3f} | "
              f"S2: {s2_summary_sample['activity_count'].mean():.3f}")
    if case_length_flag:
        print(f"  Case length mean             —  "
              f"S1: {s1_summary_sample['case_length'].mean():.2f} | "
              f"S2: {s2_summary_sample['case_length'].mean():.2f}")
    if duration_flag:
        print(f"  Case duration mean (s)       —  "
              f"S1: {s1_summary_sample['case_duration'].mean():.1f} | "
              f"S2: {s2_summary_sample['case_duration'].mean():.1f}")
    if positive_outcome is not None:
        print(f"  Positive outcome rate        —  "
              f"S1: {s1_summary_sample['outcome_flag'].mean():.3f} | "
              f"S2: {s2_summary_sample['outcome_flag'].mean():.3f}")
    if target_resource is not None:
        print(f"  Resource '{target_resource}' rate  —  "
              f"S1: {s1_summary_sample['resource_rate'].mean():.3f} | "
              f"S2: {s2_summary_sample['resource_rate'].mean():.3f}")
    if target_variant is not None:
        print(f"  Variant rate                 —  "
              f"S1: {s1_summary_sample['variant_flag'].mean():.3f} | "
              f"S2: {s2_summary_sample['variant_flag'].mean():.3f}")

    if output_xes_path:
        pm4py.write_xes(sampled_log, output_xes_path)
        print(f"\nSampled log saved to: {output_xes_path}")

    return sampled_log



if __name__ == "__main__":
    log_path = (
        "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\hiring_combined.xes"
    )
    log = pm4py.read_xes(log_path)

    output_xes_path = (
        "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\combination_duration_sampled_new.xes"
    )

    sampled_log = apply_sampling(
        log=log,
        bias_attribute="case:protected",
        scale=1.0,
        output_xes_path=output_xes_path,
        # Activate whichever criteria are needed; set unused ones to None / False
        target_activity=None,
        case_length_flag=True,
        duration_flag=True,
        positive_outcome="Receive Offer Acceptance",
        target_resource="Officer A",
        target_variant=("Receive Application", "Screen CV", "Reject Application"),
        tolerance=0.1,
        min_group_size=100,
    )