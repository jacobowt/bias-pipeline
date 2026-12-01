import pm4py
import pandas as pd
from collections import defaultdict
import os


def categorize_process_variants(log):
    process_variants = defaultdict(list)
    df = pm4py.convert_to_dataframe(log)
    grouped_cases = df.groupby('case:concept:name')
    for case, activities in grouped_cases:
        ordered_activities = activities.sort_values('time:timestamp')
        activity_sequence = tuple(
            activity['concept:name']
            for _, activity in ordered_activities.iterrows()
        )
        process_variants[activity_sequence].append(case)
    return process_variants


def detect_variant_demographic_bias(log, bias_attribute, min_cases_per_variant, threshold_ratio):
    # Convert to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Get one row per case with the bias attribute
    case_df = df.drop_duplicates('case:concept:name')[['case:concept:name', bias_attribute]].copy()

    if bias_attribute not in case_df.columns:
        raise ValueError(f"Bias attribute '{bias_attribute}' not found in case attributes.")

    # Compute overall group sizes for normalization
    total_true  = (case_df[bias_attribute] == True).sum()
    total_false = (case_df[bias_attribute] == False).sum()
    total_cases = total_true + total_false

    if total_true == 0 or total_false == 0:
        raise ValueError("One of the demographic groups has no cases. Cannot compute variant bias.")

    # Overall proportion of each group in the full log
    overall_true_ratio  = total_true  / total_cases
    overall_false_ratio = total_false / total_cases

    # Categorize into process variants
    variants = categorize_process_variants(log)

    print(f"\n=== Bias Detection ===")
    print(f"Analyzing attribute: {bias_attribute}")
    print(f"Threshold ratio deviation: ±{threshold_ratio:.0%} (i.e., 50% ± {threshold_ratio:.0%})")
    print(f"Minimum cases per variant: {min_cases_per_variant}")
    print(f"Total variants found: {len(variants)}")
    print(f"Overall group proportions: "
          f"{bias_attribute}=True: {overall_true_ratio:.1%}, "
          f"{bias_attribute}=False: {overall_false_ratio:.1%}\n")

    biased_variants = []

    for seq_tuple, case_list in variants.items():
        n_cases = len(case_list)

        # Skip very small variants
        if n_cases < min_cases_per_variant:
            continue

        # Count how many cases in this variant belong to each group
        variant_cases = pd.DataFrame({'case:concept:name': case_list})
        merged = variant_cases.merge(case_df, on='case:concept:name')

        true_count  = (merged[bias_attribute] == True).sum()
        false_count = (merged[bias_attribute] == False).sum()

        # Within-variant proportion of each group
        true_ratio_in_variant  = true_count  / n_cases
        false_ratio_in_variant = false_count / n_cases

        # Deviation of within-variant group proportion from overall log proportion. A variant is biased if either group is over- or underrepresented by more than threshold_ratio relative to its overall share in the log.
        deviation_true  = abs(true_ratio_in_variant  - overall_true_ratio)
        deviation_false = abs(false_ratio_in_variant - overall_false_ratio)

        max_deviation = max(deviation_true, deviation_false)
        is_biased = max_deviation > threshold_ratio

        if is_biased:
            # Determine which group is dominant relative to its expected share
            if (true_ratio_in_variant - overall_true_ratio) > 0:
                dominant_group = f"{bias_attribute}=True"
                dominant_ratio = true_ratio_in_variant
                dominant_count = true_count
            else:
                dominant_group = f"{bias_attribute}=False"
                dominant_ratio = false_ratio_in_variant
                dominant_count = false_count

            biased_variants.append({
                'Variant Sequence': ' -> '.join(seq_tuple),
                'Total Cases': n_cases,
                f'{bias_attribute}_True': true_count,
                f'{bias_attribute}_False': false_count,
                'Dominant Group': dominant_group,
                'Dominant Group Ratio in Variant': round(dominant_ratio, 3),
                'Expected Ratio': round(
                    overall_true_ratio if dominant_group == f"{bias_attribute}=True"
                    else overall_false_ratio, 3
                ),
                'Deviation': round(max_deviation, 3),
                'Bias Detected': True
            })

            print(f"Bias → {dominant_ratio:.1%} for group {dominant_group} "
                  f"({dominant_count}/{n_cases}) | Variant: {' -> '.join(seq_tuple)}")

    # Summary
    analyzed_count = len([v for v in variants.values() if len(v) >= min_cases_per_variant])
    bias_detected = len(biased_variants) > 0

    print(f"\n→ {'Bias detected' if bias_detected else 'No bias'}: "
          f"{len(biased_variants)} biased variant{'s' if len(biased_variants) != 1 else ''} "
          f"out of {analyzed_count} analyzed variants.")

    return bias_detected, biased_variants


if __name__ == "__main__":
    # Specify path to the event log
    log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_variant_sampled.xes"
    log = pm4py.read_xes(log_path)

    # Choose attribute (boolean case attribute)
    bias_attr = "case:protected"

    # Minimum support threshold (δ₇)
    min_cases = 10    # ignore variants with fewer than 10 cases
    # Variant bias threshold (θ₇)
    threshold  = 0.25  # flag if within-variant group proportion deviates from overall group proportion by more than this

    # Run detection
    bias_detected, biased_variants = detect_variant_demographic_bias(
        log=log,
        bias_attribute=bias_attr,
        min_cases_per_variant=min_cases,
        threshold_ratio=threshold,
    )
