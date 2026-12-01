import pm4py
import pandas as pd
import os
import math

def detect_outcome_bias(log, bias_attribute, positive_outcome_activity, threshold):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Extract one row per case (to avoid duplication from multiple events)
    case_df = df.drop_duplicates('case:concept:name')

    # Check if attribute exists
    if bias_attribute not in case_df.columns:
        raise ValueError(f"Column '{bias_attribute}' not found in case attributes. Check log structure.")

    # Determine outcome: last activity per case == positive_outcome_activity
    last_activities = df.groupby('case:concept:name')['concept:name'].last().reset_index()
    last_activities['outcome'] = last_activities['concept:name'] == positive_outcome_activity

    # Merge outcome back to case_df
    case_df = case_df.merge(last_activities[['case:concept:name', 'outcome']], on='case:concept:name')

    # Count cases and positive outcomes for each group
    group1_cases    = len(case_df[case_df[bias_attribute]])
    group1_positive = len(case_df[(case_df[bias_attribute]) & (case_df['outcome'])])

    group2_cases    = len(case_df[~case_df[bias_attribute]])
    group2_positive = len(case_df[(~case_df[bias_attribute]) & (case_df['outcome'])])

    # Calculate acceptance ratios
    acceptance_ratio_group1 = group1_positive / group1_cases if group1_cases > 0 else 0
    acceptance_ratio_group2 = group2_positive / group2_cases if group2_cases > 0 else 0

    # Calculate ratio of outcome difference
    higher_ratio = max(acceptance_ratio_group1, acceptance_ratio_group2)
    lower_ratio  = min(acceptance_ratio_group1, acceptance_ratio_group2)
    total_ratio  = lower_ratio / higher_ratio if higher_ratio > 0 else 1.0

    # Detect bias if ratio of outcome difference falls below threshold
    is_bias_detected = total_ratio < threshold

    # Determine which group has the lower rate
    if acceptance_ratio_group1 < acceptance_ratio_group2:
        lower_group = "Group 1 (True)"
    elif acceptance_ratio_group1 > acceptance_ratio_group2:
        lower_group = "Group 2 (False)"
    else:
        lower_group = "Both groups (equal rates)"

    # Print summary to console
    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed: {bias_attribute}")
    print(f"Positive Outcome Activity: {positive_outcome_activity}")
    print(f"Group 1 (True): {group1_cases} cases, {group1_positive} positive ({acceptance_ratio_group1:.1%})")
    print(f"Group 2 (False): {group2_cases} cases, {group2_positive} positive ({acceptance_ratio_group2:.1%})")
    print(f"Ratio of Outcome Difference (lower/higher): {total_ratio:.1%}")
    print(f"Lower rate in: {lower_group}")
    print(f"Threshold: <{threshold:.0%}")
    print(f"→ {'Bias detected' if is_bias_detected else 'No bias'}")

    return is_bias_detected, total_ratio, lower_group


# Specify path to the event log
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_outcome_sampled.xes"

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"  # e.g. "case:protected"

# Specify the activity indicating positive outcome
positive_outcome_activity = "Receive Offer Acceptance"#"Disburse Funds"  # Adjust for each log

# Outcome bias threshold (θ₄)
threshold = 0.8

# Run detection
is_bias_detected, total_ratio, lower_group = detect_outcome_bias(log, bias_attribute, positive_outcome_activity, threshold)
