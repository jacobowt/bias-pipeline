import pm4py
import pandas as pd

def detect_case_length_bias(log, bias_attribute, threshold):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Check if attribute exists
    if bias_attribute not in df.columns:
        raise ValueError(f"Column '{bias_attribute}' not found in case attributes. Check log structure.")

    # Count number of events per case
    case_lengths = df.groupby('case:concept:name').size().reset_index(name='length')

    # Merge bias attribute onto case-level frame (one row per case)
    case_attr = df.drop_duplicates('case:concept:name')[['case:concept:name', bias_attribute]]
    case_lengths = case_lengths.merge(case_attr, on='case:concept:name')

    # Split into groups
    group1 = case_lengths[case_lengths[bias_attribute] == True]
    group2 = case_lengths[case_lengths[bias_attribute] == False]

    n1, n2 = len(group1), len(group2)

    if n1 == 0 or n2 == 0:
        raise ValueError("One of the demographic groups has no cases. Cannot compute case length bias.")

    lambda1 = group1['length'].mean()  # mean case length for Group 1
    lambda2 = group2['length'].mean()  # mean case length for Group 2

    higher = max(lambda1, lambda2)
    lower  = min(lambda1, lambda2)
    ratio  = lower / higher if higher > 0 else 1.0

    bias_detected = ratio < threshold

    if lambda1 > lambda2:
        longer_group = "Group 1 (True)"
    elif lambda2 > lambda1:
        longer_group = "Group 2 (False)"
    else:
        longer_group = "Both groups (equal lengths)"

    # Print summary to console
    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed:    {bias_attribute}")
    print(f"Group 1 (True):  {n1} cases, mean case length = {lambda1:.2f} events")
    print(f"Group 2 (False): {n2} cases, mean case length = {lambda2:.2f} events")
    print(f"More events on average: {longer_group}")
    print(f"Ratio (lower/higher):   {ratio:.1%}")
    print(f"Threshold: <{threshold:.0%}")
    print(f"→ {'Bias detected' if bias_detected else 'No bias'}")

    return bias_detected, ratio, longer_group, lambda1, lambda2


# Specify path to the event log
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_case_length_sampled.xes"

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"  # e.g. "case:protected"

# Case length bias threshold (θ₂)
threshold = 0.8

# Run detection
bias_detected, ratio, longer_group, lambda1, lambda2 = detect_case_length_bias(log, bias_attribute, threshold)
