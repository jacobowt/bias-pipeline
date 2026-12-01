import pm4py
import pandas as pd

def detect_resource_bias(log, bias_attribute, min_occurrences, threshold):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Extract one row per case (for attribute lookup)
    case_df = df.drop_duplicates('case:concept:name')[['case:concept:name', bias_attribute]].copy()

    # Check if attribute exists
    if bias_attribute not in case_df.columns:
        raise ValueError(f"Column '{bias_attribute}' not found in case attributes. Check log structure.")

    # Check if resource column exists
    if 'org:resource' not in df.columns:
        raise ValueError("Column 'org:resource' not found in event attributes. Check log structure.")

    # Merge bias attribute onto full event log (all rows, not just one per case)
    event_df = df.merge(case_df, on='case:concept:name', suffixes=('', '_case'))

    # Rename merged attribute column if suffix was added
    attr_col = bias_attribute if bias_attribute in event_df.columns else f"{bias_attribute}_case"

    # Split events by group
    group1_events = event_df[event_df[attr_col] == True]
    group2_events = event_df[event_df[attr_col] == False]

    # Number of cases per group (for reporting only)
    n1 = event_df[event_df[attr_col] == True]['case:concept:name'].nunique()
    n2 = event_df[event_df[attr_col] == False]['case:concept:name'].nunique()

    if n1 == 0 or n2 == 0:
        raise ValueError("One of the demographic groups has no cases. Cannot compute resource bias.")

    # Total number of events per group (for normalization)
    # Dividing by total events rather than case count makes the rate
    # independent of case length differences between groups.
    e1 = len(group1_events)
    e2 = len(group2_events)

    # Get all distinct resources
    all_resources = event_df['org:resource'].dropna().unique()

    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed: {bias_attribute}")
    print(f"Minimum total occurrences per resource: {min_occurrences}")
    print(f"Threshold: <{threshold:.0%}")
    print(f"Total events: {len(event_df)}")
    print(f"Group 1 (True):  {n1} cases, {e1} events")
    print(f"Group 2 (False): {n2} cases, {e2} events")
    print(f"Distinct resources: {len(all_resources)}\n")

    biased_resources = []
    skipped_resources = 0

    for resource in sorted(all_resources, key=str):
        # Total occurrences of this resource per group (across all events)
        m1 = (group1_events['org:resource'] == resource).sum()
        m2 = (group2_events['org:resource'] == resource).sum()

        # Skip resources with insufficient total occurrences across both groups
        if m1 + m2 < min_occurrences:
            skipped_resources += 1
            continue

        # Normalize by total event count to get per-event occurrence rates,
        # making the metric independent of case length differences between groups.
        m1_bar = m1 / e1
        m2_bar = m2 / e2

        higher = max(m1_bar, m2_bar)
        lower  = min(m1_bar, m2_bar)
        ratio  = lower / higher if higher > 0 else 1.0

        is_biased = ratio < threshold

        if is_biased:
            dominant_group = "Group 1 (True)" if m1_bar > m2_bar else "Group 2 (False)"
            biased_resources.append({
                'Resource': resource,
                'Group1_True_Event_Rate':  round(m1_bar, 4),
                'Group2_False_Event_Rate': round(m2_bar, 4),
                'Ratio (lower/higher)': round(ratio, 3),
                'Dominant Group': dominant_group
            })
            print(f"Bias → '{resource}': Group1 rate={m1_bar:.4f}, Group2 rate={m2_bar:.4f}, "
                  f"ratio={ratio:.1%}, dominant={dominant_group}")

    # Summary
    analyzed_resources = len(all_resources) - skipped_resources
    bias_detected = len(biased_resources) > 0
    print(f"\n→ {'Bias detected' if bias_detected else 'No bias'}: "
          f"{len(biased_resources)} biased resource{'s' if len(biased_resources) != 1 else ''} "
          f"out of {analyzed_resources} analyzed "
          f"({skipped_resources} skipped due to insufficient support).")

    return bias_detected, biased_resources


# Specify path to the event log
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_resource_sampled.xes"

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"

# Minimum support threshold (δ₆)
min_occurrences = 10

# Resource bias threshold (θ₆)
threshold = 0.8

# Run detection
bias_detected, biased_resources = detect_resource_bias(log, bias_attribute, min_occurrences, threshold)
