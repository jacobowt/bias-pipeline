import pm4py
import pandas as pd

def detect_activity_bias(log, bias_attribute, min_occurrences, threshold):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Extract one row per case (for attribute lookup)
    case_df = df.drop_duplicates('case:concept:name')[
        ['case:concept:name', bias_attribute]
    ].copy()

    # Check if attribute exists
    if bias_attribute not in case_df.columns:
        raise ValueError(
            f"Column '{bias_attribute}' not found in case attributes. "
            f"Check log structure."
        )

    # Merge bias attribute onto full event log
    event_df = df.merge(
        case_df,
        on='case:concept:name',
        suffixes=('', '_case')
    )

    # Rename merged attribute column if suffix was added
    attr_col = (
        bias_attribute
        if bias_attribute in event_df.columns
        else f"{bias_attribute}_case"
    )

    # Split events by group
    group1_events = event_df[event_df[attr_col] == True]
    group2_events = event_df[event_df[attr_col] == False]

    # Number of cases per group
    N1 = group1_events['case:concept:name'].nunique()
    N2 = group2_events['case:concept:name'].nunique()

    # Get all distinct activities
    all_activities = event_df['concept:name'].unique()

    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed: {bias_attribute}")
    print(f"Minimum total occurrences per activity: {min_occurrences}")
    print(f"Threshold: <{threshold:.0%}")
    print(f"Total events: {len(event_df)}")
    print(f"Group 1 (True): {len(group1_events)} events across {N1} cases")
    print(f"Group 2 (False): {len(group2_events)} events across {N2} cases")
    print(f"Distinct activities: {len(all_activities)}\n")

    biased_activities = []
    skipped_activities = 0

    for activity in sorted(all_activities):

        # Total occurrences across all cases in each group
        n1 = (group1_events['concept:name'] == activity).sum()
        n2 = (group2_events['concept:name'] == activity).sum()

        # Support condition from the definition:
        # n1 + n2 >= delta_1
        if n1 + n2 < min_occurrences:
            skipped_activities += 1
            continue

        # Mean per-case occurrence rates
        mean1 = n1 / N1 if N1 > 0 else 0.0
        mean2 = n2 / N2 if N2 > 0 else 0.0

        higher = max(mean1, mean2)
        lower = min(mean1, mean2)

        if higher > 0:
            ratio = lower / higher
        else:
            ratio = 1.0

        is_biased = ratio < threshold

        if is_biased:

            dominant_group = (
                "Group 1 (True)"
                if mean1 > mean2
                else "Group 2 (False)"
            )

            biased_activities.append({
                'Activity': activity,
                'Group1_Total_Occurrences': n1,
                'Group2_Total_Occurrences': n2,
                'Group1_Mean_Per_Case': round(mean1, 3),
                'Group2_Mean_Per_Case': round(mean2, 3),
                'Ratio (lower/higher)': round(ratio, 3),
                'Dominant Group': dominant_group
            })

            print(
                f"Bias → '{activity}': "
                f"mean1={mean1:.3f}, "
                f"mean2={mean2:.3f}, "
                f"ratio={ratio:.1%}, "
                f"dominant={dominant_group}"
            )

    # Summary
    analyzed_activities = len(all_activities) - skipped_activities
    bias_detected = len(biased_activities) > 0

    print(
        f"\n→ {'Bias detected' if bias_detected else 'No bias'}: "
        f"{len(biased_activities)} biased "
        f"activit{'y' if len(biased_activities) == 1 else 'ies'} "
        f"out of {analyzed_activities} analyzed "
        f"({skipped_activities} skipped due to insufficient support)."
    )

    return bias_detected, biased_activities


# Specify path to the event log
log_path = (
    "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_activity_sampled.xes"
)

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"

# Minimum support threshold (δ₁)
min_occurrences = 10

# Activity bias threshold (θ₁)
threshold = 0.8

# Run detection
bias_detected, biased_activities = detect_activity_bias(
    log,
    bias_attribute,
    min_occurrences,
    threshold
)
