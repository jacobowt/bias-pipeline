import pm4py
import pandas as pd

def detect_duration_bias(log, bias_attribute, threshold):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Check if attribute exists
    if bias_attribute not in df.columns:
        raise ValueError(f"Column '{bias_attribute}' not found in case attributes. Check log structure.")

    # Compute first and last timestamp per case
    case_times = df.groupby('case:concept:name')['time:timestamp'].agg(
        t_first='min',
        t_last='max'
    ).reset_index()

    # Compute duration in seconds
    case_times['duration'] = (
        case_times['t_last'] - case_times['t_first']
    ).dt.total_seconds()

    # Merge bias attribute onto case-level frame (one row per case)
    case_attr = df.drop_duplicates('case:concept:name')[['case:concept:name', bias_attribute]]
    case_times = case_times.merge(case_attr, on='case:concept:name')

    # Split into groups
    group1 = case_times[case_times[bias_attribute] == True]
    group2 = case_times[case_times[bias_attribute] == False]

    n1, n2 = len(group1), len(group2)

    if n1 == 0 or n2 == 0:
        raise ValueError("One of the demographic groups has no cases. Cannot compute duration bias.")

    mu1 = group1['duration'].mean()  # mean duration in seconds for Group 1
    mu2 = group2['duration'].mean()  # mean duration in seconds for Group 2

    higher = max(mu1, mu2)
    lower  = min(mu1, mu2)
    ratio  = lower / higher if higher > 0 else 1.0

    bias_detected = ratio < threshold

    if mu1 > mu2:
        longer_group = "Group 1 (True)"
    elif mu2 > mu1:
        longer_group = "Group 2 (False)"
    else:
        longer_group = "Both groups (equal durations)"

    def fmt_duration(seconds):
        """Format seconds into a human-readable d/h/m/s string."""
        seconds = int(seconds)
        d, rem  = divmod(seconds, 86400)
        h, rem  = divmod(rem, 3600)
        m, s    = divmod(rem, 60)
        parts = []
        if d: parts.append(f"{d}d")
        if h: parts.append(f"{h}h")
        if m: parts.append(f"{m}m")
        parts.append(f"{s}s")
        return " ".join(parts)

    # Print summary to console
    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed:  {bias_attribute}")
    print(f"Group 1 (True):  {n1} cases, mean duration = {fmt_duration(mu1)} ({mu1:.1f}s)")
    print(f"Group 2 (False): {n2} cases, mean duration = {fmt_duration(mu2)} ({mu2:.1f}s)")
    print(f"Longer processing:   {longer_group}")
    print(f"Ratio (lower/higher): {ratio:.1%}")
    print(f"Threshold: <{threshold:.0%}")
    print(f"→ {'Bias detected' if bias_detected else 'No bias'}")

    return bias_detected, ratio, longer_group, mu1, mu2


# Specify path to the event log
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\sampling\\hiring_duration_sampled.xes"

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"  # e.g. "case:protected"

# Duration bias threshold (θ₃)
threshold = 0.8

# Run detection
bias_detected, ratio, longer_group, mu1, mu2 = detect_duration_bias(log, bias_attribute, threshold)
