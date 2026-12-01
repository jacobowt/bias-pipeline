import pm4py
import pandas as pd
import os

def detect_representation_bias(log, bias_attribute, threshold=0.8):
    # Convert log to DataFrame
    df = pm4py.convert_to_dataframe(log)

    # Extract one row per case
    case_df = df.drop_duplicates('case:concept:name')

    # Check if attribute exists
    if bias_attribute not in case_df.columns:
        raise ValueError(
            f"Column '{bias_attribute}' not found in case attributes. "
            "Check log structure."
        )

    # Count occurrences of each group
    group_counts = case_df[bias_attribute].value_counts().sort_index()

    # Require at least two groups
    if len(group_counts) < 2:
        raise ValueError("At least two groups are required for bias detection.")

    # Identify smaller and larger groups
    smaller_group_count = group_counts.min()
    larger_group_count = group_counts.max()

    # Calculate smaller-to-larger group ratio
    representation_ratio = smaller_group_count / larger_group_count

    is_bias_detected = representation_ratio < threshold

    # Print summary
    print("\n=== Bias Detection ===")
    print(f"Attribute analyzed: {bias_attribute}")

    for group, count in group_counts.items():
        print(f"{group}: {count}")

    print(f"Smaller/Larger Group Ratio: {representation_ratio:.1%}")
    print(f"Threshold: {threshold:.1%}")
    print(f"→ {'Bias detected' if is_bias_detected else 'No bias'}")

    return is_bias_detected, representation_ratio



# Specify path to the event log
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\cdlg_tool\\output\\loan\\loan_representation.xes"

# Load the log
log = pm4py.read_xes(log_path)

# Choose which case attribute to check for bias
bias_attribute = "case:protected"   # e.g. "case:protected" etc.

# Representation bias threshold (θ₅)
threshold = 0.8

# Run detection
is_bias_detected, representation_ratio = detect_representation_bias(
    log, bias_attribute, threshold
)
