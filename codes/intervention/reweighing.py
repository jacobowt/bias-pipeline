import pm4py
import pandas as pd
import os
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing

def apply_reweighing_to_log(log_path, bias_attr, label_col, positive_label, unprivileged_value, privileged_value, positive_outcome, output_xes_path):
    # Load XES and convert to DataFrame
    log = pm4py.read_xes(log_path)
    df = pm4py.convert_to_dataframe(log)
    
    # Extract case-level data (one row per case)
    case_df = df.drop_duplicates('case:concept:name')
    
    # Derive binary label
    last_activities = df.groupby('case:concept:name')['concept:name'].last().reset_index()
    case_df = case_df.merge(last_activities, on='case:concept:name', suffixes=('', '_last'))
    case_df[label_col] = (case_df['concept:name_last'] == positive_outcome).astype(int)  # Example: 1 if positive
    
    # Select only necessary columns for AIF360: features + label + protected
    # Exclude IDs, timestamps, strings; encode if needed (assume booleans are already 0/1 or True/False → convert to int)
    features = [col for col in case_df.columns if col.startswith('case:') and col not in [bias_attr, 'case:concept:name', 'concept:name_last', 'time:timestamp']]
    aif_df = case_df[features + [bias_attr, label_col]].copy()
    
    # Encode booleans to int if needed
    for col in aif_df.columns:
        if aif_df[col].dtype == bool:
            aif_df[col] = aif_df[col].astype(int)
    
    # AIF360 dataset
    dataset = BinaryLabelDataset(
        df=aif_df,
        label_names=[label_col],
        protected_attribute_names=[bias_attr],
        favorable_label=positive_label,
        unfavorable_label=1 - positive_label  # Assuming binary 0/1
    )
    
    # Define groups
    unprivileged_groups = [{bias_attr: unprivileged_value}]
    privileged_groups = [{bias_attr: privileged_value}]
    
    # Apply Reweighing
    rw = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
    rw.fit(dataset)
    transformed_dataset = rw.transform(dataset)
    
    # Extract weights and merge back to original case_df
    reweighted_df = transformed_dataset.convert_to_dataframe()[0]
    reweighted_df['weights'] = transformed_dataset.instance_weights
    
    # Print summary
    print("\n=== Reweighing Applied ===")
    print(f"Bias attribute: {bias_attr}")
    print(f"Unprivileged group value: {unprivileged_value}")
    print(f"Privileged group value: {privileged_value}")
    print(f"Original shape: {case_df.shape}")
    print(f"Reweighted shape: {reweighted_df.shape}")
    print(f"Sample weights: {reweighted_df['weights'].head().to_list()}")
    

    # Transform back to XES event log
    if output_xes_path:
        # Reattach 'case:concept:name' to reweighted_df (since it was excluded from aif_df)
        reweighted_df['case:concept:name'] = case_df['case:concept:name'].values
        
        # Merge weights back to the original event-level df
        df_with_weights = df.merge(reweighted_df[['case:concept:name', 'weights']], on='case:concept:name', how='left')
        
        # Rename 'weights' to a case attribute column (e.g., 'case:weight')
        df_with_weights.rename(columns={'weights': 'case:weight'}, inplace=True)
        
        # Convert the augmented DataFrame back to an event log
        reweighted_log = pm4py.convert_to_event_log(df_with_weights)
        
        # Write the reweighted log to XES
        pm4py.write_xes(reweighted_log, output_xes_path)
        print(f"Reweighted event log saved to: {output_xes_path}")
    
    return reweighted_df

log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\hiring_case_length.xes"
bias_attr = "case:protected"
label_col = "outcome"  # Binary outcome column (derived in function)
positive_label = 1  # Favorable outcome value
unprivileged_value = True  # e.g., True = protected/unprivileged group
privileged_value = False  # e.g., False = non-protected/privileged group

# Path for output log
output_xes_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\reweighing\\hiring_case_length_reweighted.xes"

# Run Reweighing
reweighted_df = apply_reweighing_to_log(
    log_path=log_path,
    bias_attr=bias_attr,
    label_col=label_col,
    positive_label=positive_label,
    unprivileged_value=unprivileged_value,
    privileged_value=privileged_value,
    positive_outcome='Receive Offer Acceptance',  # customize based on activity indicating a positive case outcome in the regarded log
    output_xes_path=output_xes_path
)
