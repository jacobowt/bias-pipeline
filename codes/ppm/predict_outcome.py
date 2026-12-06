import os
import random
import pm4py
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, roc_curve)

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Concatenate
from tensorflow.keras.callbacks import EarlyStopping


def set_global_determinism(seed):
    """
    Seed every source of randomness in the pipeline (Python's random module, NumPy,
    TensorFlow/Keras) and force TensorFlow to use deterministic kernel implementations.
    Call this with the same seed before preprocessing AND again right before building /
    training the model, so that the same log file + parameters always reproduce the
    same prefixes, weight initialization, training shuffling, and predictive results.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)  # only fully effective if set before the
                                                # interpreter starts; harmless otherwise
    try:
        tf.keras.utils.set_random_seed(seed)  # seeds Python's random, NumPy and TF/Keras together
    except AttributeError:
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        pass  # older TF versions without this API


def preprocess_for_ppm_lstm(log_path, label_activity, test_size, use_weights,
                             min_prefix_fraction=0.3, max_prefix_fraction=0.8,
                             random_state=42, weight_col='case:weight',
                             bias_attribute=None, variable_blinding=False,
                             negative_outcome_activities=["Reject Application", "Receive Offer Rejection"]):
    """
    Same prefix-extraction logic as the original preprocess_for_ppm, but instead of
    collapsing each prefix into an aggregated (one-hot count) feature vector, it keeps
    the ORDERED sequence of activities per prefix (for the LSTM branch) plus a separate
    static feature vector (case attributes, prefix_length) for a small dense branch.

    negative_outcome_activities: optional list of activity names that, like
    label_activity for the positive outcome, reveal a NEGATIVE outcome as soon as they
    occur (e.g. "Reject Application", "Loan Denied"). Without this, only the positive
    label_activity was guaranteed to be excluded from the prefix; negative cases could
    run all the way to the end of the trace and include their own outcome-revealing
    terminal event, leaking the label. The prefix is now cut before whichever
    outcome-revealing event (positive or negative) occurs first.
    """
    negative_outcome_activities = list(negative_outcome_activities or [])
    set_global_determinism(random_state)

    log = pm4py.read_xes(log_path)
    df = pm4py.convert_to_dataframe(log)
    df = df.sort_values(['case:concept:name', 'time:timestamp'])

    activities_per_case = df.groupby('case:concept:name')['concept:name'].apply(list).reset_index(name='activities')
    outcomes = activities_per_case.assign(
        outcome=activities_per_case['activities'].apply(lambda acts: 1 if label_activity in acts else 0)
    )
    outcomes = outcomes[['case:concept:name', 'outcome']]

    start_times = df.groupby('case:concept:name')['time:timestamp'].min().reset_index(name='start_time')

    case_basic = outcomes.merge(start_times, on='case:concept:name')
    case_basic.sort_values('start_time', inplace=True)

    # Temporal split (unchanged)
    train_idx = int((1 - test_size) * len(case_basic))
    train_basic = case_basic.iloc[:train_idx]
    test_basic = case_basic.iloc[train_idx:]

    def get_prefix_lengths(sub_basic, sub_df):
        cases = sub_basic['case:concept:name'].unique()
        sub_df = sub_df[sub_df['case:concept:name'].isin(cases)].copy()
        sub_df['event_nr'] = sub_df.groupby('case:concept:name').cumcount() + 1

        trace_lengths = sub_df.groupby('case:concept:name')['event_nr'].max().reset_index(name='trace_length')
        label_positions = sub_df[sub_df['concept:name'] == label_activity].groupby('case:concept:name')['event_nr'].min().reset_index(name='label_pos')
        trace_lengths = trace_lengths.merge(label_positions, on='case:concept:name', how='left')
        trace_lengths['label_pos'] = trace_lengths['label_pos'].fillna(trace_lengths['trace_length'] + 1)

        # Also cut before the earliest negative-outcome-revealing activity, if any are
        # defined. Whichever outcome-revealing event (positive or negative) comes first
        # in a given trace determines the cutoff.
        if negative_outcome_activities:
            neg_positions = (sub_df[sub_df['concept:name'].isin(negative_outcome_activities)]
                              .groupby('case:concept:name')['event_nr'].min()
                              .reset_index(name='neg_pos'))
            trace_lengths = trace_lengths.merge(neg_positions, on='case:concept:name', how='left')
            trace_lengths['neg_pos'] = trace_lengths['neg_pos'].fillna(trace_lengths['trace_length'] + 1)
            trace_lengths['label_pos'] = trace_lengths[['label_pos', 'neg_pos']].min(axis=1)
            trace_lengths.drop(columns=['neg_pos'], inplace=True)

        def get_prefix_length(row):
            l = row['trace_length']
            label_pos = row['label_pos']
            if label_pos > l:
                effective_l = l
            else:
                effective_l = int(label_pos - 1)
                if effective_l < 1:
                    return 0
            low = max(1, int(min_prefix_fraction * effective_l))
            high = min(int(max_prefix_fraction * effective_l) + 1, effective_l + 1)
            if low < high:
                return np.random.randint(low, high)
            else:
                return effective_l if effective_l > 0 else 0

        trace_lengths['prefix_length'] = trace_lengths.apply(get_prefix_length, axis=1)
        trace_lengths = trace_lengths[trace_lengths['prefix_length'] > 0]
        return sub_df, trace_lengths

    def build_case_frame(sub_basic, sub_df, trace_lengths):
        prefix_df = sub_df.merge(trace_lengths[['case:concept:name', 'prefix_length']], on='case:concept:name')
        prefix_df = prefix_df[prefix_df['event_nr'] <= prefix_df['prefix_length']]
        case_df = prefix_df.drop_duplicates('case:concept:name')
        case_df = case_df.merge(trace_lengths[['case:concept:name', 'prefix_length']], on='case:concept:name')
        case_df = case_df.merge(sub_basic, on='case:concept:name')
        return prefix_df, case_df

    def encode_static(case_df, case_attrs, encoders=None):
        case_df = case_df.copy()
        if encoders is None:
            encoders = {}
            for col in case_attrs:
                if case_df[col].dtype == 'object':
                    enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                    enc_df = pd.DataFrame(enc.fit_transform(case_df[[col]]), index=case_df.index,
                                           columns=enc.get_feature_names_out([col]))
                    case_df = case_df.join(enc_df).drop(columns=[col])
                    encoders[col] = enc
        else:
            for col in case_attrs:
                if col in encoders:
                    enc = encoders[col]
                    enc_df = pd.DataFrame(enc.transform(case_df[[col]]), index=case_df.index,
                                           columns=enc.get_feature_names_out([col]))
                    case_df = case_df.join(enc_df).drop(columns=[col])
        return case_df, encoders

    # ---- Train ----
    train_sub_df, train_lengths = get_prefix_lengths(train_basic, df)
    train_prefix_df, train_case_df = build_case_frame(train_basic, train_sub_df, train_lengths)

    case_attrs = [c for c in train_case_df.columns if c.startswith('case:') and c not in
                  ['case:concept:name', 'outcome', weight_col]]
    train_static_df, encoders = encode_static(train_case_df, case_attrs)

    # ---- Test (reuse train's encoders) ----
    test_sub_df, test_lengths = get_prefix_lengths(test_basic, df)
    test_prefix_df, test_case_df = build_case_frame(test_basic, test_sub_df, test_lengths)

    if bias_attribute and bias_attribute in test_case_df.columns:
        protected_test = test_case_df.set_index('case:concept:name')[bias_attribute].astype(bool)
    else:
        protected_test = None

    test_static_df, _ = encode_static(test_case_df, case_attrs, encoders=encoders)

    # ---- Activity vocabulary (fit on TRAIN prefixes only; outcome-revealing activities excluded/OOV) ----
    train_activities = sorted(set(train_prefix_df['concept:name'].unique())
                               - {label_activity} - set(negative_outcome_activities))
    activity_to_idx = {act: i + 2 for i, act in enumerate(train_activities)}  # 0 = pad, 1 = OOV/label
    OOV_IDX = 1
    vocab_size = len(activity_to_idx) + 2

    def build_sequences(prefix_df):
        seqs, case_order = [], []
        for case_id, grp in prefix_df.sort_values(['case:concept:name', 'event_nr']).groupby('case:concept:name'):
            seqs.append([activity_to_idx.get(a, OOV_IDX) for a in grp['concept:name']])
            case_order.append(case_id)
        return seqs, case_order

    train_seqs, train_case_order = build_sequences(train_prefix_df)
    test_seqs, test_case_order = build_sequences(test_prefix_df)

    max_len = max(max((len(s) for s in train_seqs), default=1),
                  max((len(s) for s in test_seqs), default=1))
    X_train_seq = pad_sequences(train_seqs, maxlen=max_len, padding='post', truncating='post')
    X_test_seq = pad_sequences(test_seqs, maxlen=max_len, padding='post', truncating='post')

    # Align static frames to the exact case order used for the sequences
    train_static_df = train_static_df.set_index('case:concept:name').loc[train_case_order]
    test_static_df = test_static_df.set_index('case:concept:name').loc[test_case_order]

    y_train = train_static_df['outcome'].values
    y_test = test_static_df['outcome'].values

    if protected_test is not None:
        protected_test = protected_test.loc[test_case_order].values

    drop_cols = ['outcome', 'start_time', 'concept:name', 'activities', 'event_nr', weight_col]
    if variable_blinding and bias_attribute:
        drop_cols.append(bias_attribute)

    static_feature_cols = [c for c in train_static_df.columns if c not in drop_cols]
    X_train_static = train_static_df[static_feature_cols].select_dtypes(include=['number', 'bool']).astype(float)
    X_test_static = test_static_df[static_feature_cols].select_dtypes(include=['number', 'bool']).astype(float)

    all_cols = sorted(set(X_train_static.columns).union(X_test_static.columns))
    for col in all_cols:
        if col not in X_train_static.columns:
            X_train_static[col] = 0.0
        if col not in X_test_static.columns:
            X_test_static[col] = 0.0
    X_train_static = X_train_static[all_cols].values
    X_test_static = X_test_static[all_cols].values

    # Standardize static features (fit on train only) - helps LSTM/dense branch convergence
    mu = X_train_static.mean(axis=0)
    sigma = X_train_static.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_train_static = (X_train_static - mu) / sigma
    X_test_static = (X_test_static - mu) / sigma

    if use_weights and weight_col in df.columns:
        weights_df = df[['case:concept:name', weight_col]].drop_duplicates().set_index('case:concept:name')
        sample_weights = weights_df.loc[train_case_order, weight_col].values
    else:
        sample_weights = None

    print(f"Preprocessed: Train {len(X_train_seq)}, Test {len(X_test_seq)} | "
          f"Max seq len: {max_len} | Vocab size: {vocab_size} | "
          f"Weights: {'Yes' if sample_weights is not None else 'No'}")

    return (X_train_seq, X_train_static, y_train, X_test_seq, X_test_static, y_test,
            sample_weights, protected_test, vocab_size, max_len, X_train_static.shape[1])


def build_lstm_model(vocab_size, max_len, n_static_features, embed_dim=16, lstm_units=32):
    """
    Two-input functional model: an Embedding+LSTM branch over the activity sequence,
    concatenated with a small dense branch over the static case features.
    """
    seq_input = Input(shape=(max_len,), name='activity_sequence')
    x = Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=True)(seq_input)
    x = LSTM(lstm_units)(x)

    static_input = Input(shape=(n_static_features,), name='static_features')
    s = Dense(16, activation='relu')(static_input)

    combined = Concatenate()([x, s])
    combined = Dense(16, activation='relu')(combined)
    output = Dense(1, activation='sigmoid')(combined)

    model = Model(inputs=[seq_input, static_input], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_and_evaluate_lstm(log_path, label_activity, test_size=0.2, use_weights=False,
                             epochs=30, batch_size=32, embed_dim=16, lstm_units=32,
                             random_state=42, min_prefix_fraction=0.3, max_prefix_fraction=0.8,
                             weight_col='case:weight', bias_attribute=None, variable_blinding=False,
                             negative_outcome_activities=None):
    """
    Trains an LSTM classifier on the prefix sequences and evaluates predictive accuracy
    and fairness. Drop-in replacement for train_and_evaluate_rf: same arguments (plus
    Keras-specific epochs/batch_size/embed_dim/lstm_units), same metrics returned.

    Args:
        bias_attribute: str, binary demographic case attribute for fairness eval (optional)
        variable_blinding: bool, whether to drop bias_attribute from the static features
        negative_outcome_activities: optional list of activity names that reveal a
            negative outcome as soon as they occur (see preprocess_for_ppm_lstm docstring)
    Returns:
        dict with accuracy/precision/recall/f1/confusion_matrix and, if bias_attribute is
        given, per-group confusion matrices and fairness gap metrics.
    """
    set_global_determinism(random_state)

    (X_train_seq, X_train_static, y_train, X_test_seq, X_test_static, y_test,
     sample_weights, protected_test, vocab_size, max_len, n_static) = preprocess_for_ppm_lstm(
        log_path, label_activity, test_size, use_weights, min_prefix_fraction,
        max_prefix_fraction, random_state, weight_col, bias_attribute, variable_blinding,
        negative_outcome_activities
    )

    # Reseed right before model creation/training so weight initialization and the
    # per-epoch training shuffle are deterministic regardless of how much randomness
    # preprocessing (prefix sampling) consumed above.
    set_global_determinism(random_state)

    model = build_lstm_model(vocab_size, max_len, n_static, embed_dim=embed_dim, lstm_units=lstm_units)

    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Positive outcomes are typically the minority class here. Without correction the
    # model can minimize loss by simply always predicting the majority class (you'll see
    # this as accuracy/val_accuracy getting "stuck" at exactly the majority-class ratio).
    # Class weighting penalizes minority-class mistakes more, which counteracts that.
    # Keras' model.fit() does not allow class_weight and sample_weight together, so when
    # a reweighted log supplies its own per-case sample_weight, we fold the class weight
    # into it ourselves (multiply the two) rather than passing both separately.
    classes = np.unique(y_train)
    combined_weights = sample_weights
    if len(classes) == 2:
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        class_weight_map = dict(zip(classes.tolist(), weights.tolist()))
        print(f"Using class weights: {class_weight_map}")
        per_example_class_weight = np.array([class_weight_map[label] for label in y_train])
        combined_weights = (per_example_class_weight if sample_weights is None
                             else sample_weights * per_example_class_weight)

    model.fit(
        [X_train_seq, X_train_static], y_train,
        sample_weight=combined_weights,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )

    y_pred_proba = model.predict([X_test_seq, X_test_static]).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    # AUC uses the continuous predicted probabilities, not thresholded class labels.
    # ROC curves are undefined if the test set contains only one class.
    if np.unique(y_test).size == 2:
        auc = roc_auc_score(y_test, y_pred_proba)
        roc_fpr, roc_tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
    else:
        auc = float('nan')
        roc_fpr = roc_tpr = roc_thresholds = None
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    results = {
        'accuracy': accuracy,
        'roc_auc': auc,
        'roc_fpr': roc_fpr,
        'roc_tpr': roc_tpr,
        'roc_thresholds': roc_thresholds,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

    print(f"Results for {log_path}, {bias_attribute}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {auc:.4f}" if np.isfinite(auc) else "ROC AUC: undefined (test set contains only one class)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    if bias_attribute and protected_test is not None:
        s1 = protected_test.astype(bool)
        s2 = ~s1

        if y_test[s1].size == 0 or y_test[s2].size == 0:
            print("Fairness eval skipped: One or more groups have no test cases.")
            return results

        # labels=[0, 1] guarantees a 2x2 matrix even if a group's true/predicted labels
        # happen to be single-class (this is what caused the earlier IndexError).
        cm_s1 = confusion_matrix(y_test[s1], y_pred[s1], labels=[0, 1])
        cm_s2 = confusion_matrix(y_test[s2], y_pred[s2], labels=[0, 1])

        pos_rate_s1 = y_pred[s1].mean() if y_pred[s1].size > 0 else 0
        pos_rate_s2 = y_pred[s2].mean() if y_pred[s2].size > 0 else 0
        demographic_parity_diff = abs(pos_rate_s1 - pos_rate_s2)

        recall_s1 = recall_score(y_test[s1], y_pred[s1], zero_division=0)
        recall_s2 = recall_score(y_test[s2], y_pred[s2], zero_division=0)
        equal_opportunity_diff = abs(recall_s1 - recall_s2)

        fpr_s1 = cm_s1[0, 1] / (cm_s1[0, 0] + cm_s1[0, 1]) if (cm_s1[0, 0] + cm_s1[0, 1]) > 0 else 0
        fpr_s2 = cm_s2[0, 1] / (cm_s2[0, 0] + cm_s2[0, 1]) if (cm_s2[0, 0] + cm_s2[0, 1]) > 0 else 0
        equalized_odds_diff = max(abs(recall_s1 - recall_s2), abs(fpr_s1 - fpr_s2))

        results['cm_s1'] = cm_s1
        results['cm_s2'] = cm_s2
        results['demographic_parity_diff'] = demographic_parity_diff
        results['equal_opportunity_diff'] = equal_opportunity_diff
        results['equalized_odds_diff'] = equalized_odds_diff

        print("\n=== Fairness Evaluation (Group s1: True, Group s2: False) ===")
        print(f"Confusion Matrix (Group s1): \n{cm_s1}")
        print(f"Confusion Matrix (Group s2): \n{cm_s2}")
        print(f"Demographic Parity Diff: {demographic_parity_diff:.4f}")
        print(f"Equal Opportunity Diff (Recall): {equal_opportunity_diff:.4f}")
        print(f"Equalized Odds Diff: {equalized_odds_diff:.4f}")

    return results


# Provide log path and run the function
log_path = "C:\\Users\\tbjac\\Documents\\uni\\masterarbeit\\logs\\debiased\\reweighing\\hiring_resource_reweighted.xes"
train_and_evaluate_lstm(log_path, label_activity="Receive Offer Acceptance", test_size=0.2, use_weights=False,
                         bias_attribute="case:protected", variable_blinding=False,
                         negative_outcome_activities=["Reject Application", "Receive Offer Rejection"])