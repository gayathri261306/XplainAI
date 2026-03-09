import numpy as np
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import io
import base64
import re


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# =========================
# Helper: Extract feature name only (UI)
# =========================
def extract_feature_name(lime_rule):
    """
    'Square_Footage <= 1746.75'        -> 'Square_Footage'
    '1.00 < Num_Bathrooms <= 2.00'     -> 'Num_Bathrooms'
    """
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", lime_rule)
    return tokens[-1] if tokens else lime_rule


# =========================
# LIME – REGRESSION (FINAL FIX)
# =========================
def run_lime_regression(model, X_train, feature_names, user_df):

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=feature_names,
        mode="regression",
        discretize_continuous=True
    )

    exp = explainer.explain_instance(
        user_df.values[0],
        model.predict,
        num_features=10
    )

    raw_weights = exp.as_list()

    # --- Technical (full rules) ---
    technical_features = []

    # --- UI-friendly (feature names only) ---
    ui_features = []
    values = []

    for label, val in raw_weights:
        technical_features.append(label)
        ui_features.append(extract_feature_name(label))
        values.append(float(val))

    colors = ["#1f77b4" if v < 0 else "#ff7f0e" for v in values]

    # ================= UI BAR =================
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(ui_features, values, color=colors, height=0.45)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Contribution to prediction")
    ax.set_title("LIME – Local Explanation")

    lime_bar = fig_to_base64(fig)
    plt.close(fig)

    # ================= TECHNICAL BAR =================
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(technical_features, values, color=colors, height=0.45)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Contribution to prediction")
    ax.set_title("LIME – Technical Explanation")

    lime_technical_bar = fig_to_base64(fig)
    plt.close(fig)

    return {
        "features": ui_features,                   # UI + lists
        "technical_features": technical_features,  # full rules
        "values": values,
        "bar_plot": lime_bar,                      # UI bar
        "technical_bar_plot": lime_technical_bar   # technical bar
    }


# =========================
# SHAP – LOCAL REGRESSION
# =========================
def run_shap_local_regression(model, X_train, user_df):

    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(user_df)

    values = shap_values.values[0]
    names = X_train.columns.tolist()

    order = np.argsort(np.abs(values))[::-1]
    values = values[order]
    names = [names[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, 4))

    colors = ["#1f77b4" if v < 0 else "#ff4d6d" for v in values]
    bars = ax.barh(names, values, color=colors, height=0.45)

    for bar, val in zip(bars, values):
        x = bar.get_width()
        offset = -0.02 if val < 0 else 0.02
        ax.text(
            x + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            fontsize=9
        )

    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("SHAP value")
    ax.set_title("SHAP – Local Explanation")

    shap_local_bar = fig_to_base64(fig)
    plt.close(fig)

    shap.force_plot(
        explainer.expected_value,
        shap_values.values[0],
        feature_names=X_train.columns,
        matplotlib=True,
        show=False
    )

    fig = plt.gcf()
    shap_force = fig_to_base64(fig)
    plt.close(fig)

    return shap_local_bar, shap_force


# =========================
# SHAP – GLOBAL REGRESSION
# =========================
def run_shap_global_regression(model, X_train):

    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_train)

    fig = plt.figure(figsize=(7, 4))
    shap.plots.bar(shap_values, show=False)
    shap_global_bar = fig_to_base64(fig)
    plt.close(fig)

    fig = plt.figure(figsize=(7, 4))
    shap.plots.beeswarm(shap_values, show=False)
    shap_beeswarm = fig_to_base64(fig)
    plt.close(fig)

    mean_shap = np.mean(np.abs(shap_values.values), axis=0)
    feature_names = X_train.columns.tolist()

    sorted_idx = np.argsort(mean_shap)[::-1]

    shap_global_ranking = [
        {
            "rank": i + 1,
            "feature": feature_names[idx],
            "importance": float(mean_shap[idx])
        }
        for i, idx in enumerate(sorted_idx)
    ]

    return shap_global_bar, shap_beeswarm, shap_global_ranking