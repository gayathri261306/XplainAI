# ======================
# FORCE NON-GUI BACKEND
# ======================
import os
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import lime.lime_tabular
import shap
import pandas as pd
import numpy as np
import re

# ======================
# Helper: remove thresholds
# ======================
def strip_thresholds(text):
    text = re.sub(r'-?\d+\.?\d*\s*[<>]=?\s*', '', text)
    text = re.sub(r'\s*[<>]=?\s*-?\d+\.?\d*', '', text)
    text = re.sub(r'[<>]=?', '', text)
    text = text.replace("Num ", "").replace("Cat ", "")
    return text.strip()

# ======================
# Helper: detect feature type
# ======================
def detect_feature_type(feature_name):
    if feature_name.startswith("Num "):
        return "scaled_numeric"
    if feature_name.startswith("Cat "):
        return "categorical"
    return "unknown"

# ======================
# Helper: interpret LIME safely
# ======================
def interpret_lime_feature(raw_feature, weight):

    text = raw_feature.replace("≤", "<=").strip()
    feature_type = detect_feature_type(raw_feature)

    if feature_type == "categorical":
        base = raw_feature.replace("Cat ", "")
        if "<= 0.00" in text:
            return f"{base} is not present"
        if "> 0.00" in text:
            return f"{base} is present"
        return f"{base} influenced the prediction"

    match = re.search(r"(<=|>)\s*(-?\d+\.?\d*)", text)
    if feature_type == "scaled_numeric" and match:
        base = raw_feature.replace("Num ", "")
        value = float(match.group(2))
        if value < 0:
            return f"{base} is lower than average"
        else:
            return f"{base} is higher than average"

    direction = "increased" if weight > 0 else "decreased"
    return f"{raw_feature} {direction} the likelihood"

# ======================
# Helper: clean labels
# ======================
def extract_feature_name(explanation):
    keywords = [
        "is present","is not present",
        "is higher than average","is lower than average",
        "increased the likelihood","decreased the likelihood"
    ]
    for k in keywords:
        if k in explanation:
            return explanation.replace(k, "").strip()
    return explanation

# ======================
# LIME
# ======================
def run_lime(model, X_train, user_df):

    preprocessor = model.named_steps["preprocessor"]
    final_model = model.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    user_t = preprocessor.transform(user_df)

    feature_names = preprocessor.get_feature_names_out()

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_t,
        feature_names=feature_names,
        class_names=[str(c) for c in final_model.classes_],
        mode="classification"
    )

    pred_class = final_model.predict(user_t)[0]
    class_index = list(final_model.classes_).index(pred_class)

    exp = explainer.explain_instance(
        user_t[0],
        final_model.predict_proba,
        labels=[class_index]
    )

    lime_html = exp.as_html()

    lime_raw = exp.local_exp[class_index]
    lime_df = pd.DataFrame(lime_raw, columns=["feature_idx", "weight"])

    lime_df["raw_feature"] = lime_df["feature_idx"].apply(
        lambda i: feature_names[i]
    )

    lime_df = lime_df[["raw_feature", "weight"]]

    lime_df["raw_feature"] = (
        lime_df["raw_feature"]
        .str.replace("num__", "Num ", regex=False)
        .str.replace("cat__", "Cat ", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    lime_df["explanation"] = lime_df.apply(
        lambda r: interpret_lime_feature(r["raw_feature"], r["weight"]),
        axis=1
    )

    top_features = lime_df.reindex(
        lime_df["weight"].abs().sort_values(ascending=False).index
    ).head(6)

    top_features["plot_label"] = (
        top_features["explanation"]
        .apply(extract_feature_name)
        .apply(strip_thresholds)
    )

    os.makedirs("static/lime", exist_ok=True)
    plot_path = "lime/lime_explanation.png"

    fig, ax = plt.subplots(figsize=(7,4))
    impact = top_features["weight"].abs()
    colors = ["green" if w>0 else "red" for w in top_features["weight"]]

    ax.barh(top_features["plot_label"], impact, color=colors)
    ax.set_xlabel("Strength of Influence")
    ax.set_title("Top Factors Influencing This Prediction")

    fig.tight_layout()
    fig.savefig("static/" + plot_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "positive": list(top_features[top_features["weight"]>0]["plot_label"]),
        "negative": list(top_features[top_features["weight"]<0]["plot_label"])
    }

    probs = final_model.predict_proba(user_t)[0]

    return plot_path, summary, probs, final_model.classes_, lime_html

# ======================
# SHAP
# ======================
def run_shap(model, X_train, user_df):

    def sigmoid(x):
        return 1/(1+np.exp(-x))

    preprocessor = model.named_steps["preprocessor"]
    final_model = model.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    if hasattr(X_train_t,"toarray"):
        X_train_t = X_train_t.toarray()

    feature_names = list(preprocessor.get_feature_names_out())

    def predict_fn(x):
        return final_model.predict_proba(x)

    background = shap.sample(X_train_t,20)
    explainer = shap.KernelExplainer(predict_fn, background)

    # ===== USER ROW =====
    user_t = preprocessor.transform(user_df)
    if hasattr(user_t,"toarray"):
        user_t = user_t.toarray()

    user_vals = explainer.shap_values(user_t, nsamples=50)

    pred_class = final_model.predict(user_t)[0]
    class_index = list(final_model.classes_).index(pred_class)

    if isinstance(user_vals,list):
        user_vals = user_vals[class_index]
        expected_value = explainer.expected_value[class_index]
    else:
        expected_value = explainer.expected_value

    contribs = user_vals[0]

    # ===== KEEP LOGIT SPACE =====
    base_logit = float(expected_value)

    # Correct final logit
    final_logit = base_logit + np.sum(contribs)

    # Convert to probability ONLY at end
    base_prob = sigmoid(base_logit)
    final_prob = sigmoid(final_logit)

    # ===== FORCE PLOT (LOGIT SPACE) =====
    os.makedirs("static/shap", exist_ok=True)
    force_path = "shap/shap_force.png"

    shap.force_plot(
        base_logit,          # LOGIT
        contribs,           # LOGIT contributions
        user_t[0],
        feature_names=feature_names,
        link="logit",
        matplotlib=True,
        show=False
    )

    plt.savefig("static/"+force_path, bbox_inches="tight")
    plt.close()

    # ===== LOCAL BAR =====
    df_local = pd.DataFrame({
        "feature":feature_names,
        "shap":contribs,
        "importance":np.abs(contribs)
    }).sort_values("importance",ascending=False).head(8)

    local_bar_path = "shap/shap_local_bar.png"

    plt.figure(figsize=(7,4))
    plt.barh(
        [strip_thresholds(f) for f in df_local["feature"]],
        df_local["importance"]
    )
    plt.gca().invert_yaxis()
    plt.savefig("static/"+local_bar_path, bbox_inches="tight")
    plt.close()

    # ===== GLOBAL BAR =====
    X_explain = X_train_t[:50]
    shap_all = explainer.shap_values(X_explain, nsamples=50)
    if isinstance(shap_all,list):
        shap_all = shap_all[class_index]

    global_imp = np.mean(np.abs(shap_all),axis=0)

    df_global = pd.DataFrame({
        "feature":feature_names,
        "importance":global_imp
    }).sort_values("importance",ascending=False).head(8)

    global_bar_path = "shap/shap_global_bar.png"

    plt.figure(figsize=(7,4))
    plt.barh(
        [strip_thresholds(f) for f in df_global["feature"]],
        df_global["importance"]
    )
    plt.gca().invert_yaxis()
    plt.savefig("static/"+global_bar_path, bbox_inches="tight")
    plt.close()

    shap_summary = {
        "positive": list(df_local[df_local["shap"]>0]["feature"]),
        "negative": list(df_local[df_local["shap"]<0]["feature"]),
        "global": list(df_global["feature"])
    }

    # ===== VALUES SENT TO UI (PROBABILITY) =====
    base_val = float(base_prob)
    pred_val = float(final_prob)

    features = [
        {"name":strip_thresholds(n),"shap":float(v)}
        for n,v in zip(feature_names,contribs)
    ]

    # ===== SUMMARY PLOT =====
    plt.figure()
    shap.summary_plot(
        shap_all,
        X_explain,
        feature_names=feature_names,
        show=False
    )
    summary_path = "shap/shap_summary.png"
    plt.savefig("static/"+summary_path, bbox_inches="tight")
    plt.close()

    # ===== TECHNICAL TEXT =====
    shap_summary_text = interpret_shap_summary(
        shap_all,
        feature_names
    )

    return (
        summary_path,
        force_path,
        local_bar_path,
        global_bar_path,
        shap_summary,
        shap_summary_text,
        base_val,     # probability
        pred_val,     # probability
        features
    )


# ======================
# SHAP TEXT SUMMARY
# ======================
def interpret_shap_summary(shap_values, feature_names):

    explanations=[]
    clean_features=[strip_thresholds(f) for f in feature_names]

    for i,feat in enumerate(clean_features):

        vals = shap_values[:,i]

        # Stats
        mean_val = np.mean(vals)
        mean_abs = np.mean(np.abs(vals))
        pos_ratio = np.sum(vals > 0) / len(vals)
        neg_ratio = np.sum(vals < 0) / len(vals)

        # Strength
        if mean_abs > 0.15:
            strength = "strong"
        elif mean_abs > 0.05:
            strength = "moderate"
        else:
            strength = "weak"

        # Direction logic (smarter)
        if pos_ratio > 0.65:
            direction = "generally increases"
        elif neg_ratio > 0.65:
            direction = "generally decreases"
        else:
            direction = "has mixed impact on"

        # Build explanation
        explanations.append(
            f"{feat} has a {strength} influence and {direction} the prediction."
        )

    return explanations
