import os
import pandas as pd
import numpy as np
import shap

from flask import Flask, render_template, request, redirect, url_for

# ================= MODELS =================

# Regression
from models.regression_models import run_regression
from explain.reg_explainer import (
    run_lime_regression,
    run_shap_local_regression,
    run_shap_global_regression
)

# Classification
from models.classification_models import run_classification
from explain.explainers import run_lime, run_shap


# ================= APP CONFIG =================

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ================= HOME =================

@app.route("/", methods=["GET"])
def home():
    return render_template("mainpage.html")

@app.route('/info')
def info():
    return render_template('info.html')

# ================= SELECT TARGET =================

@app.route("/select_target", methods=["POST"])
def select_target():

    file = request.files.get("dataset")
    task = request.form.get("task")

    if not file or not task:
        return redirect(url_for("home"))

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)

    df = pd.read_csv(file_path)

    return render_template(
        "select_target.html",
        columns=df.columns.tolist(),
        file_path=file_path,
        task=task
    )


# ================= DROP COLUMNS =================

@app.route("/select_drop_columns", methods=["POST"])
def select_drop_columns():

    file_path = request.form.get("file_path")
    target = request.form.get("target")
    task = request.form.get("task")

    df = pd.read_csv(file_path)
      # ===== Infer task from target column =====
    unique_vals = df[target].nunique()
    dtype = df[target].dtype

    if dtype in ["int64", "float64"] and unique_vals > 10:
        inferred_task = "regression"
    else:
        inferred_task = "classification"

# ===== STRICT MISMATCH CHECK =====
    if inferred_task != task:
        return render_template(
            "task_mismatch.html",
            user_task=task,
            inferred_task=inferred_task,
            target=target
        )
    

    return render_template(
        "select_drop_columns.html",
        feature_columns=[c for c in df.columns if c != target],
        file_path=file_path,
        target=target,
        task=task
    )


# ================= INPUT PAGE =================

@app.route("/model_input", methods=["POST"])
def model_input():

    file_path = request.form.get("file_path")
    target = request.form.get("target")
    task = request.form.get("task")
    drop_cols = request.form.getlist("drop_cols")

    df = pd.read_csv(file_path).drop(columns=drop_cols, errors="ignore")

    feature_info = []

    for col in df.columns:
        if col == target:
            continue

        if df[col].dtype == "object":
            feature_info.append({
                "name": col,
                "type": "categorical",
                "values": sorted(df[col].dropna().unique().tolist())
            })
        else:
            feature_info.append({
                "name": col,
                "type": "numerical",
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2)
            })

    # Branch by task
    if task == "regression":
        return render_template(
            "regression_input.html",
            feature_info=feature_info,
            file_path=file_path,
            target=target,
            drop_cols=",".join(drop_cols)
        )

    else:
        return render_template(
            "classification_input.html",
            feature_info=feature_info,
            file_path=file_path,
            target=target,
            drop_cols=",".join(drop_cols)
        )


# =================================================
# ================= RUN REGRESSION =================
# =================================================

@app.route("/run_regression", methods=["POST"])
def run_regression_route():

    file_path = request.form.get("file_path")
    target = request.form.get("target")
    algo = request.form.get("algo")
    drop_cols = request.form.get("drop_cols", "").split(",")

    df = pd.read_csv(file_path).drop(columns=drop_cols, errors="ignore")

    model, metrics, X_train, feature_names, category_maps = run_regression(
        df, target, algo
    )

    # ---------- USER INPUT ----------
    user_input = {}
    for col in feature_names:
        val = request.form.get(f"input_{col}")
        if col in category_maps:
            user_input[col] = category_maps[col].index(val)
        else:
            user_input[col] = float(val)

    user_df = pd.DataFrame([user_input])
    prediction = model.predict(user_df)[0]

    # ---------- LIME ----------
    lime_data = run_lime_regression(
        model, X_train, feature_names, user_df
    )

    lime_bar = lime_data["bar_plot"]
    lime_technical_bar = lime_data["technical_bar_plot"]

    lime_pos, lime_neg = [], []
    for f, v in zip(lime_data["features"], lime_data["values"]):
        if v > 0:
            lime_pos.append(f)
        elif v < 0:
            lime_neg.append(f)

    feature_values = {
        col: request.form.get(f"input_{col}")
        for col in feature_names
    }

    # ---------- SHAP LOCAL ----------
    shap_local_bar, shap_force = run_shap_local_regression(
        model, X_train, user_df
    )

    explainer = shap.Explainer(model, X_train)
    shap_vals = explainer(user_df)

    vals = shap_vals.values[0]
    names = feature_names

    order = np.argsort(np.abs(vals))[::-1]

    shap_pos, shap_neg = [], []

    for i in order:
        if vals[i] > 0:
            shap_pos.append(names[i])
        elif vals[i] < 0:
            shap_neg.append(names[i])


    # ---------- SHAP GLOBAL ----------
    shap_global_bar, shap_beeswarm, shap_global_rank = run_shap_global_regression(
        model, X_train
    )

    return render_template(
        "reg_output.html",

        prediction=round(prediction, 4),
        metrics=metrics,

        lime_bar=lime_bar,
        lime_technical_bar=lime_technical_bar,
        feature_values=feature_values,
        lime_positive_features=lime_pos,
        lime_negative_features=lime_neg,

        shap_local_bar=shap_local_bar,
        shap_force=shap_force,
        shap_local_positive_features=shap_pos,
        shap_local_negative_features=shap_neg,
        shap_force_positive_features=shap_pos,
        shap_force_negative_features=shap_neg,

        shap_global_bar=shap_global_bar,
        shap_beeswarm=shap_beeswarm,
        shap_global_ranking=shap_global_rank,
    )


# =================================================
# ============== RUN CLASSIFICATION ===============
# =================================================

@app.route("/run_classification", methods=["POST"])
def run_classification_route():

    file_path = request.form.get("file_path")
    target = request.form.get("target")
    algo = request.form.get("algo")
    drop_cols = request.form.get("drop_cols", "").split(",")

    df = pd.read_csv(file_path).drop(columns=drop_cols, errors="ignore")

    X = df.drop(columns=[target])
    y = df[target]

    model, accuracy, X_train, X_test = run_classification(X, y, algo)

    # ---------- USER INPUT ----------
    user_input = {
        col: request.form.get(f"input_{col}")
        for col in X.columns
    }
    user_df = pd.DataFrame([user_input])

    pred_class = model.predict(user_df)[0]
    probs = model.predict_proba(user_df)[0]

    prob_map = {
        cls: round(p*100,2)
        for cls,p in zip(model.named_steps["model"].classes_, probs)
    }

    confidence = round(max(probs)*100,2)

    # ---------- LIME ----------
    lime_plot, lime_summary, probs_raw, classes, lime_html = run_lime(
        model, X_train, user_df
    )

    # ---------- SHAP ----------
    (
        shap_summary_plot,
        shap_force_plot,
        shap_local_bar,
        shap_global_bar,
        shap_summary,
        shap_summary_text,
        base_val,
        pred_val,
        features
    ) = run_shap(model, X_train, user_df)

    shap_data = {
        "base": base_val,
        "pred": pred_val,
        "features": features
    }

    return render_template(
        "class_output.html",

        prediction=pred_class,
        confidence_level=confidence,
        accuracy=round(accuracy*100,2),
        probabilities=prob_map,

        lime_plot=lime_plot,
        lime_summary=lime_summary,
        lime_html=lime_html,

        shap_local_bar=shap_local_bar,
        shap_global_bar=shap_global_bar,
        shap_force_plot=shap_force_plot,
        shap_summary_plot=shap_summary_plot,
        shap_summary=shap_summary,
        shap_summary_text=shap_summary_text,

        shap_data=shap_data
    )


# ================= RUN SERVER =================

if __name__ == "__main__":
    app.run(debug=True)
