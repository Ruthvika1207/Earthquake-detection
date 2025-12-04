# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import io

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(page_title="Earthquake ML Explorer", layout="wide", initial_sidebar_state="expanded")
MODEL_DIR = Path("saved_models")
METRICS_PATH = MODEL_DIR / "model_metrics.json"
DATA_PATH = "earthquake_1995-2023.csv"  # change if needed
TARGET_COL = "magnitude"

# -----------------------
# UTIL: load metrics and models
# -----------------------
@st.cache_data(ttl=3600)
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}

@st.cache_data(ttl=3600)
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    return df

@st.cache_resource(ttl=3600)
def load_pipeline(path: str):
    return joblib.load(path)

model_info = load_metrics()
model_names = list(model_info.keys())

# -----------------------
# Styling helpers
# -----------------------
def card(title, value, help_text=None):
    st.markdown(
        f"""
        <div style="padding:12px;border-radius:10px;background:linear-gradient(135deg,#f8fafc,#ffffff);box-shadow:0 2px 6px rgba(0,0,0,0.06);">
          <div style="font-size:14px;color:#6b7280">{title}</div>
          <div style="font-size:20px;font-weight:700;margin-top:6px">{value}</div>
          {f'<div style="font-size:12px;color:#9ca3af;margin-top:6px">{help_text}</div>' if help_text else ''}
        </div>
        """, unsafe_allow_html=True
    )

# -----------------------
# Sidebar navigation
# -----------------------
st.sidebar.title("🌋 Earthquake ML Explorer")
page = st.sidebar.radio("Navigate", ["Home", "Predict", "Compare Models", "Model Details", "Data Explorer", "About"])

# quick model selector for sidebar
if model_names:
    quick_model = st.sidebar.selectbox("Quick model", [""] + model_names)
else:
    quick_model = ""

st.sidebar.markdown("---")
st.sidebar.caption("Models loaded from `saved_models/`")
st.sidebar.write(f"Detected models: **{len(model_names)}**")

# -----------------------
# Load dataset
# -----------------------
df = load_dataset()
if TARGET_COL not in df.columns:
    st.error(f"Target column '{TARGET_COL}' not found in dataset. Edit DATA_PATH or TARGET_COL.")
    st.stop()

# prepare feature columns
feature_cols = [c for c in df.columns if c != TARGET_COL]
num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in feature_cols if c not in num_cols]

# Helper: format metrics nicely for display
def format_metrics_table(metrics_dict):
    # metrics_dict is per-model info with 'metrics' inside
    rows = []
    for name, v in metrics_dict.items():
        m = v.get("metrics", {})
        row = {"model": name, **m}
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")

# -----------------------
# Page: HOME
# -----------------------
if page == "Home":
    st.header("🌍 Earthquake ML Explorer")
    st.markdown("""
    Welcome — this app lets you explore saved ML models for earthquake magnitude prediction,
    compare their performance, generate predictions using any model, and examine data & charts.
    """)
    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        card("Dataset rows", f"{df.shape[0]:,}", f"Columns: {df.shape[1]}")
    with col2:
        card("Numeric features", f"{len(num_cols)}", ", ".join(num_cols[:5]) + ("..." if len(num_cols)>5 else ""))
    with col3:
        card("Categorical features", f"{len(cat_cols)}", ", ".join(cat_cols[:5]) + ("..." if len(cat_cols)>5 else ""))

    st.markdown("### 🔎 Quick target distribution")
    fig, ax = plt.subplots(figsize=(10,4))
    sns.histplot(df[TARGET_COL].dropna(), bins=30, kde=True, ax=ax)
    ax.set_xlabel("Magnitude")
    st.pyplot(fig)

    if model_names:
        st.markdown("### 📈 Top models snapshot")
        metrics_df = format_metrics_table(model_info)
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
    else:
        st.info("No saved models found in saved_models/")

# -----------------------
# Page: PREDICT
# -----------------------
elif page == "Predict":
    st.header("🔮 Predict with a saved model")

    if not model_names:
        st.warning("No models available. Train and save models to 'saved_models' first.")
        st.stop()

    # select model (sidebar quick_model if set)
    selected_model = quick_model if quick_model else st.selectbox("Select a model", model_names)
    model_meta = model_info[selected_model]
    model_path = model_meta["model_file"]

    # show model card and metrics
    col1, col2 = st.columns([2,1])
    with col1:
        st.subheader(f"Model: {selected_model}")
        st.write("Trained at:", model_meta.get("trained_at"))
        st.write("Problem type:", model_meta.get("problem_type"))
    with col2:
        st.subheader("Metrics")
        st.json(model_meta.get("metrics"))

    # load pipeline
    try:
        pipeline = load_pipeline(model_path)
    except Exception as e:
        st.error(f"Failed to load model pipeline: {e}")
        st.stop()

    st.markdown("### ✍️ Input features")
    # layout inputs in two columns to be neat
    def input_for_col(col):
        if df[col].dtype in [np.float64, np.int64, np.int32, np.float32]:
            med = float(df[col].median()) if not df[col].isna().all() else 0.0
            min_v = float(df[col].min()) if not df[col].isna().all() else 0.0
            max_v = float(df[col].max()) if not df[col].isna().all() else med
            return st.number_input(f"{col}", value=med, min_value=min_v, max_value=max_v, format="%.6f")
        else:
            mode = str(df[col].mode().iloc[0]) if not df[col].mode().empty else ""
            # for long text fields, provide a selectbox of top categories
            top_vals = df[col].dropna().astype(str).value_counts().index.tolist()[:50]
            if len(top_vals) > 0:
                return st.selectbox(f"{col}", options=[mode] + top_vals)
            else:
                return st.text_input(f"{col}", value=mode)

    input_cols = st.columns(2)
    input_data = {}
    for i, colname in enumerate(feature_cols):
        with input_cols[i % 2]:
            val = input_for_col(colname)
            input_data[colname] = val

    # predict button
    if st.button("Predict"):
        X = pd.DataFrame([input_data])
        try:
            pred = pipeline.predict(X)
            pred_val = pred[0]
            st.success(f"Predicted {TARGET_COL}: **{pred_val:.4f}**")
            # Show probabilities if classifier
            model_obj = pipeline.named_steps.get("model", None)
            if model_obj is not None and hasattr(model_obj, "predict_proba"):
                try:
                    proba = pipeline.predict_proba(X)
                    st.write("Class probabilities:")
                    st.dataframe(pd.DataFrame(proba, columns=[f"prob_{i}" for i in range(proba.shape[1])]))
                except Exception:
                    pass

            # show small explanation section: actual vs predicted on test sample if available
            st.markdown("#### 🔍 Diagnostic charts")
            # Try to compute residuals if we have dataset and pipeline can predict on dataset
            try:
                sample_X = df[feature_cols].dropna().head(200)  # subset to keep quick
                sample_y = df[TARGET_COL].loc[sample_X.index]
                sample_pred = pipeline.predict(sample_X)
                fig, axes = plt.subplots(1,2, figsize=(12,4))
                axes[0].scatter(sample_y, sample_pred, alpha=0.6)
                axes[0].plot([sample_y.min(), sample_y.max()],[sample_y.min(), sample_y.max()], 'r--')
                axes[0].set_xlabel("Actual")
                axes[0].set_ylabel("Predicted")
                axes[0].set_title("Actual vs Predicted (sample)")

                residuals = sample_y - sample_pred
                sns.histplot(residuals, bins=25, ax=axes[1])
                axes[1].set_title("Residuals (sample)")
                st.pyplot(fig)
            except Exception as e:
                st.info(f"Could not produce diagnostic charts: {e}")

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# -----------------------
# Page: Compare Models
# -----------------------
elif page == "Compare Models":
    st.header("📊 Compare Models")
    if not model_names:
        st.warning("No models to compare.")
        st.stop()

    metrics_df = format_metrics_table(model_info).reset_index()
    st.subheader("Models performance table")
    st.dataframe(metrics_df, use_container_width=True)

    st.markdown("### Visual comparisons")
    # choose metric to compare
    numeric_metrics = [c for c in metrics_df.columns if metrics_df[c].dtype != "object" and c!="model"]
    metric_choice = st.selectbox("Choose metric to plot", options=numeric_metrics, index=0)
    fig, ax = plt.subplots(figsize=(10,4))
    sns.barplot(data=metrics_df, x="model", y=metric_choice, ax=ax)
    plt.xticks(rotation=45, ha='right')
    ax.set_title(f"Model comparison: {metric_choice}")
    st.pyplot(fig)

    # If regression, plot RMSE vs R2 scatter
    if set(["RMSE","R2"]).issubset(metrics_df.columns):
        fig, ax = plt.subplots(figsize=(8,5))
        sns.scatterplot(data=metrics_df, x="RMSE", y="R2", hue="model", s=120, legend=False)
        for i, r in metrics_df.iterrows():
            ax.text(r["RMSE"], r["R2"], r["model"], fontsize=9)
        ax.set_title("RMSE vs R2")
        st.pyplot(fig)

# -----------------------
# Page: Model Details
# -----------------------
elif page == "Model Details":
    st.header("🧾 Model Details & Feature Importance")
    if not model_names:
        st.warning("No models saved.")
        st.stop()

    selected_model = st.selectbox("Select model to inspect", model_names)
    meta = model_info[selected_model]
    st.subheader(selected_model)
    st.json(meta)

    model_path = meta["model_file"]
    try:
        pipeline = load_pipeline(model_path)
    except Exception as e:
        st.error(f"Failed to load model pipeline: {e}")
        st.stop()

    st.markdown("### Pipeline steps")
    if hasattr(pipeline, "named_steps"):
        for step_name, step in pipeline.named_steps.items():
            st.write(f"- **{step_name}**: `{type(step).__name__}`")
    else:
        st.write("Pipeline structure not available")

    # Feature importance (if supported)
    st.markdown("### Feature importance")
    model_obj = pipeline.named_steps.get("model", None)
    importance_shown = False
    if model_obj is not None:
        if hasattr(model_obj, "feature_importances_"):
            try:
                importances = model_obj.feature_importances_
                # map back to feature names after preprocessing:
                # we will attempt a crude mapping: use preprocessor to transform one sample and count columns
                try:
                    # get transformed feature names if onehot was used
                    preproc = pipeline.named_steps.get("preprocessor", None)
                    if preproc is not None and hasattr(preproc, "transform"):
                        X_sample = df[feature_cols].head(1)
                        Xt = preproc.transform(X_sample)
                        # build simple names (numeric + onehot encoded features count)
                        names = []
                        # numeric names
                        for c in num_cols:
                            names.append(c)
                        # for categorical, try to infer categories
                        for c in cat_cols:
                            # attempt to get categories from OneHotEncoder in transformer
                            try:
                                trans = preproc.named_transformers_.get("cat", None)
                                if trans is not None and hasattr(trans, "named_steps") and "onehot" in trans.named_steps:
                                    ohe = trans.named_steps["onehot"]
                                    # new categories names might exist on ohe
                                    cats = []
                                    if hasattr(ohe, "categories_"):
                                        cats = [f"{c}__{str(val)}" for val in ohe.categories_[0]]
                                        # Note: this assumes single categorical pipeline; if multiple, mapping may fail
                                    names.extend(cats)
                            except Exception:
                                # fallback
                                names.append(c)
                        # truncate or pad
                        n = min(len(importances), len(names))
                        feat_imp = pd.Series(importances[:n], index=names[:n]).sort_values(ascending=False)
                        fig, ax = plt.subplots(figsize=(8,5))
                        sns.barplot(x=feat_imp.values, y=feat_imp.index, ax=ax)
                        ax.set_title("Feature importances (top features)")
                        st.pyplot(fig)
                        importance_shown = True
                except Exception:
                    # fallback: just show raw importances
                    fig, ax = plt.subplots(figsize=(8,4))
                    sns.barplot(x=importances, y=np.arange(len(importances)), ax=ax)
                    st.pyplot(fig)
                    importance_shown = True
            except Exception as e:
                st.write("Could not compute feature_importances_: ", e)

        # permutation importance (slower but model-agnostic)
        if not importance_shown:
            st.markdown("Permutation importance (computes on small sample; may take a few seconds)")
            try:
                sample_X = df[feature_cols].dropna().head(200)
                sample_y = df[TARGET_COL].loc[sample_X.index]
                r = permutation_importance(pipeline, sample_X, sample_y, n_repeats=10, random_state=42, n_jobs=1)
                imp = pd.Series(r.importances_mean, index=feature_cols).sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8,6))
                sns.barplot(x=imp.values[:20], y=imp.index[:20], ax=ax)
                ax.set_title("Permutation importance (top 20)")
                st.pyplot(fig)
                importance_shown = True
            except Exception as e:
                st.write("Permutation importance failed:", e)

    if not importance_shown:
        st.info("No feature importance available for this model.")

# -----------------------
# Page: Data Explorer
# -----------------------
elif page == "Data Explorer":
    st.header("📂 Data Explorer")
    st.markdown("Explore dataset, filter, and download a sample.")

    st.subheader("Dataset preview")
    st.dataframe(df.head(200), use_container_width=True)

    st.subheader("Filter & stats")
    # allow simple filter on a numeric column
    num_filter = st.selectbox("Numeric column to filter", options=[None] + num_cols)
    if num_filter:
        mn = float(df[num_filter].min())
        mx = float(df[num_filter].max())
        r = st.slider(f"Filter {num_filter}", min_value=mn, max_value=mx, value=(mn, mx))
        mask = df[num_filter].between(r[0], r[1])
    else:
        mask = pd.Series([True]*len(df))

    # categorical filter
    cat_filter = st.selectbox("Categorical column to filter", options=[None] + cat_cols)
    if cat_filter:
        top = df[cat_filter].dropna().astype(str).value_counts().index.tolist()[:50]
        sel = st.multiselect(f"Choose {cat_filter} values", options=top, default=top[:5])
        if sel:
            mask = mask & df[cat_filter].astype(str).isin(sel)

    filtered = df[mask]
    st.write(f"Rows after filter: {filtered.shape[0]}")
    st.dataframe(filtered.head(200), use_container_width=True)

    st.markdown("### Download filtered data")
    buf = io.StringIO()
    filtered.to_csv(buf, index=False)
    st.download_button("Download CSV", buf.getvalue(), f"earthquake_filtered.csv", mime="text/csv")

# -----------------------
# Page: About
# -----------------------
elif page == "About":
    st.header("About this app")
    st.markdown("""
    **Earthquake ML Explorer** — multi-model UI for inspecting and using saved ML pipelines.
    - Models are loaded from `saved_models/model_metrics.json`.
    - Each model file should be a joblib-saved scikit-learn Pipeline with a `preprocessor` and `model` step.
    - This app provides prediction, diagnostics, model comparison, and dataset exploration.
    """)
    st.markdown("### Tips & next steps")
    st.write("""
    - Add a route to retrain models from the app (if you want autosave & retrain).  
    - For feature importance with complex preprocessing, consider using SHAP for better explanations.  
    - To deploy, use Streamlit Cloud, Heroku, or a Docker container.
    """)

# End of app
