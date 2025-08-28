# multiple_disease_app.py
# Multiple Disease Prediction – Streamlit App (with optional XGBoost)
# -------------------------------------------------------------
# Supports three datasets:
# 1) Parkinsons target: status (1=Parkinsons, 0=healthy)
# 2) Chronic Kidney Disease target: classification (ckd/notckd)
# 3) Indian Liver Patient target: Dataset (1=liver disease, 2=healthy)
#
# Tabs: Home (with prediction form), EDA, Modeling, Dashboard (accuracy comparison incl. XGBoost if available)
# -------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, RocCurveDisplay
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Optional XGBoost
HAS_XGB = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

st.set_page_config(page_title="Multiple Disease Prediction", layout="wide")

# ------------------------- Helpers -------------------------

@st.cache_data(show_spinner=False)
def load_default_dataset(key: str) -> pd.DataFrame:
    """
    Loads the default dataset for the given key. Uses raw strings for Windows paths.
    The liver dataset sometimes has bad formatting — we use engine='python' and io.StringIO to be robust.
    """
    try:
        if key == "Parkinsons":
            path = r"C:\Users\NITHISH\Desktop\Python projects\.venv\Multiple decision prediction\parkinsons - parkinsons.csv"
            df = pd.read_csv(path)
        elif key == "Kidney":
            path = r"C:\Users\NITHISH\Desktop\Python projects\.venv\Multiple decision prediction\kidney_disease - kidney_disease.csv"
            df = pd.read_csv(path)
        else:  # Liver dataset — attempt robust parsing
            path = r"C:\Users\NITHISH\Desktop\Python projects\.venv\Multiple decision prediction\indian_liver_patient - indian_liver_patient.csv"
            with open(path, "r", errors="ignore") as f:
                text = f.read()
            # Try normal CSV parse first, fall back to python engine if necessary
            try:
                df = pd.read_csv(io.StringIO(text))
            except Exception:
                df = pd.read_csv(io.StringIO(text), sep=",", engine="python")
        return df
    except Exception as e:
        st.error(f"Error loading dataset {key}: {e}")
        return pd.DataFrame()

def infer_target_and_cleanup(df: pd.DataFrame, ds_key: str):
    """
    Standardize target and do minimal cleaning for each dataset.
    """
    df = df.copy()
    target = None
    positive_label = None

    if ds_key == "Parkinsons":
        target = "status"
        positive_label = 1
        if target in df.columns:
            df[target] = pd.to_numeric(df[target], errors="coerce")
    elif ds_key == "Kidney":
        target = "classification"
        if target in df.columns:
            df[target] = df[target].astype(str).str.strip().str.lower()
            df[target] = df[target].map({"ckd": 1, "notckd": 0})
        positive_label = 1
        if "id" in df.columns:
            try:
                df.drop(columns=["id"], inplace=True)
            except Exception:
                pass
        # Convert columns to numeric where sensible
        for col in df.columns:
            if col == target:
                continue
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() > 0.2:
                df[col] = converted
    else:  # Liver
        target = "Dataset"
        if target in df.columns:
            df[target] = pd.to_numeric(df[target], errors="coerce")
            # In the liver dataset 1 = disease, 2 = healthy -> map 2 to 0
            df[target] = df[target].replace(2, 0)
        positive_label = 1
        if "Gender" in df.columns:
            df["Gender"] = df["Gender"].astype(str).str.strip().str.title()

    # Drop columns that are entirely empty
    df = df.dropna(axis=1, how="all")
    return df, target, positive_label

def split_features_target(df: pd.DataFrame, target: str):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y

def build_preprocessor(X: pd.DataFrame, scale_numeric=True, numeric_cols_override=None):
    if numeric_cols_override is None:
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    else:
        numeric_features = [c for c in numeric_cols_override if c in X.columns]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scale_numeric and len(numeric_features) > 0 else "passthrough")
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )
    return preprocessor, numeric_features, categorical_features

def model_factory(name: str, random_state: int = 42):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000)
    elif name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, random_state=random_state)
    elif name == "XGBoost" and HAS_XGB:
        return XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9, random_state=random_state,
            use_label_encoder=False, eval_metric="logloss"
        )
    else:
        return LogisticRegression(max_iter=2000)

def compute_metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_proba) if (y_proba is not None and len(np.unique(y_true)) == 2) else np.nan
    return acc, prec, rec, f1, roc

def correlation_feature_importance(df: pd.DataFrame, target: str):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target not in numeric_cols:
        return pd.Series(dtype=float)
    corr = df[numeric_cols].corr(numeric_only=True)[target].drop(labels=[target])
    return corr.abs().sort_values(ascending=False)

# ------------------------- Sidebar -------------------------

st.sidebar.title("⚙️ Controls")

dataset_key = st.sidebar.selectbox(
    "Choose Dataset",
    options=["Parkinsons", "Kidney", "Liver"]
)

uploaded = st.sidebar.file_uploader(
    "Or upload your own CSV for the selected dataset (optional)",
    type=["csv"]
)

test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
scale_numeric = st.sidebar.checkbox("Scale Numeric Features", value=True)

# Include XGBoost in selection if available
model_options = ["Logistic Regression", "Random Forest"]
if HAS_XGB:
    model_options.append("XGBoost")

model_name = st.sidebar.selectbox("Model", model_options)
random_state = st.sidebar.number_input("Random State", min_value=0, value=42, step=1)

# ------------------------- Load Data -------------------------

# If user uploaded a file, read it; else read default dataset
if uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception:
        # try python engine fallback
        uploaded.seek(0)
        df_raw = pd.read_csv(uploaded, engine="python")
else:
    df_raw = load_default_dataset(dataset_key)

df, target_col, positive_label = infer_target_and_cleanup(df_raw, dataset_key)
st.sidebar.success(f"Target: {target_col} | Positive Label: {positive_label}")

# ------------------------- Tabs -------------------------

tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "🔍 EDA", "🤖 Modeling", "📊 Dashboard"])

# ------------------------- Home (with prediction) -------------------------

with tab1:
    st.title("Multiple Disease Prediction")
    st.write("Switch datasets from the sidebar. You can also upload your own CSV here. Use the form below to enter feature values and get a prediction.")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(25), use_container_width=True)
    with c2:
        st.metric("Rows", f"{df.shape[0]}")
        st.metric("Columns", f"{df.shape[1]}")
    with c3:
        miss_pct = (df.isna().sum().sum() / (df.shape[0]*df.shape[1])) * 100 if df.size else 0
        st.metric("Missing (%)", f"{miss_pct:.2f}%")

    st.markdown("---")
    st.subheader("🔮 Predict Disease (Enter features)")

    # Build a quick model on the chosen dataset to use for live prediction.
    # We keep preprocessing consistent with Modeling tab.
    if df.shape[0] == 0 or target_col not in df.columns:
        st.info("Dataset not loaded or target column missing. Upload valid CSV or choose another dataset.")
    else:
        X_all, y_all = split_features_target(df, target_col)
        # Create preprocessor based on present columns (scale_numeric from sidebar)
        preprocessor_home, numeric_cols_home, cat_cols_home = build_preprocessor(X_all, scale_numeric=scale_numeric)

        # Train a small model (use model_name from sidebar) for prediction on the Home page.
        try:
            model_home = model_factory(model_name, random_state=random_state)
            pipe_home = Pipeline([("pre", preprocessor_home), ("model", model_home)])
            # Use stratify if possible
            strat = y_all if len(np.unique(y_all)) > 1 and len(y_all) > 10 else None
            if strat is not None:
                Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
            else:
                Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
            with st.spinner("Training internal model for live prediction..."):
                pipe_home.fit(Xtr, ytr)
        except Exception as e:
            st.error(f"Could not train internal prediction model: {e}")
            pipe_home = None

        # Build input form dynamically
        if pipe_home is not None:
            st.write("Enter the feature values below. (Default values are dataset mean or first category.)")
            user_vals = {}
            cols = X_all.columns.tolist()
            for col in cols:
                if col in numeric_cols_home:
                    col_series = X_all[col].dropna().astype(float)
                    try:
                        min_v = float(col_series.min())
                        max_v = float(col_series.max())
                        mean_v = float(col_series.mean())
                    except Exception:
                        min_v, max_v, mean_v = 0.0, 1.0, 0.5
                    user_vals[col] = st.number_input(label=f"{col}", min_value=min_v, max_value=max_v, value=mean_v, format="%.4f")
                else:
                    # categorical
                    options = list(X_all[col].dropna().unique())
                    if len(options) == 0:
                        options = [""]
                    user_vals[col] = st.selectbox(label=f"{col}", options=options)

            if st.button("Predict"):
                input_df = pd.DataFrame([user_vals])
                try:
                    pred = pipe_home.predict(input_df)[0]
                    proba = None
                    if hasattr(pipe_home.named_steps["model"], "predict_proba"):
                        proba = pipe_home.predict_proba(input_df)[0]
                        # If binary, show prob for positive_label class when available
                        if proba.shape[0] == 2:
                            prob_pos = proba[1]
                        else:
                            # multiclass: attempt to map positive_label index
                            prob_pos = np.max(proba)
                    elif hasattr(pipe_home.named_steps["model"], "decision_function"):
                        score = pipe_home.decision_function(input_df)
                        # map to 0..1
                        smin, smax = score.min(), score.max()
                        prob_pos = (score - smin) / (smax - smin + 1e-9)
                        prob_pos = float(prob_pos)
                    else:
                        prob_pos = None

                    if pred == positive_label:
                        st.success(f"⚠️ Prediction: **Disease Detected** (label={int(pred)})")
                    else:
                        st.success(f"✅ Prediction: **No Disease Detected** (label={int(pred)})")

                    if prob_pos is not None:
                        st.info(f"Predicted probability/confidence for positive class: {float(prob_pos):.3f}")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# ------------------------- EDA -------------------------

with tab2:
    st.header("Exploratory Data Analysis")
    if df.shape[0] == 0:
        st.info("No data loaded.")
    else:
        # Missing values bar
        st.subheader("Missing Values by Column")
        mv = df.isna().sum().sort_values(ascending=False)
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        mv.plot(kind='bar', ax=ax1)
        ax1.set_title("Missing values per column")
        ax1.set_ylabel("Count")
        st.pyplot(fig1, use_container_width=True)

        # Numeric distributions
        st.subheader("Numeric Feature Distributions")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) > 0:
            selected_num = st.multiselect("Select numeric columns to visualize", num_cols, default=num_cols[:4])
            for col in selected_num:
                fig, ax = plt.subplots(figsize=(6, 3))
                sns.histplot(df[col].dropna(), kde=True, ax=ax)
                ax.set_title(f"Distribution of {col}")
                st.pyplot(fig, use_container_width=True)
        else:
            st.info("No numeric columns detected.")

        # Categorical counts
        st.subheader("Categorical Feature Counts")
        cat_cols = [c for c in df.columns if c not in num_cols and c != target_col]
        if len(cat_cols) > 0:
            selected_cat = st.multiselect("Select categorical columns", cat_cols, default=cat_cols[:2])
            for col in selected_cat:
                fig, ax = plt.subplots(figsize=(6, 3))
                df[col].astype(str).value_counts(dropna=False).head(20).plot(kind="bar", ax=ax)
                ax.set_title(f"Counts for {col}")
                ax.set_ylabel("Count")
                st.pyplot(fig, use_container_width=True)
        else:
            st.info("No categorical columns detected.")

        # Correlation heatmap (numeric)
        st.subheader("Correlation Heatmap (numeric)")
        if len(num_cols) > 1:
            corr = df[num_cols].corr(numeric_only=True)
            fig2, ax2 = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax2)
            ax2.set_title("Correlation Heatmap")
            st.pyplot(fig2, use_container_width=True)
        else:
            st.info("Not enough numeric columns for a heatmap.")

        # Pairwise scatter (sampled)
        st.subheader("Pairwise Scatter (sampled)")
        sample_df = df.sample(min(200, len(df)), random_state=42)
        if len(num_cols) >= 2:
            sel_pair = st.multiselect("Select up to 3 numeric columns for pairplot", num_cols, default=num_cols[:3])
            if len(sel_pair) >= 2:
                fig3 = sns.pairplot(sample_df[sel_pair], corner=True)
                st.pyplot(fig3.fig, use_container_width=True)
            else:
                st.info("Pick at least 2 columns.")
        else:
            st.info("Need ≥2 numeric columns.")

# ------------------------- Modeling -------------------------

with tab3:
    st.header("Train & Evaluate Models")
    if df.shape[0] == 0 or target_col not in df.columns:
        st.info("Dataset not loaded or missing target. Upload valid CSV or choose another dataset.")
    else:
        X, y = split_features_target(df, target_col)

        # Preprocessor and optional correlation-based selection (numeric)
        preprocessor, numeric_features, categorical_features = build_preprocessor(X, scale_numeric=scale_numeric)

        st.subheader("Correlation-based Feature Importance (numeric only)")
        corr_importance = correlation_feature_importance(df, target_col)
        if corr_importance.empty:
            st.info("Target not numeric or insufficient numeric numeric features for correlation-based selection.")
            numeric_cols_selected = None
        else:
            st.dataframe(corr_importance.rename("abs(corr)").to_frame(), use_container_width=True)
            top_k = st.slider("Select number of top correlated features to keep (applied to numeric set)",
                              min_value=1, max_value=max(1, len(corr_importance)), value=min(10, len(corr_importance)))
            top_num_features = corr_importance.head(top_k).index.tolist()
            numeric_cols_selected = top_num_features
            # rebuild preprocessor constrained to top numeric features
            preprocessor, numeric_features, categorical_features = build_preprocessor(X, scale_numeric=scale_numeric, numeric_cols_override=numeric_cols_selected)

        # Train-test split
        stratify_arg = y if len(np.unique(y)) > 1 and len(y) > 10 else None
        if stratify_arg is not None:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

        # Build pipeline
        clf = model_factory(model_name, random_state=random_state)
        pipe = Pipeline(steps=[("pre", preprocessor), ("model", clf)])

        # Fit
        with st.spinner("Training model..."):
            try:
                pipe.fit(X_train, y_train)
            except Exception as e:
                st.error(f"Training failed: {e}")
                pipe = None

        if pipe is not None:
            # Predict
            y_pred = pipe.predict(X_test)
            # Probabilities for ROC-AUC if available
            y_proba = None
            if hasattr(pipe.named_steps["model"], "predict_proba"):
                try:
                    y_proba = pipe.predict_proba(X_test)[:, 1]
                except Exception:
                    y_proba = None
            elif hasattr(pipe.named_steps["model"], "decision_function"):
                scores = pipe.decision_function(X_test)
                smin, smax = scores.min(), scores.max()
                y_proba = (scores - smin) / (smax - smin + 1e-9)

            # Metrics
            acc, prec, rec, f1, roc = compute_metrics(y_test, y_pred, y_proba)
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{acc:.3f}")
            c2.metric("Precision", f"{prec:.3f}")
            c3.metric("Recall", f"{rec:.3f}")
            c4.metric("F1-Score", f"{f1:.3f}")
            c5.metric("ROC-AUC", f"{roc:.3f}" if not np.isnan(roc) else "—")

            # Confusion matrix
            st.subheader("Confusion Matrix")
            try:
                cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            except Exception:
                cm = confusion_matrix(y_test, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm,
                        xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
            ax_cm.set_title("Confusion Matrix")
            st.pyplot(fig_cm, use_container_width=True)

            # ROC Curve
            if y_proba is not None and len(np.unique(y_test)) == 2:
                st.subheader("ROC Curve")
                fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
                RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax_roc)
                ax_roc.set_title("ROC Curve")
                st.pyplot(fig_roc, use_container_width=True)

            st.caption("Tip: Try switching models, toggling scaling, and adjusting test size from the sidebar.")

# ------------------------- Dashboard -------------------------

with tab4:
    st.header("Interactive Dashboard")
    if df.shape[0] == 0 or target_col not in df.columns:
        st.info("No dataset loaded for dashboard metrics.")
    else:
        # KPIs
        k1, k2, k3 = st.columns(3)
        k1.metric("Rows", f"{df.shape[0]}")
        k2.metric("Columns", f"{df.shape[1]}")
        k3.metric("Numeric Columns", f"{df.select_dtypes(include=[np.number]).shape[1]}")

        # Target Balance
        st.subheader("Target Balance")
        fig_tb, ax_tb = plt.subplots(figsize=(4, 3))
        df[target_col].value_counts(dropna=False).plot(kind="bar", ax=ax_tb)
        ax_tb.set_title("Target Distribution")
        ax_tb.set_ylabel("Count")
        st.pyplot(fig_tb, use_container_width=True)

        # Accuracy comparison across algorithms
        st.subheader("Model Accuracy Comparison (LR / RF" + ("/ XGBoost" if HAS_XGB else "") + ")")
        X_dash, y_dash = split_features_target(df, target_col)
        preprocessor_dash, _, _ = build_preprocessor(X_dash, scale_numeric=scale_numeric)

        # Train-test split for dashboard comparison
        try:
            Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(X_dash, y_dash, test_size=0.2, random_state=42, stratify=y_dash)
        except Exception:
            Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(X_dash, y_dash, test_size=0.2, random_state=42)

        model_list = ["Logistic Regression", "Random Forest"]
        if HAS_XGB:
            model_list.append("XGBoost")

        acc_results = {}
        for m in model_list:
            try:
                m_clf = model_factory(m, random_state=42)
                m_pipe = Pipeline([("pre", preprocessor_dash), ("model", m_clf)])
                m_pipe.fit(Xtr_d, ytr_d)
                preds = m_pipe.predict(Xte_d)
                acc_results[m] = accuracy_score(yte_d, preds)
            except Exception as e:
                acc_results[m] = 0.0
                st.write(f"Could not evaluate {m}: {e}")

        fig_acc, ax_acc = plt.subplots(figsize=(6, 4))
        pd.Series(acc_results).plot(kind="bar", ax=ax_acc)
        ax_acc.set_ylim(0, 1)
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_title("Model Accuracy Comparison")
        st.pyplot(fig_acc, use_container_width=True)

        st.markdown("---")
        st.subheader("Top |corr(target)| Features (numeric)")
        corr_importance = correlation_feature_importance(df, target_col)
        if not corr_importance.empty:
            fig_ci, ax_ci = plt.subplots(figsize=(6, 3))
            corr_importance.head(10).iloc[::-1].plot(kind="barh", ax=ax_ci)
            ax_ci.set_title("Top 10 |correlation| with target")
            st.pyplot(fig_ci, use_container_width=True)
        else:
            st.info("Correlation not available (target not numeric or insufficient numeric features).")

        st.markdown("---")
        st.info("Use the **Home** tab to enter features and predict. Use **EDA** for analysis and **Modeling** to train/evaluate models interactively.")

# End of file
