# app_modern_final.py

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------
# CONFIG (unchanged)
# -----------------------
ARTIFACT = "denial_ensemble.pkl"
TRAIN_PATH = r"C:\\Ankit Singh\\Program2\\Denial3.xlsx"

st.set_page_config(page_title="GEN AI: Analytics Dashboard", layout="wide")

# -----------------------
# Helper functions (logic preserved)
# -----------------------
@st.cache_data(show_spinner=True)
def load_artifact(path):
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data(show_spinner=True)
def load_training_file(path):
    if not os.path.exists(path):
        return None
    try:
        if str(path).lower().endswith(".csv"):
            return pd.read_csv(path)
        else:
            return pd.read_excel(path)
    except Exception:
        return None

def build_pattern_col(df):
    df = df.copy()
    for c in ["Payer","Primary Provider","Policy Type","CPT"]:
        if c not in df.columns:
            df[c] = "Unknown"
    return (df["Payer"].astype(str)+" | "+df["Primary Provider"].astype(str)+" | "+
            df["Policy Type"].astype(str)+" | CPT:"+df["CPT"].astype(str))

def compute_patterns(df, target_col, reason_col="CARC Description", top_n=200):
    d = df.copy()
    d["Pattern"] = build_pattern_col(d)
    if target_col not in d.columns:
        d[target_col] = d.get("Denial Category", "Unknown")
    d[target_col] = d[target_col].astype(str).fillna("Unknown")
    agg = d.groupby(["Pattern", target_col]).size().reset_index(name="Count").sort_values("Count", ascending=False)
    tot = agg["Count"].sum() if not agg.empty else 1
    agg["Probability (%)"] = np.round((agg["Count"]/tot)*100,2)
    agg["Denial Reason"] = ""
    if reason_col in d.columns:
        reason_map = d.groupby("Pattern")[reason_col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A").to_dict()
        agg["Denial Reason"] = agg["Pattern"].map(reason_map).fillna("N/A")
    agg = agg.rename(columns={target_col:"Denial Category"})
    return agg.head(top_n)

def top_by_category(df, category_col, target_col="Denial Category", top_n=10):
    if category_col not in df.columns:
        return pd.DataFrame()
    if target_col not in df.columns:
        candidates = [c for c in df.columns if "Denial" in c]
        if candidates:
            target_col = candidates[0]
        else:
            return pd.DataFrame()
    agg = df.groupby([category_col, target_col]).size().reset_index(name="Count").sort_values("Count", ascending=False)
    agg["% of Total"] = np.round((agg["Count"]/agg["Count"].sum())*100,2)
    return agg.head(top_n)

def service_date_trend_df(df, date_col="Service Date", category_col="Denial Category"):
    d = df.copy()
    if date_col not in d.columns:
        return pd.DataFrame()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    if d[date_col].dropna().empty:
        return pd.DataFrame()
    if category_col not in d.columns:
        cand = next((c for c in d.columns if "Denial" in c), None)
        if cand:
            category_col = cand
        else:
            d["Denial Category"] = "Unknown"
            category_col = "Denial Category"
    d[category_col] = d[category_col].astype(str)
    trend = d.dropna(subset=[date_col]).groupby([pd.Grouper(key=date_col, freq="M"), category_col]).size().reset_index(name="Count")
    trend = trend.rename(columns={date_col:"Service Date"})
    return trend

def generate_summary(hist_df=None, pred_df=None):
    summary = []
    if hist_df is not None and not hist_df.empty and "Denial Category" in hist_df.columns:
        top_hist = (hist_df["Denial Category"].value_counts(normalize=True).head(3)*100).round(1)
        summary.append("Historically, top denial categories were: " + ", ".join([f"{k} ({v}%)" for k,v in top_hist.items()]))
    if pred_df is not None and not pred_df.empty and "Predicted Denial" in pred_df.columns:
        top_pred = (pred_df["Predicted Denial"].value_counts(normalize=True).head(3)*100).round(1)
        summary.append("Predicted top denial categories are: " + ", ".join([f"{k} ({v}%)" for k,v in top_pred.items()]))
    if hist_df is not None and pred_df is not None and not hist_df.empty and not pred_df.empty:
        overl = set(hist_df["Denial Category"].unique() if "Denial Category" in hist_df.columns else []) & set(pred_df["Predicted Denial"].unique() if "Predicted Denial" in pred_df.columns else [])
        summary.append(f"Overlap between historical and predicted denial categories: {len(overl)} categories.")
    return "\n".join(summary) if summary else "Not enough data to generate summary."

# -----------------------
# Load artifacts & training data
# -----------------------

if "artifacts" not in st.session_state:
    st.session_state["artifacts"] = load_artifact(ARTIFACT)
artifacts = st.session_state["artifacts"]

if "training_df" not in st.session_state:
    st.session_state["training_df"] = load_training_file(TRAIN_PATH)
training_df = st.session_state["training_df"]


# -----------------------
# Sidebar: NAV at top, then uploader, then theme toggle
# - Deep navy gradient background
# - White label text and hover highlight
# -----------------------

# Base CSS: sidebar gradient, radio label color white, hover effect, and layout tweaks
base_sidebar_css = """
<style>
/* Sidebar gradient and padding */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#08192b 0%, #0d3b66 50%, #144d7a 100%);
  color: #ffffff;
  padding: 1rem 0.75rem;
  border-radius: 8px;
}

/* Make radio labels white and larger for visibility */
section[data-testid="stSidebar"] div[role="radiogroup"] label,
section[data-testid="stSidebar"] label {
  color: #ffffff !important;
  font-weight: 600;
  font-size: 15px;
}

/* Hover effect for the radio options (lighten background on hover) */
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(255,255,255,0.06);
  border-radius: 6px;
  cursor: pointer;
}

/* Style for the file uploader area inside sidebar */
section[data-testid="stSidebar"] .stFileUploader > div {
  background: transparent;
  color: #ffffff;
}

/* Tidy up small components */
section[data-testid="stSidebar"] .stSelectbox, 
section[data-testid="stSidebar"] .stDownloadButton {
  color: #ffffff;
}

/* Main content container spacing */
main .block-container {
  padding-top: 10px;
  padding-left: 20px;
  padding-right: 20px;
}
</style>
"""

st.markdown(base_sidebar_css, unsafe_allow_html=True)

# Sidebar content ordering: NAV -> Uploader -> Theme toggle
st.sidebar.empty()  # keep top clean (we'll add content below)

st.markdown(
    """
    <style>
    /* Change radio button labels in sidebar to white */
    .css-1d391kg .stRadio > label {
        color: white;
    }
    /* Optional: make sidebar background dark to see white text */
    [data-testid="stSidebar"] {
        background-color: #0d1117;
    }
    </style>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "",
    [
        "🏠 Overview Dashboard",
        "📈 Predict Denial Trends",
        "⚖️ Compare Denials by Group",
        "📋 Summary Insights",
    ],
    index=0,
    label_visibility="collapsed"
)

st.write(f"You selected: {page}")

# Uploader placed directly below navigation
st.sidebar.markdown("---")
st.sidebar.markdown("**Upload Data (optional)**")
uploaded = st.sidebar.file_uploader(
    "Upload CSV / Excel for prediction",
    type=["csv", "xlsx"],
    label_visibility="collapsed"
)
if uploaded:
    df_upload = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
else:
    df_upload = None

# Theme toggle below uploader
st.sidebar.markdown("---")
theme_choice = st.sidebar.selectbox("Theme", ["Light", "Modern"], index=0, help="Choose display theme for main area")

# Apply main area background based on theme
if theme_choice == "Light":
    main_css = """
    <style>
    /* Light theme: white background */
    main .block-container {
      background: #ffffff;
      border-radius: 8px;
    }
    </style>
    """
else:
    # Modern theme: soft blue-gray gradient
    main_css = """
    <style>
    /* Modern theme: subtle blue-gray gradient for main area */
    main .block-container {
      background: linear-gradient(180deg, #f3f6fa 0%, #e9eef5 50%, #e2e8ef 100%);
      border-radius: 8px;
    }
    </style>
    """

st.markdown(main_css, unsafe_allow_html=True)

# Sidebar friendly notices (user-facing)
if artifacts is None:
    st.sidebar.error("Model not found — predictions will be unavailable.")
if training_df is None:
    st.sidebar.warning("Training data not found — historical insights will be limited.")

# Ensure prediction session holder exists
if "predicted_df" not in st.session_state:
    st.session_state["predicted_df"] = None

# -----------------------
# Welcome message (user-friendly)
# -----------------------
st.title("🏥 Denial Analytics Dashboard")
st.caption("Welcome — pick a page from the menu at left. Upload a file below the menu to run predictions.")

# -----------------------
# PAGE: Overview Dashboard (identical logic to original Historical tab)
# -----------------------
if page == "🏠 Overview Dashboard":
    st.markdown("<h2 style='color:white;'>🏠 Overview Dashboard</h2>", unsafe_allow_html=True)
    st.write("Explore historical denial distributions and trends from the training data. Use the controls below to slice data by payer, provider, CPT or policy type.")

    if training_df is None:
        st.info("Training data is not available. Upload a training file at the path configured on the server to view historical insights.")
    else:
        # KPI cards
        total_records = len(training_df)
        avg_denial_pct = None
        if "Denied Amount" in training_df.columns and "Charge Amount" in training_df.columns:
            denom = training_df["Charge Amount"].replace(0, np.nan).fillna(1).sum()
            avg_denial_pct = np.round(training_df["Denied Amount"].sum() / denom * 100, 2)
        else:
            avg_denial_pct = np.nan

        most_common_category = training_df["Denial Category"].mode().iloc[0] if "Denial Category" in training_df.columns else "N/A"
        most_freq_payer = training_df["Payer"].mode().iloc[0] if "Payer" in training_df.columns else "N/A"

        card_html = """<div style="
            background: linear-gradient(135deg, #ffffff, #f1f7ff);
            padding: 14px;
            border-radius: 12px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.08);
            text-align: center;
            ">
            <div style="font-size:18px;color:#0d3b66">{title}</div>
            <div style="font-size:20px; font-weight:700; margin-top:6px; color:#1e1e1e">{value}</div>
        </div>"""

        c1, c2, c3 = st.columns([1,1,1])
        with c1:
            st.markdown(card_html.format(title="Total Records", value=f"{total_records:,}"), unsafe_allow_html=True)
        with c2:
            val = f"{avg_denial_pct}%" if not pd.isna(avg_denial_pct) else "N/A"
            st.markdown(card_html.format(title="Avg Denial % (est.)", value=val), unsafe_allow_html=True)
        with c3:
            st.markdown(card_html.format(title="Top Denial Category", value=most_common_category), unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("Overall Historical Denial Distribution")
        if "Denial Category" in training_df.columns:
            vc = training_df["Denial Category"].value_counts().reset_index()
            vc.columns = ["Denial Category", "Count"]
            fig = px.bar(vc.head(15), x="Denial Category", y="Count", color="Denial Category", template="plotly_white")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No 'Denial Category' column found in the training data.")

        st.markdown("---")
        st.subheader("Explore Top Denial Patterns")
        slicer = st.radio("Choose dimension to view top results:", ["Payer", "Primary Provider", "CPT", "Policy Type", "Overall Pattern"], horizontal=True)

        if slicer != "Overall Pattern":
            if slicer in training_df.columns:
                df_top = top_by_category(training_df, slicer)
                if not df_top.empty:
                    st.dataframe(df_top.head(15))
                else:
                    st.info("No top results found for this selection.")
            else:
                st.info(f"The '{slicer}' column is not present in the training data.")
        else:
            targ = "Denial Category" if "Denial Category" in training_df.columns else next((c for c in training_df.columns if "Denial" in c), None)
            if targ:
                patt = compute_patterns(training_df, target_col=targ, reason_col="CARC Description", top_n=200)
                if not patt.empty:
                    st.dataframe(patt[["Pattern","Denial Category","Denial Reason","Probability (%)","Count"]].head(50))
                else:
                    st.info("No overall patterns available.")
            else:
                st.info("No denial category column found to compute overall patterns.")

        st.markdown("---")
        st.subheader("Service Date Trend — Historical")
        if "Service Date" in training_df.columns:
            t_hist = service_date_trend_df(training_df)
            if not t_hist.empty:
                pivot = t_hist.pivot(index="Service Date", columns="Denial Category", values="Count").fillna(0)
                st.line_chart(pivot)
            else:
                st.info("No valid Service Date values available for trend.")
        else:
            st.info("No 'Service Date' column found in the training data.")

# -----------------------
# PAGE: Predict Denial Trends (identical logic to original Predict tab)
# -----------------------
elif page == "📈 Predict Denial Trends":
    st.markdown("<h2 style='color:white;'>📈 Predict Denial Trends</h2>", unsafe_allow_html=True)
    st.write("Upload a dataset in the sidebar to get model predictions. After predictions are generated you can review flagged records and download the full results.")

    if df_upload is None:
        st.info("No file uploaded. Use the 'Upload Data' control in the sidebar to add a dataset for prediction.")
    else:
        if artifacts is None:
            st.error("Model artifact not found — cannot make predictions.")
        else:
            model = artifacts["model"]
            te = artifacts.get("te", None)
            le = artifacts.get("le", None)
            feats = artifacts["features"]

            df_proc = df_upload.copy()

            # --- Strip column names to avoid hidden spaces ---
            df_proc.columns = df_proc.columns.str.strip()

            # --- Convert date columns if they exist ---
            date_cols = ["Service Date", "Denial Posting Date", "Bill Date"]
            for d in date_cols:
                if d in df_proc.columns:
                    df_proc[d] = pd.to_datetime(df_proc[d], errors="coerce")

            # --- Recreate engineered features conditionally ---
            df_proc["days_to_denial"] = (
                (df_proc["Denial Posting Date"] - df_proc["Service Date"]).dt.days
                if "Service Date" in df_proc.columns and "Denial Posting Date" in df_proc.columns
                else np.nan
            )

            df_proc["billing_delay"] = (
                (df_proc["Bill Date"] - df_proc["Service Date"]).dt.days
                if "Bill Date" in df_proc.columns and "Service Date" in df_proc.columns
                else np.nan
            )

            df_proc["denial_percent"] = (
                df_proc["Denied Amount"].fillna(0) / df_proc["Charge Amount"].replace(0, np.nan).fillna(1)
                if "Denied Amount" in df_proc.columns and "Charge Amount" in df_proc.columns
                else np.nan
            )

            df_proc["Provider_CPT"] = (
                df_proc["Primary Provider"].astype(str) + "_" + df_proc["CPT"].astype(str)
                if "Primary Provider" in df_proc.columns and "CPT" in df_proc.columns
                else np.nan
            )

            df_proc["Payer_CPT"] = (
                df_proc["Payer"].astype(str) + "_" + df_proc["CPT"].astype(str)
                if "Payer" in df_proc.columns and "CPT" in df_proc.columns
                else np.nan
            )

            # --- Identify categorical columns that exist ---
            cat_cols = [
                c for c in ["CPT", "Provider_CPT", "Payer_CPT", "Payer", "Primary Provider", "Policy Type"]
                if c in df_proc.columns
            ]

            # --- Apply target encoder if available ---
            if te is not None and cat_cols:
                try:
                    df_proc[cat_cols] = te.transform(df_proc[cat_cols])
                except Exception as e:
                    st.warning(f"⚠️ Encoding failed: {e}")
            else:
                if not cat_cols:
                    st.warning("⚠️ No categorical columns available for encoding.")
                else:
                    st.warning("⚠️ No target encoder found in model artifact — predictions may be inaccurate.")

            # --- Ensure all expected features exist ---
            for f in feats:
                if f not in df_proc.columns:
                    df_proc[f] = np.nan

            # --- Final feature alignment ---
            df_proc = df_proc[feats].apply(pd.to_numeric, errors="coerce").fillna(0)

            # --- Make predictions ---
            try:
                probs = model.predict_proba(df_proc)
                idx = np.argmax(probs, axis=1)
                preds = le.inverse_transform(idx) if le is not None else idx
                df_upload["Predicted Denial"] = preds
                df_upload["Prediction Confidence (%)"] = np.round(np.max(probs, axis=1) * 100, 2)
                st.session_state["predicted_df"] = df_upload

                # --- KPI cards ---
                total_records = len(df_upload)
                high_risk = np.sum(df_upload["Prediction Confidence (%)"] > 80)
                high_risk_pct = np.round(high_risk / total_records * 100, 2) if total_records > 0 else 0
                top_pred = df_upload["Predicted Denial"].mode().iloc[0] if not df_upload.empty else "N/A"

                card_html = """<div style="
                    background: linear-gradient(135deg, #ffffff, #f1f7ff);
                    padding: 14px;
                    border-radius: 12px;
                    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
                    text-align: center;
                    ">
                    <div style="font-size:18px;color:#0d3b66">{title}</div>
                    <div style="font-size:20px; font-weight:700; margin-top:6px; color:#1e1e1e">{value}</div>
                </div>"""

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(card_html.format(title="Total Records", value=f"{total_records:,}"), unsafe_allow_html=True)
                with c2:
                    st.markdown(card_html.format(title="High-Risk Predictions (>80%)", value=f"{high_risk_pct}%"), unsafe_allow_html=True)
                with c3:
                    st.markdown(card_html.format(title="Top Predicted Denial", value=top_pred), unsafe_allow_html=True)

                st.markdown("---")
                st.subheader("Predicted Denial Category Distribution")
                vc_pred = df_upload["Predicted Denial"].value_counts().reset_index()
                vc_pred.columns = ["Predicted Denial", "Count"]
                fig_pred = px.bar(vc_pred, x="Predicted Denial", y="Count", color="Predicted Denial", template="plotly_white")
                fig_pred.update_layout(showlegend=False)
                st.plotly_chart(fig_pred, use_container_width=True)

                st.markdown("---")
                st.subheader("Prediction Confidence Distribution")
                fig_conf = px.histogram(df_upload, x="Prediction Confidence (%)", nbins=20, template="plotly_white")
                st.plotly_chart(fig_conf, use_container_width=True)

                st.markdown("---")
                st.subheader("Explore Flagged Predictions")
                selected_type = st.selectbox("Filter by Predicted Denial Category", ["All"] + sorted(df_upload["Predicted Denial"].unique().tolist()))
                filtered_df = df_upload if selected_type == "All" else df_upload[df_upload["Predicted Denial"] == selected_type]
                st.dataframe(filtered_df.head(20))

                # --- Download button ---
                st.download_button(
                    "📥 Download Full Flagged Dataset",
                    data=df_upload.to_csv(index=False).encode("utf-8"),
                    file_name="flagged_predictions.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# -----------------------
# PAGE: Compare Denials by Group (identical logic to original Compare tab)
# -----------------------
elif page == "⚖️ Compare Denials by Group":
    st.markdown("<h2 style='color:white;'>⚖️ Compare Denials by Group</h2>", unsafe_allow_html=True)
    st.write("Compare historical denial shares against model predictions to identify gaps or shifts in categories.")

    pred_df = st.session_state.get("predicted_df", None)
    if pred_df is None:
        st.info("No predicted dataset available. Run predictions on the 'Predict Denial Trends' page first.")
    elif training_df is None:
        st.info("Training data missing — historical comparison unavailable.")
    else:
        hist_top = training_df["Denial Category"].value_counts(normalize=True)*100 if "Denial Category" in training_df.columns else pd.Series()
        pred_top = pred_df["Predicted Denial"].value_counts(normalize=True)*100 if "Predicted Denial" in pred_df.columns else pd.Series()
        comp = pd.DataFrame({"Historical (%)": hist_top, "Predicted (%)": pred_top}).fillna(0)
        if not comp.empty:
            st.dataframe(comp.sort_values("Predicted (%)", ascending=False).head(20))
            st.bar_chart(comp.fillna(0))
        else:
            st.info("No comparable categories available between historical and predicted data.")

# -----------------------
# PAGE: Summary Insights (identical logic to original Summary tab)
# -----------------------
elif page == "📋 Summary Insights":
    st.markdown("<h2 style='color:white;'>📋 Summary Insights</h2>", unsafe_allow_html=True)
    st.write("Summary of key historical and predicted findings. Make sure you have both training data and a predicted file available to get a full summary.")

    # Try to find historical dataframe
    hist_df = None
    try:
        if 'training_df' in globals() and training_df is not None:
            hist_df = training_df
    except Exception:
        hist_df = None

    if hist_df is None:
        hist_df = st.session_state.get("training_df", None)
    if hist_df is None:
        hist_df = st.session_state.get("uploaded_training", None)
    if hist_df is None:
        hist_df = st.session_state.get("training_file", None)

    # Try to find predicted dataframe
    pred_df = st.session_state.get("predicted_df", None)
    if pred_df is None:
        try:
            if 'df_upload' in globals() and df_upload is not None and "Predicted Denial" in df_upload.columns:
                pred_df = df_upload
        except Exception:
            pred_df = None
    if pred_df is None:
        pred_df = st.session_state.get("predicted_full", None)
    if pred_df is None:
        pred_df = st.session_state.get("predicted_output", None)

    # Validate availability
    if hist_df is None or pred_df is None or hist_df.empty or pred_df.empty:
        st.info("Please ensure both historical training data and a predicted dataset are available to generate a full summary. "
                "Upload a dataset and run predictions to proceed.")
    else:
        hist = hist_df.copy()
        pred = pred_df.copy()

        if "Denial Category" not in hist.columns:
            cand = next((c for c in hist.columns if "Denial" in c), None)
            if cand:
                hist = hist.rename(columns={cand: "Denial Category"})
            else:
                hist["Denial Category"] = "Unknown"

        if "Predicted Denial" not in pred.columns:
            cand = next((c for c in pred.columns if "Predicted" in c or "Pred" in c), None)
            if cand:
                pred = pred.rename(columns={cand: "Predicted Denial"})
            else:
                pred["Predicted Denial"] = "Unknown"

        for c in ["Payer", "CPT"]:
            if c not in hist.columns:
                hist[c] = "Unknown"
            if c not in pred.columns:
                pred[c] = "Unknown"

        st.markdown("### 📊 Quick Overview")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            top_hist = hist["Denial Category"].mode()[0] if not hist["Denial Category"].isnull().all() else "N/A"
            st.metric("Top Historical Denial", top_hist)
        with k2:
            top_pred = pred["Predicted Denial"].mode()[0] if not pred["Predicted Denial"].isnull().all() else "N/A"
            st.metric("Top Predicted Denial", top_pred)
        with k3:
            top_hist_payer = hist["Payer"].mode()[0] if "Payer" in hist.columns and not hist["Payer"].isnull().all() else "N/A"
            st.metric("Top Historical Payer", top_hist_payer)
        with k4:
            top_pred_payer = pred["Payer"].mode()[0] if "Payer" in pred.columns and not pred["Payer"].isnull().all() else "N/A"
            st.metric("Top Predicted Payer", top_pred_payer)

        def top3_summary(df, col):
            if col not in df.columns:
                return "N/A"
            vc = df[col].value_counts(normalize=True).head(3)
            return ", ".join([f"{cat} ({pct*100:.1f}%)" for cat, pct in vc.items()])

        hist_summary = top3_summary(hist, "Denial Category")
        pred_summary = top3_summary(pred, "Predicted Denial")

        st.markdown("---")
        st.subheader("Historical Insights")
        st.write(
            f"In the historical data, the most frequent denial categories were: "
            f"**{hist_summary}**."
        )

        if "Payer" in hist.columns and hist["Payer"].notna().any():
            hist_top_payer = hist["Payer"].mode()[0]
            st.write(f"Historically top payer: **{hist_top_payer}**.")

        st.markdown("### Predicted Insights")
        st.write(
            f"Model predictions indicate top projected denial categories: **{pred_summary}**."
        )
        if "Payer" in pred.columns and pred["Payer"].notna().any():
            pred_top_payer = pred["Payer"].mode()[0]
            st.write(f"Predicted top payer: **{pred_top_payer}**.")

        # Compare shares
        st.markdown("---")
        st.subheader("Category Shifts")
        hist_shares = hist["Denial Category"].value_counts(normalize=True)
        pred_shares = pred["Predicted Denial"].value_counts(normalize=True)
        shared = set(hist_shares.index).intersection(pred_shares.index)

        rising = []
        falling = []
        for cat in shared:
            diff = pred_shares.get(cat, 0) - hist_shares.get(cat, 0)
            if diff > 0.01:
                rising.append((cat, diff * 100))
            elif diff < -0.01:
                falling.append((cat, abs(diff) * 100))

        if rising:
            rise_text = ", ".join([f"{c} (+{d:.1f}%)" for c, d in rising])
            st.markdown(f"**Rising:** {rise_text}")
        if falling:
            fall_text = ", ".join([f"{c} (-{d:.1f}%)" for c, d in falling])
            st.markdown(f"**Falling:** {fall_text}")
        if not rising and not falling:
            st.info("No significant category-level share changes detected between historical and predicted data.")

        shared_sorted = sorted(shared, key=lambda c: (pred_shares.get(c,0) + hist_shares.get(c,0)), reverse=True)[:10]
        if shared_sorted:
            hist_vals = [hist_shares.get(c, 0) * 100 for c in shared_sorted]
            pred_vals = [pred_shares.get(c, 0) * 100 for c in shared_sorted]

            fig = go.Figure()
            fig.add_trace(go.Bar(x=shared_sorted, y=hist_vals, name="Historical (%)"))
            fig.add_trace(go.Bar(x=shared_sorted, y=pred_vals, name="Predicted (%)"))
            fig.update_layout(
                barmode="group",
                title="Top Shared Denial Categories — Historical vs Predicted (share %)",
                xaxis_title="Denial Category",
                yaxis_title="Share (%)",
                template="plotly_white",
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Top Payers — Historical vs Predicted")
        if "Payer" in hist.columns and "Payer" in pred.columns:
            top_hist_payers = hist["Payer"].value_counts().head(5).rename_axis("Payer").reset_index(name="Historical_Count")
            top_pred_payers = pred["Payer"].value_counts().head(5).rename_axis("Payer").reset_index(name="Predicted_Count")
            payer_comp = pd.merge(top_hist_payers, top_pred_payers, on="Payer", how="outer").fillna(0)
            st.dataframe(payer_comp)
        else:
            st.info("Payer column not available in one or both datasets for payer comparison.")

        # Download textual summary
        full_summary = []
        full_summary.append("HISTORICAL INSIGHTS:")
        full_summary.append(f"- Top categories: {hist_summary}")
        full_summary.append(f"- Top payer: {hist_top_payer if 'hist_top_payer' in locals() else 'N/A'}")
        full_summary.append("")
        full_summary.append("PREDICTED INSIGHTS:")
        full_summary.append(f"- Top categories: {pred_summary}")
        full_summary.append(f"- Top payer: {pred_top_payer if 'pred_top_payer' in locals() else 'N/A'}")
        full_summary.append("")
        full_summary.append("TRENDS:")
        full_summary.append(f"- Rising: {[f'{c} (+{d:.1f}%)' for c,d in rising]}")
        full_summary.append(f"- Falling: {[f'{c} (-{d:.1f}%)' for c,d in falling]}")

        st.download_button(
            "📄 Download Summary Report",
            "\n".join(full_summary),
            file_name="denial_insight_summary.txt",
            mime="text/plain"
        )
