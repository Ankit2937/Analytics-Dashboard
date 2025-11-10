import os
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import xgboost as xgb
import lightgbm as lgb
from category_encoders import TargetEncoder
import optuna

# ----- Edit this to point at your training file -----
TRAIN_PATH = "C:\\Ankit Singh\\Program2\\Denial3.xlsx"
ARTIFACT = "denial_ensemble.pkl"
# ---------------------------------------------------

# Columns mapping
COL_CLAIM = "Bill ID"
COL_PAYER = "Payer"
COL_PROVIDER = "Primary Provider"
COL_POLICY = "Policy Type"
COL_CPT = "CPT"
COL_CHARGE = "Charge Amount"
COL_DENIED = "Denied Amount"
COL_DENIAL_CAT = "Denial Category"
COL_CLEAN = "CARC Description"
DATE_COLS = ["Service Date", "Denial Posting Date", "Bill Date"]


def safe_read(path):
    return pd.read_excel(path)


def ensure_cols_exist(df_in, cols):
    for c in cols:
        if c not in df_in.columns:
            df_in[c] = np.nan
    return df_in


def train_and_save(df_train, artifact_path=ARTIFACT, train_mode="Thorough", optuna_trials=30):
    print("Preparing training data...")
    df_local = df_train.copy()
    df_local = ensure_cols_exist(df_local, 
        [COL_CLAIM, COL_PAYER, COL_PROVIDER, COL_POLICY, COL_CPT, COL_CHARGE, 
         COL_DENIED, COL_DENIAL_CAT, COL_CLEAN] + DATE_COLS
    )

    # --- Feature engineering ---
    for d in DATE_COLS:
        if d in df_local.columns:
            df_local[d] = pd.to_datetime(df_local[d], errors="coerce")

    df_local["days_to_denial"] = (
        df_local["Denial Posting Date"] - df_local["Service Date"]
    ).dt.days
    df_local["billing_delay"] = (
        df_local["Bill Date"] - df_local["Service Date"]
    ).dt.days
    df_local["denial_percent"] = (
        df_local[COL_DENIED].fillna(0) / 
        (df_local[COL_CHARGE].replace(0, np.nan).fillna(1))
    )

    df_local["Provider_CPT"] = (
        df_local[COL_PROVIDER].astype(str) + "_" + df_local[COL_CPT].astype(str)
    )
    df_local["Payer_CPT"] = (
        df_local[COL_PAYER].astype(str) + "_" + df_local[COL_CPT].astype(str)
    )

    # --- Identify columns ---
    cat_cols = [
        c for c in [COL_CPT, "Provider_CPT", "Payer_CPT", COL_PAYER, COL_PROVIDER, COL_POLICY]
        if c in df_local.columns
    ]
    num_cols = [
        c for c in [COL_CHARGE, COL_DENIED, "days_to_denial", "billing_delay", "denial_percent"]
        if c in df_local.columns
    ]
    features = num_cols + cat_cols

    if COL_DENIAL_CAT not in df_local.columns or df_local[COL_DENIAL_CAT].isnull().all():
        raise ValueError(f"Target column '{COL_DENIAL_CAT}' must be present and non-empty in the training dataset.")

    # --- Encode target ---
    df_local[COL_DENIAL_CAT] = df_local[COL_DENIAL_CAT].astype(str).fillna("Unknown")
    le_local = LabelEncoder()
    y_local = le_local.fit_transform(df_local[COL_DENIAL_CAT])

    # --- Encode categoricals ---
    te_local = None
    if len(cat_cols) > 0:
        try:
            te_local = TargetEncoder(cols=cat_cols)
            df_local[cat_cols] = te_local.fit_transform(df_local[cat_cols], df_local[COL_DENIAL_CAT])
        except Exception as e:
            print("⚠️ TargetEncoder failed, using LabelEncoder fallback.", e)
            te_local = None
            for c in cat_cols:
                df_local[c] = LabelEncoder().fit_transform(df_local[c].astype(str).fillna("NA"))

    X_local = df_local[features].apply(pd.to_numeric, errors="coerce").fillna(0)

    # --- Split for validation ---
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_local, y_local, test_size=0.2, random_state=42, stratify=y_local
    )

    # --- Base models ---
    if train_mode.startswith("Thorough"):
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )
        xclf = xgb.XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.05,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, n_jobs=-1
        )
        lgbm = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    else:
        rf = RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
        )
        xclf = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.07,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, n_jobs=-1
        )
        lgbm = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.06, class_weight="balanced",
            random_state=42, n_jobs=-1
        )

    print("Fitting base models...")
    t0 = time.time()
    rf.fit(X_tr, y_tr)
    xclf.fit(X_tr, y_tr)
    lgbm.fit(X_tr, y_tr)
    print(f"✅ Base models trained in {int(time.time() - t0)}s")

    # --- Validation ---
    p_rf = rf.predict_proba(X_val)
    p_xgb = xclf.predict_proba(X_val)
    p_lgb = lgbm.predict_proba(X_val)
    p_ens = (p_rf + p_xgb + p_lgb) / 3
    val_preds = np.argmax(p_ens, axis=1)
    val_accuracy = accuracy_score(y_val, val_preds)
    try:
        val_auc = roc_auc_score(pd.get_dummies(y_val), p_ens, average="macro")
    except Exception:
        val_auc = None
    print(f"✅ Validation Accuracy: {val_accuracy:.4f}, ROC-AUC: {val_auc}")

    # --- Denial pattern summary ---
    pattern_cols = ["Payer", "Primary Provider", "Policy Type", "CPT", COL_DENIAL_CAT]
    pattern_summary = (
        df_local[pattern_cols]
        .groupby(["Payer", "Primary Provider", "Policy Type", "CPT", COL_DENIAL_CAT])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(1000)
    )

    # --- Optuna ensemble weighting ---
    def objective(trial):
        w_rf = trial.suggest_float("w_rf", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0)
        w_lgb = trial.suggest_float("w_lgb", 0.0, 1.0)
        ws = np.array([w_rf, w_xgb, w_lgb])
        if ws.sum() == 0:
            ws = np.array([1.0, 1.0, 1.0])
        ws = (ws / ws.sum()).tolist()

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        aucs = []
        for tr_idx, val_idx in cv.split(X_local, y_local):
            X_val_cv = X_local.iloc[val_idx]
            y_val_cv = y_local[val_idx]
            p_rf_cv = rf.predict_proba(X_val_cv)
            p_xgb_cv = xclf.predict_proba(X_val_cv)
            p_lgb_cv = lgbm.predict_proba(X_val_cv)
            p_ens_cv = ws[0] * p_rf_cv + ws[1] * p_xgb_cv + ws[2] * p_lgb_cv
            try:
                auc = roc_auc_score(pd.get_dummies(y_val_cv), p_ens_cv, average="macro")
            except Exception:
                auc = accuracy_score(y_val_cv, np.argmax(p_ens_cv, axis=1))
            aucs.append(auc)
        return np.mean(aucs)

    print(f"Running Optuna ({optuna_trials} trials)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=optuna_trials, show_progress_bar=True)

    best = study.best_params
    ws = np.array([best["w_rf"], best["w_xgb"], best["w_lgb"]])
    ws = ws / ws.sum() if ws.sum() > 0 else np.array([1/3, 1/3, 1/3])
    print("✅ Best weights:", ws)

    final_ensemble = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xclf), ("lgb", lgbm)],
        voting="soft", weights=ws, n_jobs=1
    )
    final_ensemble.fit(X_local, y_local)

    # --- Save all artifacts, including flexible feature schema ---
    artifacts = {
        "model": final_ensemble,
        "te": te_local,
        "le": le_local,
        "features": features,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "lgb_for_shap": lgbm,
        "training_summary": {
            "num_samples": len(df_local),
            "num_classes": len(le_local.classes_),
            "classes": list(le_local.classes_),
            "ensemble_weights": ws.tolist(),
            "validation_metrics": {"accuracy": val_accuracy, "roc_auc": val_auc},
            "denial_patterns": pattern_summary
        }
    }

    joblib.dump(artifacts, artifact_path)
    print("💾 Saved trained model and metadata to:", artifact_path)
    return artifacts


if __name__ == "__main__":
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")
    df_train = safe_read(TRAIN_PATH)
    train_and_save(df_train)
