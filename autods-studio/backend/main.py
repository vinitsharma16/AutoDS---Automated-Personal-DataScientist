import io
import uuid
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    accuracy_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
)

app = FastAPI(title="AutoDS Studio Local Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store for datasets and trained artifacts
SESSIONS: Dict[str, Dict[str, Any]] = {}


class PreprocessConfig(BaseModel):
    session_id: str
    target_column: Optional[str] = None
    task_type: str  # "regression", "classification", "clustering"
    missing_numeric: str = "median"  # "mean", "median", "zero", "drop"
    missing_categorical: str = "mode"  # "mode", "unknown", "drop"
    outlier_strategy: str = "clip"  # "clip", "median", "drop", "keep"
    scale_features: bool = True
    drop_columns: List[str] = []


class TrainConfig(BaseModel):
    session_id: str
    epochs: int = 35
    learning_rate: float = 0.01
    hidden_dims: List[int] = [64, 32]


class PredictRequest(BaseModel):
    session_id: str
    model_name: str
    features: Dict[str, Any]


def generate_sample_df(name: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    if name == "housing":
        n = 320
        sqft = rng.normal(1850, 520, n).clip(550, 4200)
        bedrooms = rng.integers(1, 6, n).astype(float)
        age = rng.integers(0, 55, n).astype(float)
        neighborhood = rng.choice(["Downtown", "Suburb", "Lakeside", "Midtown"], n)
        hood_bonus = pd.Series(neighborhood).map(
            {"Downtown": 65000, "Lakeside": 95000, "Midtown": 30000, "Suburb": 15000}
        ).values
        price = 75000 + sqft * 145 + bedrooms * 18000 - age * 1100 + hood_bonus + rng.normal(0, 22000, n)
        df = pd.DataFrame({
            "sqft": np.round(sqft, 1),
            "bedrooms": bedrooms,
            "house_age": age,
            "neighborhood": neighborhood,
            "price": np.round(price, 2),
        })
        # Inject missing values & absurd outliers
        df.loc[rng.choice(n, 18, replace=False), "sqft"] = np.nan
        df.loc[rng.choice(n, 12, replace=False), "neighborhood"] = None
        df.loc[[3, 19, 88], "sqft"] = [49500.0, -400.0, 62000.0]
        df.loc[[7, 45], "house_age"] = [410.0, -15.0]
        return df

    elif name == "churn":
        n = 360
        tenure = rng.integers(1, 72, n).astype(float)
        monthly_charges = rng.normal(68, 26, n).clip(19, 135)
        support_calls = rng.poisson(1.8, n).astype(float)
        contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
        logit = (
            -0.8
            - 0.045 * tenure
            + 0.028 * monthly_charges
            + 0.55 * support_calls
            + np.where(contract == "Month-to-month", 1.1, -0.7)
        )
        prob = 1 / (1 + np.exp(-logit))
        churn = np.where(rng.random(n) < prob, "Yes", "No")
        df = pd.DataFrame({
            "tenure_months": tenure,
            "monthly_charges": np.round(monthly_charges, 2),
            "support_calls": support_calls,
            "contract_type": contract,
            "churn": churn,
        })
        df.loc[rng.choice(n, 20, replace=False), "monthly_charges"] = np.nan
        df.loc[rng.choice(n, 14, replace=False), "contract_type"] = None
        df.loc[[5, 61, 140], "monthly_charges"] = [9999.0, -250.0, 4800.0]
        df.loc[[12, 99], "support_calls"] = [85.0, 120.0]
        return df

    else:  # industrial sensors (clustering / anomaly)
        n = 300
        rpm = np.concatenate([rng.normal(1450, 75, 150), rng.normal(2250, 95, 150)])
        temp_c = np.concatenate([rng.normal(64, 4.5, 150), rng.normal(86, 5.2, 150)])
        vibration_mm = np.concatenate([rng.normal(1.8, 0.35, 150), rng.normal(4.3, 0.55, 150)])
        power_kw = 0.032 * rpm + 0.45 * temp_c + rng.normal(0, 2.5, n)
        df = pd.DataFrame({
            "turbine_rpm": np.round(rpm, 1),
            "core_temp_c": np.round(temp_c, 2),
            "vibration_mm": np.round(vibration_mm, 3),
            "power_output_kw": np.round(power_kw, 2),
        })
        df.loc[rng.choice(n, 15, replace=False), "core_temp_c"] = np.nan
        df.loc[[4, 52, 211], "core_temp_c"] = [980.0, -190.0, 740.0]
        return df


def audit_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    columns_info = []
    questions = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        is_numeric = pd.api.types.is_numeric_dtype(series)
        outlier_count = 0
        outlier_examples = []
        stats = {}

        if is_numeric:
            clean_s = series.dropna()
            if len(clean_s) > 4:
                q1 = float(clean_s.quantile(0.25))
                q3 = float(clean_s.quantile(0.75))
                iqr = q3 - q1
                low = q1 - 1.5 * iqr
                high = q3 + 1.5 * iqr
                outliers = clean_s[(clean_s < low) | (clean_s > high)]
                outlier_count = int(len(outliers))
                outlier_examples = [round(float(x), 3) for x in outliers.head(4).tolist()]
                stats = {
                    "min": round(float(clean_s.min()), 3),
                    "median": round(float(clean_s.median()), 3),
                    "mean": round(float(clean_s.mean()), 3),
                    "max": round(float(clean_s.max()), 3),
                    "iqr_low": round(low, 3),
                    "iqr_high": round(high, 3),
                }
        else:
            top_vals = series.dropna().value_counts().head(4).to_dict()
            stats = {
                "unique": int(series.nunique(dropna=True)),
                "top_values": {str(k): int(v) for k, v in top_vals.items()},
            }

        columns_info.append({
            "name": col,
            "dtype": "numeric" if is_numeric else "categorical",
            "missing_count": missing_count,
            "missing_pct": round(missing_count / max(len(df), 1) * 100, 1),
            "outlier_count": outlier_count,
            "outlier_examples": outlier_examples,
            "stats": stats,
        })

    total_missing = sum(c["missing_count"] for c in columns_info)
    total_outliers = sum(c["outlier_count"] for c in columns_info)

    # Suggest default target (last column) & task
    suggested_target = df.columns[-1]
    target_series = df[suggested_target].dropna()
    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 12:
        suggested_task = "regression"
    else:
        suggested_task = "classification"

    if total_missing > 0:
        questions.append(
            f"Detected {total_missing} empty/missing cells across your columns. How would you like to fill numeric and categorical gaps?"
        )
    if total_outliers > 0:
        outlier_cols = [c["name"] for c in columns_info if c["outlier_count"] > 0]
        questions.append(
            f"Detected {total_outliers} statistically absurd values (outside 1.5x IQR fences) in {', '.join(outlier_cols)}. Should we cap (Winsorize), replace with median, or drop them?"
        )

    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "total_missing": total_missing,
        "total_outliers": total_outliers,
        "suggested_target": suggested_target,
        "suggested_task": suggested_task,
        "columns": columns_info,
        "questions": questions,
        "preview": df.head(8).replace({np.nan: None}).to_dict(orient="records"),
    }


@app.post("/api/ingest")
async def ingest_data(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    raw_csv: Optional[str] = Form(None),
    sample_name: Optional[str] = Form(None),
):
    try:
        if sample_name:
            df = generate_sample_df(sample_name)
            source_label = f"Sample: {sample_name}"
        elif file is not None:
            content = await file.read()
            if file.filename.endswith(".json"):
                df = pd.read_json(io.BytesIO(content))
            else:
                df = pd.read_csv(io.BytesIO(content))
            source_label = file.filename
        elif url:
            resp = requests.get(url.strip(), timeout=15)
            resp.raise_for_status()
            text = resp.text
            if url.strip().lower().endswith(".json") or text.lstrip().startswith("["):
                df = pd.read_json(io.StringIO(text))
            else:
                df = pd.read_csv(io.StringIO(text))
            source_label = url.strip()
        elif raw_csv:
            df = pd.read_csv(io.StringIO(raw_csv.strip()))
            source_label = "Pasted CSV"
        else:
            raise HTTPException(status_code=400, detail="Provide a file, URL, CSV text, or sample_name.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse dataset: {str(e)}")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="Dataset must have at least 2 columns and non-empty rows.")

    session_id = str(uuid.uuid4())
    audit = audit_dataframe(df)
    SESSIONS[session_id] = {
        "raw_df": df,
        "clean_df": None,
        "audit": audit,
        "source": source_label,
    }
    return {"session_id": session_id, "source": source_label, "audit": audit}


@app.post("/api/preprocess")
def preprocess_data(cfg: PreprocessConfig):
    if cfg.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found.")

    raw_df = SESSIONS[cfg.session_id]["raw_df"].copy()
    df = raw_df.drop(columns=[c for c in cfg.drop_columns if c in raw_df.columns], errors="ignore")

    if cfg.task_type != "clustering":
        if not cfg.target_column or cfg.target_column not in df.columns:
            raise HTTPException(status_code=400, detail="Valid target_column required for supervised learning.")
        df = df.dropna(subset=[cfg.target_column])

    feature_cols = [c for c in df.columns if c != cfg.target_column]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    # 1. Handle Missing Values
    if cfg.missing_numeric == "drop" or cfg.missing_categorical == "drop":
        df = df.dropna(subset=feature_cols)
    for col in numeric_cols:
        if df[col].isna().any():
            fill_val = (
                df[col].mean()
                if cfg.missing_numeric == "mean"
                else (0.0 if cfg.missing_numeric == "zero" else df[col].median())
            )
            df[col] = df[col].fillna(fill_val)

    for col in cat_cols:
        if df[col].isna().any():
            if cfg.missing_categorical == "mode" and not df[col].mode().empty:
                fill_val = df[col].mode()[0]
            else:
                fill_val = "Unknown"
            df[col] = df[col].fillna(fill_val)

    # 2. Handle Absurd Outliers (1.5x IQR)
    if cfg.outlier_strategy != "keep":
        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                if cfg.outlier_strategy == "clip":
                    df[col] = df[col].clip(lower=low, upper=high)
                elif cfg.outlier_strategy == "median":
                    med = df[col].median()
                    df.loc[(df[col] < low) | (df[col] > high), col] = med
                elif cfg.outlier_strategy == "drop":
                    df = df[(df[col] >= low) & (df[col] <= high)]

    df = df.reset_index(drop=True)

    # Build before/after distribution comparison for numeric columns
    distributions = {}
    for col in numeric_cols[:6]:
        raw_vals = raw_df[col].dropna().values
        clean_vals = df[col].dropna().values
        if len(clean_vals) > 0:
            bins = np.histogram_bin_edges(clean_vals, bins=12)
            raw_hist, _ = np.histogram(np.clip(raw_vals, bins[0], bins[-1]), bins=bins)
            clean_hist, _ = np.histogram(clean_vals, bins=bins)
            distributions[col] = {
                "labels": [f"{round(bins[i], 1)}" for i in range(len(bins) - 1)],
                "raw": raw_hist.tolist(),
                "clean": clean_hist.tolist(),
            }

    # Correlation matrix on clean numeric columns
    all_num = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = {"columns": all_num, "values": []}
    if len(all_num) >= 2:
        cm = df[all_num].corr().fillna(0).round(2)
        corr_matrix["values"] = cm.values.tolist()

    SESSIONS[cfg.session_id]["clean_df"] = df
    SESSIONS[cfg.session_id]["config"] = cfg.model_dump()
    SESSIONS[cfg.session_id]["numeric_cols"] = numeric_cols
    SESSIONS[cfg.session_id]["cat_cols"] = cat_cols
    SESSIONS[cfg.session_id]["distributions"] = distributions
    SESSIONS[cfg.session_id]["corr_matrix"] = corr_matrix

    return {
        "rows_before": int(len(raw_df)),
        "rows_after": int(len(df)),
        "clean_preview": df.head(8).to_dict(orient="records"),
        "distributions": distributions,
        "corr_matrix": corr_matrix,
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
    }


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@app.post("/api/train")
def train_automl(cfg: TrainConfig):
    if cfg.session_id not in SESSIONS or SESSIONS[cfg.session_id]["clean_df"] is None:
        raise HTTPException(status_code=400, detail="Run preprocessing before training.")

    sess = SESSIONS[cfg.session_id]
    df: pd.DataFrame = sess["clean_df"].copy()
    prep_cfg = sess["config"]
    task = prep_cfg["task_type"]
    target = prep_cfg["target_column"]
    numeric_cols = sess["numeric_cols"]
    cat_cols = sess["cat_cols"]

    # Encode features
    X_raw = df[numeric_cols + cat_cols].copy()
    X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False, dtype=float)
    encoded_feature_names = X_encoded.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded.values) if prep_cfg["scale_features"] else X_encoded.values

    # Store metadata for real-time inference
    cat_categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols}
    num_defaults = {c: round(float(df[c].median()), 3) for c in numeric_cols}
    num_ranges = {
        c: {"min": round(float(df[c].min()), 3), "max": round(float(df[c].max()), 3)}
        for c in numeric_cols
    }

    trained_models = {}
    leaderboard = []
    dl_history = []
    extra_viz = {}

    if task == "clustering":
        k = min(3, max(2, len(df) // 25))
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else 0.0

        pca = PCA(n_components=2)
        coords = pca.fit_transform(X_scaled)
        scatter_points = [
            {"x": round(float(coords[i, 0]), 3), "y": round(float(coords[i, 1]), 3), "cluster": int(labels[i])}
            for i in range(len(coords))
        ]
        trained_models["KMeans Clustering"] = km
        leaderboard.append({
            "model": f"K-Means (k={k})",
            "type": "Unsupervised ML",
            "primary_metric_name": "Silhouette Score",
            "primary_metric": round(sil, 4),
            "secondary_metric_name": "Inertia",
            "secondary_metric": round(float(km.inertia_), 2),
        })
        extra_viz["cluster_scatter"] = scatter_points

        sess["artifacts"] = {
            "task": task,
            "scaler": scaler,
            "encoded_cols": encoded_feature_names,
            "numeric_cols": numeric_cols,
            "cat_cols": cat_cols,
            "models": trained_models,
            "best_model": f"K-Means (k={k})",
        }
        return {
            "task": task,
            "best_model": f"K-Means (k={k})",
            "leaderboard": leaderboard,
            "dl_history": [],
            "feature_importance": [],
            "extra_viz": extra_viz,
            "inference_schema": {
                "numeric_cols": numeric_cols,
                "cat_cols": cat_cols,
                "cat_categories": cat_categories,
                "num_defaults": num_defaults,
                "num_ranges": num_ranges,
            },
        }

    # Supervised: Regression or Classification
    y_raw = df[target].values
    label_encoder = None
    if task == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        num_classes = len(label_encoder.classes_)
    else:
        y = y_raw.astype(float)
        num_classes = 1

    stratify_arg = y if (task == "classification" and np.min(np.bincount(y)) >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    # 1. Classical ML Suite
    if task == "regression":
        candidates = {
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=120, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=42),
        }
    else:
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=500),
            "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
        }

    best_score = -1e9
    best_model_name = ""
    feature_importances = []

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        trained_models[name] = model

        if task == "regression":
            r2 = float(r2_score(y_test, preds))
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            score = r2
            leaderboard.append({
                "model": name,
                "type": "Classical ML",
                "primary_metric_name": "R2 Score",
                "primary_metric": round(r2, 4),
                "secondary_metric_name": "RMSE",
                "secondary_metric": round(rmse, 3),
            })
        else:
            acc = float(accuracy_score(y_test, preds))
            f1 = float(f1_score(y_test, preds, average="weighted"))
            score = acc
            leaderboard.append({
                "model": name,
                "type": "Classical ML",
                "primary_metric_name": "Accuracy",
                "primary_metric": round(acc * 100, 2),
                "secondary_metric_name": "Weighted F1",
                "secondary_metric": round(f1, 4),
            })

        if score > best_score:
            best_score = score
            best_model_name = name

        if name == "Random Forest" and hasattr(model, "feature_importances_"):
            fi = sorted(
                zip(encoded_feature_names, model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            feature_importances = [{"feature": f, "importance": round(float(v) * 100, 2)} for f, v in fi]

    # 2. Deep Learning (PyTorch Tabular MLP)
    torch.manual_seed(42)
    out_dim = 1 if task == "regression" else num_classes
    mlp = TabularMLP(X_train.shape[1], cfg.hidden_dims, out_dim)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=cfg.learning_rate)

    if task == "regression":
        y_scaler = StandardScaler()
        y_train_t = torch.tensor(y_scaler.fit_transform(y_train.reshape(-1, 1)), dtype=torch.float32)
        y_test_t = torch.tensor(y_scaler.transform(y_test.reshape(-1, 1)), dtype=torch.float32)
        criterion = nn.MSELoss()
    else:
        y_scaler = None
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_test_t = torch.tensor(y_test, dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), y_train_t)
    loader = DataLoader(ds, batch_size=min(32, max(8, len(X_train) // 4)), shuffle=True)

    for epoch in range(1, cfg.epochs + 1):
        mlp.train()
        batch_losses = []
        for bx, by in loader:
            optimizer.zero_grad()
            out = mlp(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        mlp.eval()
        with torch.no_grad():
            val_out = mlp(torch.tensor(X_test, dtype=torch.float32))
            val_loss = criterion(val_out, y_test_t).item()

        dl_history.append({
            "epoch": epoch,
            "train_loss": round(float(np.mean(batch_losses)), 4),
            "val_loss": round(float(val_loss), 4),
        })

    mlp.eval()
    with torch.no_grad():
        raw_out = mlp(torch.tensor(X_test, dtype=torch.float32)).numpy()
        if task == "regression":
            dl_preds = y_scaler.inverse_transform(raw_out).ravel()
            dl_r2 = float(r2_score(y_test, dl_preds))
            dl_rmse = float(np.sqrt(mean_squared_error(y_test, dl_preds)))
            leaderboard.append({
                "model": "Deep Neural Net (PyTorch MLP)",
                "type": "Deep Learning",
                "primary_metric_name": "R2 Score",
                "primary_metric": round(dl_r2, 4),
                "secondary_metric_name": "RMSE",
                "secondary_metric": round(dl_rmse, 3),
            })
            if dl_r2 > best_score:
                best_score = dl_r2
                best_model_name = "Deep Neural Net (PyTorch MLP)"
        else:
            dl_preds = np.argmax(raw_out, axis=1)
            dl_acc = float(accuracy_score(y_test, dl_preds))
            dl_f1 = float(f1_score(y_test, dl_preds, average="weighted"))
            leaderboard.append({
                "model": "Deep Neural Net (PyTorch MLP)",
                "type": "Deep Learning",
                "primary_metric_name": "Accuracy",
                "primary_metric": round(dl_acc * 100, 2),
                "secondary_metric_name": "Weighted F1",
                "secondary_metric": round(dl_f1, 4),
            })
            if dl_acc > best_score:
                best_score = dl_acc
                best_model_name = "Deep Neural Net (PyTorch MLP)"

    trained_models["Deep Neural Net (PyTorch MLP)"] = {"net": mlp, "y_scaler": y_scaler}

    # Generate evaluation chart data from best model
    best_obj = trained_models[best_model_name]
    if best_model_name == "Deep Neural Net (PyTorch MLP)":
        with torch.no_grad():
            ro = best_obj["net"](torch.tensor(X_test, dtype=torch.float32)).numpy()
            best_preds = (
                best_obj["y_scaler"].inverse_transform(ro).ravel()
                if task == "regression"
                else np.argmax(ro, axis=1)
            )
    else:
        best_preds = best_obj.predict(X_test)

    if task == "regression":
        extra_viz["actual_vs_pred"] = [
            {"actual": round(float(a), 2), "predicted": round(float(p), 2)}
            for a, p in zip(y_test[:60], best_preds[:60])
        ]
    else:
        cm = confusion_matrix(y_test, best_preds).tolist()
        extra_viz["confusion_matrix"] = {
            "labels": label_encoder.classes_.tolist(),
            "matrix": cm,
        }

    leaderboard.sort(key=lambda x: x["primary_metric"], reverse=True)

    sess["artifacts"] = {
        "task": task,
        "scaler": scaler,
        "scale_features": prep_cfg["scale_features"],
        "encoded_cols": encoded_feature_names,
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "label_encoder": label_encoder,
        "models": trained_models,
        "best_model": best_model_name,
    }

    return {
        "task": task,
        "best_model": best_model_name,
        "leaderboard": leaderboard,
        "dl_history": dl_history,
        "feature_importance": feature_importances,
        "extra_viz": extra_viz,
        "inference_schema": {
            "numeric_cols": numeric_cols,
            "cat_cols": cat_cols,
            "cat_categories": cat_categories,
            "num_defaults": num_defaults,
            "num_ranges": num_ranges,
        },
    }


@app.post("/api/predict")
def predict_single(req: PredictRequest):
    if req.session_id not in SESSIONS or "artifacts" not in SESSIONS[req.session_id]:
        raise HTTPException(status_code=400, detail="Train models before predicting.")

    art = SESSIONS[req.session_id]["artifacts"]
    row = {}
    for c in art["numeric_cols"]:
        row[c] = float(req.features.get(c, 0.0))
    for c in art["cat_cols"]:
        row[c] = str(req.features.get(c, ""))

    row_df = pd.DataFrame([row])
    row_enc = pd.get_dummies(row_df, columns=art["cat_cols"], dtype=float)
    row_enc = row_enc.reindex(columns=art["encoded_cols"], fill_value=0.0)
    X_in = art["scaler"].transform(row_enc.values) if art.get("scale_features", True) else row_enc.values

    model_name = req.model_name if req.model_name in art["models"] else art["best_model"]
    model_obj = art["models"][model_name]

    if model_name == "Deep Neural Net (PyTorch MLP)":
        with torch.no_grad():
            out = model_obj["net"](torch.tensor(X_in, dtype=torch.float32)).numpy()
            if art["task"] == "regression":
                val = float(model_obj["y_scaler"].inverse_transform(out)[0, 0])
                return {"model": model_name, "prediction": round(val, 3)}
            else:
                idx = int(np.argmax(out, axis=1)[0])
                probs = torch.softmax(torch.tensor(out), dim=1).numpy()[0]
                label = str(art["label_encoder"].inverse_transform([idx])[0])
                return {
                    "model": model_name,
                    "prediction": label,
                    "confidence": round(float(probs[idx]) * 100, 1),
                }
    else:
        pred = model_obj.predict(X_in)[0]
        if art["task"] == "classification":
            label = str(art["label_encoder"].inverse_transform([int(pred)])[0])
            conf = None
            if hasattr(model_obj, "predict_proba"):
                conf = round(float(np.max(model_obj.predict_proba(X_in))) * 100, 1)
            return {"model": model_name, "prediction": label, "confidence": conf}
        elif art["task"] == "clustering":
            return {"model": model_name, "prediction": f"Cluster {int(pred)}"}
        else:
            return {"model": model_name, "prediction": round(float(pred), 3)}
