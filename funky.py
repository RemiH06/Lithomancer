# funky.py
# ============================================
# Utilities for Mexico Earthquakes Project
# ============================================
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List, Any

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
)
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX

# TensorFlow (opcional, solo para la CNN)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    _TF_AVAILABLE = True
except Exception:
    _TF_AVAILABLE = False

# region IO_AND_CLEANING
# ---------------------------
# 0) Carga y limpieza básica
# ---------------------------
def load_excel(path: str, **read_kwargs) -> pd.DataFrame:
    """Carga un Excel con pandas.read_excel(**read_kwargs)."""
    return pd.read_excel(path, **read_kwargs)

def drop_redundant_and_nulls(
    df: pd.DataFrame,
    date_time_cols: Optional[List[str]] = None,
    location_ref_cols: Optional[List[str]] = None,
    status_cols: Optional[List[str]] = None,
    dropna_how: str = "any"
) -> pd.DataFrame:
    """
    Elimina columnas redundantes de fecha/hora, referencia de localización y estatus,
    y también elimina observaciones nulas según 'how' (any/all).
    Si no se pasan listas, intenta inferir por nombre.
    """
    df = df.copy()
    if date_time_cols is None:
        date_time_cols = [c for c in df.columns if c.lower() in {
            "fecha", "hora", "fecha utc", "hora utc", "datetime", "timestamp"
        }]
    if location_ref_cols is None:
        location_ref_cols = [c for c in df.columns if "referencia" in c.lower()]
    if status_cols is None:
        status_cols = [c for c in df.columns if c.lower() in {"estatus", "status"}]

    cols_to_drop = [c for c in (date_time_cols + location_ref_cols + status_cols) if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors="ignore")
    df = df.dropna(how=dropna_how)
    return df
# endregion

# region SCALING
# -----------------------------------------------------
# 1) Estandarizar varianza y normalizar datos numéricos
# -----------------------------------------------------
@dataclass
class ScalingArtifacts:
    standard: Optional[StandardScaler]
    minmax: Optional[MinMaxScaler]
    columns: List[str]

def standardize_and_normalize(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    apply_standard: bool = True,
    apply_minmax: bool = False,
    feature_range: Tuple[float, float] = (0.0, 1.0)
) -> Tuple[pd.DataFrame, ScalingArtifacts]:
    """
    Estandariza (z-score) y/o normaliza (MinMax) columnas numéricas.
    Devuelve el DF transformado y los 'artifacts' para inversion/uso futuro.
    """
    df_out = df.copy()

    if numeric_cols is None:
        numeric_cols = df_out.select_dtypes(include=[np.number]).columns.tolist()

    std_scaler = None
    mm_scaler = None

    if apply_standard:
        std_scaler = StandardScaler()
        df_out[numeric_cols] = std_scaler.fit_transform(df_out[numeric_cols])

    if apply_minmax:
        mm_scaler = MinMaxScaler(feature_range=feature_range)
        df_out[numeric_cols] = mm_scaler.fit_transform(df_out[numeric_cols])

    artifacts = ScalingArtifacts(standard=std_scaler, minmax=mm_scaler, columns=numeric_cols)
    return df_out, artifacts
# endregion

# region KMEANS_POSITION
# ------------------------------------------------------------
# 2) Discretizar Latitud/Longitud en clusters (posición KMeans)
# ------------------------------------------------------------
def kmeans_position_discretization(
    df: pd.DataFrame,
    lat_col: str = "Latitud",
    lon_col: str = "Longitud",
    n_clusters: int = 12,
    random_state: int = 42,
    prefix: str = "pos"
) -> Tuple[pd.DataFrame, KMeans]:
    """
    Ejecuta KMeans sobre (Latitud, Longitud) para obtener una variable categórica de posición.
    Agrega columna f"{prefix}_cluster" (int) y f"{prefix}_cluster_lbl" (categoría).
    """
    df_out = df.copy()
    coords = df_out[[lat_col, lon_col]].dropna().values
    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    labels = km.fit_predict(coords)

    # Alinear etiquetas con el índice original (en caso de nulos)
    idx_nonnull = df_out[[lat_col, lon_col]].dropna().index
    df_out[f"{prefix}_cluster"] = np.nan
    df_out.loc[idx_nonnull, f"{prefix}_cluster"] = labels
    df_out[f"{prefix}_cluster"] = df_out[f"{prefix}_cluster"].astype("Int64")
    df_out[f"{prefix}_cluster_lbl"] = df_out[f"{prefix}_cluster"].astype("category")
    return df_out, km
# endregion

# region WINDOWED_STATS
# -----------------------------------------------------------------------
# 3) Métricas ventaneadas por categoría: media, std y tendencia (slope)
# -----------------------------------------------------------------------
def _rolling_slope(y: np.ndarray) -> float:
    """Slope (tendencia) via regresión lineal simple sobre índices 0..n-1."""
    n = len(y)
    if n < 2 or np.any(np.isnan(y)):
        return np.nan
    x = np.arange(n)
    denom = np.var(x)
    if denom == 0:
        return np.nan
    return np.cov(x, y, bias=True)[0, 1] / denom

def windowed_stats_by_position(
    df: pd.DataFrame,
    datetime_col: str,
    group_col: str,
    target_col: str,
    window: str = "30D",
    min_periods: int = 5
) -> pd.DataFrame:
    """
    Para cada categoría en group_col, calcula media, std y tendencia usando ventanas
    de tiempo tipo pandas (e.g., '7D','30D','90D').
    """
    gdf = df.copy()
    gdf[datetime_col] = pd.to_datetime(gdf[datetime_col], errors="coerce")
    gdf = gdf.dropna(subset=[datetime_col, target_col, group_col])
    gdf = gdf.sort_values(datetime_col)

    def _compute(group: pd.DataFrame) -> pd.DataFrame:
        group = group.set_index(datetime_col).sort_index()
        roll = group[target_col].rolling(window=window, min_periods=min_periods)
        out = pd.DataFrame({
            f"{target_col}_mean_{window}": roll.mean(),
            f"{target_col}_std_{window}": roll.std()
        })
        trend = group[target_col].rolling(window=window, min_periods=min_periods).apply(
            lambda arr: _rolling_slope(np.array(arr)), raw=True
        )
        out[f"{target_col}_trend_{window}"] = trend
        out[group_col] = group[group_col]
        return out.reset_index()

    result = gdf.groupby(group_col, group_keys=False).apply(_compute)
    return result
# endregion

# region TRANSFORMATIONS
# -----------------------------------------
# 4) Transformaciones de series (univariadas)
# -----------------------------------------
@dataclass
class TransformParams:
    name: str
    shift: float = 0.0
    boxcox_lambda: Optional[float] = None

def transform_log(s: pd.Series) -> Tuple[pd.Series, TransformParams]:
    shift = 0.0
    if (s <= 0).any():
        shift = abs(s.min()) + 1e-6
    return np.log(s + shift), TransformParams(name="log", shift=shift)

def transform_boxcox(s: pd.Series) -> Tuple[pd.Series, TransformParams]:
    shift = 0.0
    if (s <= 0).any():
        shift = abs(s.min()) + 1e-6
    y, lam = stats.boxcox(s + shift)
    return pd.Series(y, index=s.index), TransformParams(name="boxcox", shift=shift, boxcox_lambda=lam)

def transform_yeojohnson(s: pd.Series) -> Tuple[pd.Series, TransformParams]:
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    y = pt.fit_transform(s.values.reshape(-1,1)).ravel()
    params = TransformParams(name="yeo-johnson")
    params._pt = pt  # adjunta el objeto para inversa
    return pd.Series(y, index=s.index), params

def transform_sqrt(s: pd.Series) -> Tuple[pd.Series, TransformParams]:
    shift = 0.0
    if (s < 0).any():
        shift = abs(s.min())
    return np.sqrt(s + shift), TransformParams(name="sqrt", shift=shift)

def transform_reciprocal(s: pd.Series) -> Tuple[pd.Series, TransformParams]:
    shift = 0.0
    if (s == 0).any():
        shift = 1e-6
    if (s + shift == 0).any():
        shift += 1e-6
    return 1.0 / (s + shift), TransformParams(name="reciprocal", shift=shift)

def inverse_transform(y: pd.Series, params: TransformParams) -> pd.Series:
    if params.name == "log":
        return np.exp(y) - params.shift
    elif params.name == "boxcox":
        lam = params.boxcox_lambda
        if lam is None:
            raise ValueError("Falta lambda para Box-Cox.")
        inv = np.where(lam == 0, np.exp(y), np.power((lam * y) + 1, 1/lam))
        return pd.Series(inv, index=y.index) - params.shift
    elif params.name == "yeo-johnson":
        pt = getattr(params, "_pt", None)
        if pt is None:
            raise ValueError("Se requiere el PowerTransformer entrenado para invertir Yeo-Johnson.")
        inv = pt.inverse_transform(y.values.reshape(-1,1)).ravel()
        return pd.Series(inv, index=y.index)
    elif params.name == "sqrt":
        return pd.Series(np.square(y), index=y.index) - params.shift
    elif params.name == "reciprocal":
        return pd.Series(1.0 / y, index=y.index) - params.shift
    else:
        raise ValueError(f"Transformación desconocida: {params.name}")
# endregion

# region MODELS
# ----------------------
# 5) Modelos entrenables
# ----------------------
def fit_sarimax(
    y: pd.Series,
    order: Tuple[int,int,int] = (1,0,1),
    seasonal_order: Tuple[int,int,int,int] = (0,0,0,0),
    exog: Optional[pd.DataFrame] = None,
    trend: Optional[str] = None,
    enforce_stationarity: bool = True,
    enforce_invertibility: bool = True
):
    """Ajusta un SARIMAX y devuelve el resultado de statsmodels."""
    model = SARIMAX(
        endog=y, exog=exog, order=order, seasonal_order=seasonal_order, trend=trend,
        enforce_stationarity=enforce_stationarity, enforce_invertibility=enforce_invertibility
    )
    res = model.fit(disp=False)
    return res

def fit_random_forest(
    X: pd.DataFrame, y: pd.Series,
    task: str = "regression",
    **kwargs
):
    """Entrena RandomForest para regresión o clasificación según 'task'."""
    if task == "regression":
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, **kwargs)
    else:
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, **kwargs)
    model.fit(X, y)
    return model

def fit_svm(
    X: pd.DataFrame, y: pd.Series,
    task: str = "regression",
    **kwargs
):
    """Entrena SVM (SVR o SVC) según 'task'."""
    if task == "regression":
        model = SVR(**kwargs)
    else:
        model = SVC(probability=True, **kwargs)
    model.fit(X, y)
    return model

def fit_cnn_1d(
    X: np.ndarray, y: np.ndarray,
    epochs: int = 20, batch_size: int = 64,
    metrics: Optional[List[str]] = None
):
    """CNN 1D sencilla para series (regresión)."""
    if not _TF_AVAILABLE:
        raise RuntimeError("TensorFlow no está disponible en este entorno.")
    if metrics is None:
        metrics = ["mae"]

    model = models.Sequential([
        layers.Conv1D(32, kernel_size=3, activation="relu", padding="same", input_shape=X.shape[1:]),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=metrics)
    history = model.fit(X, y, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=0)
    return model, history
# endregion

# region METRICS
# --------------
# 6) Métricas
# --------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred))
    }

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray]=None) -> Dict[str, Any]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    try:
        if y_proba is not None:
            if y_proba.ndim == 1:
                out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            else:
                out["roc_auc_macro"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        pass
    return out

def aic_bic_from_sarimax(result) -> Dict[str, float]:
    return {"AIC": float(result.aic), "BIC": float(result.bic)}
# endregion

# region HELPERS_CNN
# -------------------
# 7) Helper para ventanas deslizantes (CNN u otros modelos secuenciales)
# -------------------
def build_sliding_windows(series: pd.Series, window_size: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    s = series.dropna().values.astype("float32")
    X, y = [], []
    for i in range(len(s) - window_size):
        X.append(s[i:i+window_size])
        y.append(s[i+window_size])
    X = np.array(X)[:, :, None]  # (n_samples, timesteps, 1)
    y = np.array(y)
    return X, y
# endregion
