# %% [markdown]
# # $\color{#dda}{\text{Mexico Earthquake Predictor}}$
# **Proyecto de demostración** — predicción de sismos en México usando datos históricos del UNAM/SSN.
# Dataset: `groudon.xlsx`

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler

# Importamos utilidades del proyecto
from funky import (
    load_excel, drop_redundant_and_nulls,
    standardize_and_normalize, kmeans_position_discretization,
    windowed_stats_by_position,
    transform_log, transform_yeojohnson, inverse_transform,
    fit_sarimax, fit_random_forest,
    regression_metrics, aic_bic_from_sarimax,
    build_sliding_windows
)

# %% [markdown]
# ## $\color{#dda}{\text{1. Carga y limpieza de datos}}$

# %%
DATA_PATH = "groudon.xlsx"
df_raw = load_excel(DATA_PATH)
print(f"Raw shape: {df_raw.shape}")
print(df_raw.head(3))

# %%
# Convertir magnitud a numérico y parsear fechas
df_raw["Magnitud"] = pd.to_numeric(df_raw["Magnitud"], errors="coerce")
df_raw["Fecha"] = pd.to_datetime(df_raw["Fecha"], dayfirst=True, errors="coerce")
df_raw["Año"] = df_raw["Fecha"].dt.year
df_raw["Mes"] = df_raw["Fecha"].dt.month

# Eliminar nulos en columnas clave
df = df_raw.dropna(subset=["Latitud", "Longitud", "Magnitud", "Profundidad", "Año"]).copy()
df = df.reset_index(drop=True)

print(f"Clean shape: {df.shape}")
print(f"Rango de fechas: {df['Fecha'].min().date()} → {df['Fecha'].max().date()}")
print(f"Magnitud: {df['Magnitud'].min():.1f} – {df['Magnitud'].max():.1f}")
print(f"Profundidad: {df['Profundidad'].min():.1f} – {df['Profundidad'].max():.1f} km")

# %% [markdown]
# ## $\color{#dda}{\text{2. Mapa general — todos los sismos históricos}}$

# %%
# Normalizamos tamaño de marcadores por magnitud
mag_norm = (df["Magnitud"] - df["Magnitud"].min()) / (df["Magnitud"].max() - df["Magnitud"].min())
df["marker_size"] = 4 + mag_norm * 18

fig_map = go.Figure()

fig_map.add_trace(go.Scattermapbox(
    lat=df["Latitud"],
    lon=df["Longitud"],
    mode="markers",
    marker=dict(
        size=df["marker_size"],
        color=df["Magnitud"],
        colorscale="Inferno",
        cmin=df["Magnitud"].min(),
        cmax=df["Magnitud"].max(),
        colorbar=dict(title="Magnitud", thickness=12),
        opacity=0.7,
    ),
    text=df.apply(
        lambda r: f"📅 {r['Fecha'].date()}<br>🔴 Mag: {r['Magnitud']}<br>⬇️ Prof: {r['Profundidad']} km",
        axis=1
    ),
    hoverinfo="text",
    name="Sismos históricos"
))

fig_map.update_layout(
    title=dict(text="<b>Sismos históricos en México</b>", font=dict(size=20), x=0.5),
    mapbox=dict(
        style="carto-darkmatter",
        center=dict(lat=23.5, lon=-102.5),
        zoom=4.2
    ),
    margin=dict(l=0, r=0, t=50, b=0),
    height=600,
    paper_bgcolor="#0f0f0f",
    font_color="white"
)

fig_map.show()

# %% [markdown]
# ## $\color{#dda}{\text{3. Análisis exploratorio}}$

# %%
# --- Sismos por año ---
yearly = df.groupby("Año").agg(
    count=("Magnitud", "count"),
    mag_mean=("Magnitud", "mean"),
    mag_max=("Magnitud", "max")
).reset_index()

fig_eda = make_subplots(
    rows=2, cols=2,
    subplot_titles=[
        "Sismos por año", "Magnitud promedio anual",
        "Distribución de magnitudes", "Profundidad vs Magnitud"
    ]
)

fig_eda.add_trace(go.Bar(x=yearly["Año"], y=yearly["count"], marker_color="#e84545", name="Cantidad"), row=1, col=1)
fig_eda.add_trace(go.Scatter(x=yearly["Año"], y=yearly["mag_mean"], mode="lines+markers",
                              line=dict(color="#f5a623", width=2), name="Mag. promedio"), row=1, col=2)
fig_eda.add_trace(go.Histogram(x=df["Magnitud"], nbinsx=40, marker_color="#53d8fb",
                                name="Distribución mag.", opacity=0.8), row=2, col=1)
fig_eda.add_trace(go.Scatter(x=df["Profundidad"], y=df["Magnitud"], mode="markers",
                              marker=dict(color="#a29bfe", opacity=0.4, size=4),
                              name="Prof. vs Mag."), row=2, col=2)

fig_eda.update_layout(
    height=650, showlegend=False,
    title=dict(text="<b>Análisis exploratorio de sismos</b>", x=0.5, font=dict(size=18)),
    template="plotly_dark", paper_bgcolor="#111"
)
fig_eda.show()

# %% [markdown]
# ## $\color{#dda}{\text{4. Clustering por posición (KMeans)}}$

# %%
N_CLUSTERS = 10
df_km, kmeans_model = kmeans_position_discretization(
    df, lat_col="Latitud", lon_col="Longitud",
    n_clusters=N_CLUSTERS, random_state=42, prefix="zona"
)

fig_clusters = px.scatter_mapbox(
    df_km.dropna(subset=["zona_cluster"]),
    lat="Latitud", lon="Longitud",
    color="zona_cluster_lbl",
    size="Magnitud",
    hover_data={"Magnitud": True, "Profundidad": True, "Año": True},
    mapbox_style="carto-darkmatter",
    center=dict(lat=23.5, lon=-102.5),
    zoom=4,
    height=550,
    title="<b>Clustering de zonas sísmicas (KMeans)</b>",
    color_discrete_sequence=px.colors.qualitative.Bold
)
fig_clusters.update_layout(
    paper_bgcolor="#0f0f0f", font_color="white",
    title=dict(x=0.5, font=dict(size=18))
)
fig_clusters.show()

# %%
# Perfil de cada cluster
cluster_profile = df_km.groupby("zona_cluster").agg(
    n_sismos=("Magnitud", "count"),
    mag_media=("Magnitud", "mean"),
    mag_max=("Magnitud", "max"),
    prof_media=("Profundidad", "mean"),
    lat_centro=("Latitud", "mean"),
    lon_centro=("Longitud", "mean")
).round(2).reset_index()

print(cluster_profile.to_string(index=False))

# %% [markdown]
# ## $\color{#dda}{\text{5. Features para predicción}}$

# %%
# Ordenar cronológicamente
df_feat = df_km.sort_values("Fecha").copy()
df_feat = df_feat.dropna(subset=["zona_cluster", "Magnitud", "Profundidad", "Latitud", "Longitud"])

# Features temporales
df_feat["dias_desde_inicio"] = (df_feat["Fecha"] - df_feat["Fecha"].min()).dt.days
df_feat["mes_sin"] = np.sin(2 * np.pi * df_feat["Mes"] / 12)
df_feat["mes_cos"] = np.cos(2 * np.pi * df_feat["Mes"] / 12)

# Features de lag (magnitudes previas por zona)
df_feat = df_feat.sort_values(["zona_cluster", "Fecha"])
df_feat["mag_lag1"] = df_feat.groupby("zona_cluster")["Magnitud"].shift(1)
df_feat["mag_lag2"] = df_feat.groupby("zona_cluster")["Magnitud"].shift(2)
df_feat["mag_rolling3"] = df_feat.groupby("zona_cluster")["Magnitud"].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)

df_feat = df_feat.dropna(subset=["mag_lag1", "mag_lag2"])
print(f"Dataset con features: {df_feat.shape}")

FEATURES = ["Latitud", "Longitud", "Profundidad", "dias_desde_inicio",
            "mes_sin", "mes_cos", "mag_lag1", "mag_lag2", "mag_rolling3", "zona_cluster"]
TARGET = "Magnitud"

X_all = df_feat[FEATURES]
y_all = df_feat[TARGET]

# Train / test split temporal (80/20)
split_idx = int(len(df_feat) * 0.8)
X_train, X_test = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
y_train, y_test = y_all.iloc[:split_idx], y_all.iloc[split_idx:]
dates_test = df_feat["Fecha"].iloc[split_idx:]

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# %% [markdown]
# ## $\color{#dda}{\text{6. Modelos de predicción}}$
#
# Los modelos se cargan desde `models/` si ya existen; si no, se entrenan y se guardan ahí.

# %%
import os
import joblib

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def load_or_train(path, train_fn, label):
    """Carga un modelo joblib si existe; si no, lo entrena, guarda y avisa."""
    if os.path.exists(path):
        print(f"✅ [{label}] cargado desde {path}")
        return joblib.load(path)
    print(f"⏳ [{label}] no encontrado — entrenando...")
    model = train_fn()
    joblib.dump(model, path)
    print(f"💾 [{label}] guardado en {path}")
    return model

# %%
# --- 6a. Random Forest ---
rf_model = load_or_train(
    path=f"{MODELS_DIR}/rf_model.joblib",
    train_fn=lambda: fit_random_forest(X_train, y_train, task="regression"),
    label="Random Forest"
)
rf_pred_train = rf_model.predict(X_train)
rf_pred_test  = rf_model.predict(X_test)

print("=== Random Forest ===")
print("  Train:", regression_metrics(y_train, rf_pred_train))
print("  Test: ", regression_metrics(y_test,  rf_pred_test))

# %%
# --- 6b. RNN-LSTM ---
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models as keras_models

    WINDOW_SIZE = 30
    y_series_lstm = df_feat.set_index("Fecha")["Magnitud"].resample("D").mean().interpolate()
    X_lstm, y_lstm = build_sliding_windows(y_series_lstm, window_size=WINDOW_SIZE)

    split_lstm = int(len(X_lstm) * 0.8)
    X_lstm_tr, X_lstm_te = X_lstm[:split_lstm], X_lstm[split_lstm:]
    y_lstm_tr, y_lstm_te = y_lstm[:split_lstm], y_lstm[split_lstm:]

    _lstm_path = f"{MODELS_DIR}/lstm_model.keras"

    if os.path.exists(_lstm_path):
        lstm_model = tf.keras.models.load_model(_lstm_path)
        print("✅ [LSTM] cargado desde", _lstm_path)
    else:
        print("⏳ [LSTM] no encontrado — entrenando...")
        lstm_model = keras_models.Sequential([
            layers.Input(shape=(WINDOW_SIZE, 1)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1)
        ])
        lstm_model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        lstm_model.fit(
            X_lstm_tr, y_lstm_tr,
            epochs=30, batch_size=64,
            validation_split=0.1,
            verbose=1
        )
        lstm_model.save(_lstm_path)
        print(f"💾 [LSTM] guardado en {_lstm_path}")

    lstm_pred_te = lstm_model.predict(X_lstm_te, verbose=0).ravel()
    print("=== RNN-LSTM ===")
    print("  Test:", regression_metrics(y_lstm_te, lstm_pred_te))
    _lstm_ok = True
except Exception as e:
    print(f"LSTM skipped: {e}")
    lstm_pred_te = None
    _lstm_ok = False

# %% [markdown]
# ## $\color{#dda}{\text{7. Construcción del DataFrame de predicciones}}$

# %%
# Concatenamos predicciones al dataframe original para graficar fácilmente
df_preds = df_feat.iloc[split_idx:].copy()
df_preds["pred_rf"] = rf_pred_test
df_preds["tipo"] = "Real"

# DataFrame "espejo" para cada modelo
df_rf_plot = df_preds[["Fecha", "Latitud", "Longitud", "Profundidad", "zona_cluster", TARGET]].copy()
df_rf_plot["Magnitud_pred"] = rf_pred_test
df_rf_plot["modelo"] = "Random Forest"

# DataFrame histórico con etiqueta "Real"
df_hist_plot = df_feat.copy()
df_hist_plot["Magnitud_pred"] = df_hist_plot["Magnitud"]
df_hist_plot["modelo"] = "Real"

# DataFrame LSTM — alineamos fechas con la ventana usada
if _lstm_ok:
    lstm_dates = y_series_lstm.index[WINDOW_SIZE + split_lstm: WINDOW_SIZE + split_lstm + len(lstm_pred_te)]
    df_lstm_plot = pd.DataFrame({
        "Fecha": lstm_dates,
        "Magnitud": y_lstm_te,
        "Magnitud_pred": lstm_pred_te,
        "modelo": "LSTM"
    })
    # Rellenar columnas geoespaciales con la media global (referencia visual)
    for col in ["Latitud", "Longitud", "Profundidad", "zona_cluster"]:
        df_lstm_plot[col] = df_feat[col].mean() if col != "zona_cluster" else df_feat[col].mode()[0]
else:
    df_lstm_plot = pd.DataFrame()

# Concatenar todo — un dataframe maestro
base_cols = ["Fecha", "Latitud", "Longitud", "Profundidad", "zona_cluster", "Magnitud", "Magnitud_pred", "modelo"]
frames = [df_hist_plot[base_cols], df_rf_plot[base_cols]]
if not df_lstm_plot.empty:
    frames.append(df_lstm_plot[base_cols])

df_master = pd.concat(frames, ignore_index=True)
print(f"df_master shape: {df_master.shape}")
print(df_master["modelo"].value_counts())

# %% [markdown]
# ## $\color{#dda}{\text{8. Visualización de predicciones}}$

# %%
# --- 8a. Real vs predicho en el tiempo (test set) ---
fig_pred = go.Figure()

fig_pred.add_trace(go.Scatter(
    x=dates_test, y=y_test,
    mode="markers", marker=dict(color="#53d8fb", size=5, opacity=0.7),
    name="Real"
))
fig_pred.add_trace(go.Scatter(
    x=dates_test, y=rf_pred_test,
    mode="lines", line=dict(color="#e84545", width=1.5),
    name="Random Forest"
))
if _lstm_ok:
    fig_pred.add_trace(go.Scatter(
        x=df_lstm_plot["Fecha"], y=df_lstm_plot["Magnitud_pred"],
        mode="lines", line=dict(color="#a29bfe", width=1.5, dash="dot"),
        name="LSTM"
    ))

fig_pred.update_layout(
    title=dict(text="<b>Predicción de Magnitud — Conjunto de prueba</b>", x=0.5, font=dict(size=17)),
    xaxis_title="Fecha", yaxis_title="Magnitud",
    template="plotly_dark", paper_bgcolor="#111",
    legend=dict(orientation="h", y=1.1),
    height=450
)
fig_pred.show()

# %%
# --- 8b. Scatter: Real vs Predicho ---
n_scatter_cols = 2 if _lstm_ok else 1
scatter_titles = ["Random Forest"] + (["LSTM"] if _lstm_ok else [])
fig_scatter = make_subplots(rows=1, cols=n_scatter_cols, subplot_titles=scatter_titles)

fig_scatter.add_trace(go.Scatter(
    x=y_test, y=rf_pred_test, mode="markers",
    marker=dict(color="#e84545", opacity=0.5, size=5), name="RF"
), row=1, col=1)
fig_scatter.add_trace(go.Scatter(
    x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()],
    mode="lines", line=dict(color="white", dash="dash"), showlegend=False
), row=1, col=1)

if _lstm_ok:
    fig_scatter.add_trace(go.Scatter(
        x=y_lstm_te, y=lstm_pred_te, mode="markers",
        marker=dict(color="#a29bfe", opacity=0.5, size=5), name="LSTM"
    ), row=1, col=2)
    fig_scatter.add_trace(go.Scatter(
        x=[y_lstm_te.min(), y_lstm_te.max()], y=[y_lstm_te.min(), y_lstm_te.max()],
        mode="lines", line=dict(color="white", dash="dash"), showlegend=False
    ), row=1, col=2)

fig_scatter.update_layout(
    title=dict(text="<b>Real vs Predicho</b>", x=0.5, font=dict(size=17)),
    template="plotly_dark", paper_bgcolor="#111",
    xaxis_title="Real", yaxis_title="Predicho",
    height=420, showlegend=False
)
fig_scatter.show()

# %%
# --- 8c. Tabla de métricas comparativa ---
metrics_rf = regression_metrics(y_test, rf_pred_test)
rows_metrics = [{"Modelo": "Random Forest", **metrics_rf}]
if _lstm_ok:
    metrics_lstm = regression_metrics(y_lstm_te, lstm_pred_te)
    rows_metrics.append({"Modelo": "LSTM", **metrics_lstm})

df_metrics = pd.DataFrame(rows_metrics)

fig_table = go.Figure(data=[go.Table(
    header=dict(
        values=["<b>Modelo</b>"] + [f"<b>{c}</b>" for c in df_metrics.columns if c != "Modelo"],
        fill_color="#1a1a2e", font=dict(color="white", size=13),
        align="center"
    ),
    cells=dict(
        values=[df_metrics[c].round(4) for c in df_metrics.columns],
        fill_color="#16213e", font=dict(color="#a0c4ff", size=12),
        align="center"
    )
)])
fig_table.update_layout(
    title=dict(text="<b>Métricas de evaluación (test set)</b>", x=0.5, font=dict(size=16)),
    paper_bgcolor="#0f0f0f", height=200
)
fig_table.show()

# %% [markdown]
# ## $\color{#dda}{\text{9. Mapa de predicciones — dónde y qué magnitud predijeron los modelos}}$

# %%
# Usamos df_master filtrado solo por predicciones RF
df_pred_map = df_master[df_master["modelo"] == "Random Forest"].copy()
df_pred_map["error"] = (df_pred_map["Magnitud_pred"] - df_pred_map["Magnitud"]).abs()

fig_map_pred = px.scatter_mapbox(
    df_pred_map,
    lat="Latitud", lon="Longitud",
    color="error",
    size="Magnitud",
    color_continuous_scale="RdYlGn_r",
    hover_data={"Magnitud": True, "Magnitud_pred": ":.2f", "error": ":.2f"},
    mapbox_style="carto-darkmatter",
    center=dict(lat=23.5, lon=-102.5),
    zoom=4,
    height=600,
    title="<b>Error de predicción geoespacial — Random Forest</b>",
    labels={"error": "|Error|", "Magnitud": "Mag. real", "Magnitud_pred": "Mag. predicha"}
)
fig_map_pred.update_layout(
    paper_bgcolor="#0f0f0f", font_color="white",
    title=dict(x=0.5, font=dict(size=17))
)
fig_map_pred.show()

# %% [markdown]
# ## $\color{#dda}{\text{10. Feature Importance (Random Forest)}}$

# %%
feat_imp = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)

fig_imp = go.Figure(go.Bar(
    x=feat_imp.values,
    y=feat_imp.index,
    orientation="h",
    marker=dict(
        color=feat_imp.values,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="Importancia")
    )
))
fig_imp.update_layout(
    title=dict(text="<b>Feature Importance — Random Forest</b>", x=0.5, font=dict(size=17)),
    xaxis_title="Importancia", yaxis_title="",
    template="plotly_dark", paper_bgcolor="#111",
    height=420
)
fig_imp.show()

# %% [markdown]
# ## $\color{#dda}{\text{11. Predicción futura (próximos N días por zona)}}$

# %%
def predecir_futuro(modelo, df_feat, n_dias=90, zona=0):
    """
    Genera predicciones hacia adelante para una zona específica.
    Usa la última ventana conocida del dataset para construir features iterativos.
    """
    zona_df = df_feat[df_feat["zona_cluster"] == zona].sort_values("Fecha").copy()
    if len(zona_df) < 3:
        return pd.DataFrame()

    ultima_fecha = zona_df["Fecha"].max()
    lat = zona_df["Latitud"].mean()
    lon = zona_df["Longitud"].mean()
    prof = zona_df["Profundidad"].mean()
    dias_base = (ultima_fecha - df_feat["Fecha"].min()).days

    historial_mag = list(zona_df["Magnitud"].tail(3).values)
    predicciones = []

    for i in range(1, n_dias + 1):
        fecha_pred = ultima_fecha + pd.Timedelta(days=i)
        mes = fecha_pred.month
        dias = dias_base + i
        lag1 = historial_mag[-1]
        lag2 = historial_mag[-2]
        roll3 = np.mean(historial_mag[-3:])

        x_row = pd.DataFrame([{
            "Latitud": lat, "Longitud": lon, "Profundidad": prof,
            "dias_desde_inicio": dias,
            "mes_sin": np.sin(2 * np.pi * mes / 12),
            "mes_cos": np.cos(2 * np.pi * mes / 12),
            "mag_lag1": lag1, "mag_lag2": lag2, "mag_rolling3": roll3,
            "zona_cluster": zona
        }])

        mag_pred = modelo.predict(x_row)[0]
        mag_pred = float(np.clip(mag_pred, df_feat["Magnitud"].min(), df_feat["Magnitud"].max()))

        predicciones.append({
            "Fecha": fecha_pred, "Magnitud_pred": mag_pred,
            "zona_cluster": zona, "Latitud": lat, "Longitud": lon,
            "tipo": "Futuro"
        })
        historial_mag.append(mag_pred)

    return pd.DataFrame(predicciones)


# Predecir para todas las zonas
dfs_futuro = []
for zona_id in sorted(df_feat["zona_cluster"].dropna().unique()):
    dfs_futuro.append(predecir_futuro(rf_model, df_feat, n_dias=90, zona=int(zona_id)))

df_futuro = pd.concat(dfs_futuro, ignore_index=True)
print(f"Predicciones futuras: {df_futuro.shape}")

# %%
# Agregar predicciones futuras a df_master para graficado unificado
df_futuro_master = df_futuro.rename(columns={"Magnitud_pred": "Magnitud"}).copy()
df_futuro_master["Magnitud_pred"] = df_futuro_master["Magnitud"]
df_futuro_master["modelo"] = "Futuro RF"
df_futuro_master["Profundidad"] = np.nan

df_master_full = pd.concat([df_master, df_futuro_master], ignore_index=True)
print(f"df_master_full: {df_master_full.shape}")

# %%
# Visualización: histórico + futuro por zona
zonas_top = (df_feat.groupby("zona_cluster")["Magnitud"].count()
             .sort_values(ascending=False).head(4).index.tolist())

fig_futuro = make_subplots(
    rows=2, cols=2,
    subplot_titles=[f"Zona {z}" for z in zonas_top]
)

for i, zona_id in enumerate(zonas_top):
    r, c = divmod(i, 2)
    # Histórico real
    hist_z = df_feat[df_feat["zona_cluster"] == zona_id].sort_values("Fecha").tail(200)
    # Futuro
    fut_z  = df_futuro[df_futuro["zona_cluster"] == zona_id]

    fig_futuro.add_trace(go.Scatter(
        x=hist_z["Fecha"], y=hist_z["Magnitud"],
        mode="lines", line=dict(color="#53d8fb", width=1), name=f"Z{zona_id} Real",
        showlegend=(i == 0)
    ), row=r+1, col=c+1)

    fig_futuro.add_trace(go.Scatter(
        x=fut_z["Fecha"], y=fut_z["Magnitud_pred"],
        mode="lines", line=dict(color="#e84545", width=2, dash="dash"), name=f"Z{zona_id} Futuro",
        showlegend=(i == 0)
    ), row=r+1, col=c+1)

fig_futuro.update_layout(
    title=dict(text="<b>Predicción futura por zona sísmica — próximos 90 días</b>", x=0.5, font=dict(size=17)),
    template="plotly_dark", paper_bgcolor="#111",
    height=600,
    legend=dict(orientation="h", y=1.05)
)
fig_futuro.show()

# %%
# Mapa de predicciones futuras
fig_map_futuro = px.scatter_mapbox(
    df_futuro,
    lat="Latitud", lon="Longitud",
    color="Magnitud_pred",
    size="Magnitud_pred",
    color_continuous_scale="Inferno",
    hover_data={"Fecha": True, "Magnitud_pred": ":.2f", "zona_cluster": True},
    mapbox_style="carto-darkmatter",
    center=dict(lat=23.5, lon=-102.5),
    zoom=4,
    height=580,
    title="<b>Mapa de magnitudes predichas — próximos 90 días (RF)</b>",
    labels={"Magnitud_pred": "Mag. predicha"}
)
fig_map_futuro.update_layout(
    paper_bgcolor="#0f0f0f", font_color="white",
    title=dict(x=0.5, font=dict(size=17))
)
fig_map_futuro.show()

# %% [markdown]
# ## $\color{#dda}{\text{12. Resumen final}}$
#
# | Métrica | RF (test) | LSTM (test) |
# |---------|-----------|------------|
# | MAE | ← ver tabla sección 8 | ← |
# | RMSE | ← | ← |
# | R² | ← | ← |
#
# **Nota**: Predecir sismos es uno de los problemas más difíciles en geofísica. Los modelos
# de ML pueden capturar patrones estadísticos en datos históricos, pero **no pueden anticipar
# la física subyacente de la ruptura de fallas**. Este proyecto sirve como demostración de
# un pipeline completo de análisis y modelado, no como un sistema de alerta temprana.