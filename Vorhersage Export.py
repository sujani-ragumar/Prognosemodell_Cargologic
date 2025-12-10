import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    roc_auc_score
)

# -------------------------------------------------------------------
# 1. Daten laden & vorbereiten
# -------------------------------------------------------------------

DATEIPFAD = "./Data/cl_export.csv"

df_raw = pd.read_csv(DATEIPFAD, delimiter=",")
df_raw["am_action_date"] = pd.to_datetime(df_raw["am_action_date"])

# chronologisch sortieren
df_raw = df_raw.sort_values("am_action_date").reset_index(drop=True)

# -------------------------------------------------------------------
# 2. Export-Tonnen pro Tag berechnen (Tagesaggregation)
# -------------------------------------------------------------------

df_raw["export_tonnen"] = df_raw["am_exp_weight"] / 1000.0

daily = (
    df_raw.groupby(df_raw["am_action_date"].dt.date)["export_tonnen"]
    .sum()
    .reset_index()
    .rename(columns={"am_action_date": "datum", "export_tonnen": "tonnen"})
)

daily["datum"] = pd.to_datetime(daily["datum"])
daily = daily.sort_values("datum").reset_index(drop=True)

print("Gesamt verfügbare Kalendertage:", len(daily))

# nur die letzten 365 Kalendertage verwenden
if len(daily) > 365:
    daily = daily.tail(365).reset_index(drop=True)

print("Tage im Modell (nach Auswahl der letzten 365):", len(daily))
print(daily.head())

# -------------------------------------------------------------------
# 3. Feature Engineering für Zeitreihen
# -------------------------------------------------------------------

def create_features(df, target_col="tonnen"):
    df = df.copy()

    # Datumskomponenten
    df["year"] = df["datum"].dt.year
    df["month"] = df["datum"].dt.month
    df["day"] = df["datum"].dt.day
    df["dayofweek"] = df["datum"].dt.dayofweek
    df["weekofyear"] = df["datum"].dt.isocalendar().week.astype(int)

    # Lags
    df["lag_1"] = df[target_col].shift(1)
    df["lag_7"] = df[target_col].shift(7)
    df["lag_14"] = df[target_col].shift(14)

    # Rolling Means
    df["roll_mean_7"]  = df[target_col].shift(1).rolling(7).mean()
    df["roll_mean_14"] = df[target_col].shift(1).rolling(14).mean()
    df["roll_mean_28"] = df[target_col].shift(1).rolling(28).mean()

    # Zeilen mit NaN (Anfang) entfernen
    df = df.dropna().reset_index(drop=True)
    return df

daily_feat = create_features(daily)
print("Samples nach Feature Engineering:", len(daily_feat))

# -------------------------------------------------------------------
# 4. Feature-Matrix & Ziel / Train-Test-Split
# -------------------------------------------------------------------

all_feature_cols = [
    "year", "month", "day", "dayofweek", "weekofyear",
    "lag_1", "lag_7", "lag_14",
    "roll_mean_7", "roll_mean_14", "roll_mean_28"
]

feature_cols = [c for c in all_feature_cols if c in daily_feat.columns]

X = daily_feat[feature_cols]
y = daily_feat["tonnen"]

n_samples = len(daily_feat)
print(f"Samples nach Feature-Engineering: {n_samples}")

if n_samples < 3:
    print("WARNUNG: Sehr wenige Tage im Datensatz – es wird ohne Test-Set trainiert.")
    X_train, X_test = X, None
    y_train, y_test = y, None
else:
    split_index = int(n_samples * 0.8)
    split_index = max(1, min(split_index, n_samples - 1))

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

print(f"Train-Samples: {len(X_train)}, Test-Samples: {0 if X_test is None else len(X_test)}")

# -------------------------------------------------------------------
# 5. Modelle trainieren (Regression)
# -------------------------------------------------------------------

models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}

fitted_models = {}
results_reg = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    fitted_models[name] = model

    if X_test is not None and len(X_test) > 0:
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        if len(y_test) >= 2:
            r2 = r2_score(y_test, y_pred)
        else:
            r2 = None

        results_reg[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    else:
        results_reg[name] = {"MAE": None, "RMSE": None, "R2": None}

print("\nRegressionsergebnisse auf Testdaten:")
for name, metrics_ in results_reg.items():
    if metrics_["MAE"] is None:
        print(f"{name}: kein sinnvolles Test-Set (zu wenige Daten)")
    else:
        r2_str = "n/a" if metrics_["R2"] is None else f"{metrics_['R2']:.2f}"
        print(f"{name}: MAE={metrics_['MAE']:.2f}, RMSE={metrics_['RMSE']:.2f}, R2={r2_str}")

# -------------------------------------------------------------------
# 6. Logistic Regression als Klassifikation (z.B. hohe Auslastung)
# -------------------------------------------------------------------

threshold = y_train.median()
daily_feat["high_load"] = (daily_feat["tonnen"] > threshold).astype(int)

y_class = daily_feat["high_load"]
X_class = daily_feat[feature_cols]

if X_test is None or len(X_test) == 0:
    X_train_c, X_test_c = X_class, None
    y_train_c, y_test_c = y_class, None
else:
    X_train_c, X_test_c = X_class.iloc[:split_index], X_class.iloc[split_index:]
    y_train_c, y_test_c = y_class.iloc[:split_index], y_class.iloc[split_index:]

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_c, y_train_c)

print(f"\nLogistic Regression (Klassifikation hohe Auslastung > {threshold:.2f} t):")

if X_test_c is not None and len(X_test_c) > 0:
    y_pred_c = log_reg.predict(X_test_c)
    y_pred_proba_c = log_reg.predict_proba(X_test_c)[:, 1]

    acc = accuracy_score(y_test_c, y_pred_c)
    if len(np.unique(y_test_c)) > 1 and len(y_test_c) > 1:
        auc = roc_auc_score(y_test_c, y_pred_proba_c)
        print(f"Accuracy={acc:.3f}, ROC-AUC={auc:.3f}")
    else:
        print(f"Accuracy={acc:.3f}, ROC-AUC=n/a (zu wenige Klassen/Samples im Test)")
else:
    print("Kein Test-Set vorhanden – Logistic Regression nur trainiert, nicht evaluiert.")

# -------------------------------------------------------------------
# 7. Visualisierung: Ist vs. Vorhersage (Testperiode)
# -------------------------------------------------------------------

if X_test is not None and len(X_test) > 0:
    # Zeitreihe
    plt.figure(figsize=(12, 6))
    test_dates = daily_feat["datum"].iloc[split_index:]

    plt.plot(test_dates, y_test.values, label="Tatsächliche Tonnen", linewidth=2)

    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        plt.plot(test_dates, y_pred, label=f"Vorhersage {name}", alpha=0.8)

    plt.title("Tagesweise Export-Tonnen: Ist vs. Modellvorhersagen (Testperiode)")
    plt.xlabel("Datum")
    plt.ylabel("Tonnen pro Tag")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Scatterplots
    plt.figure(figsize=(12, 4))
    for i, (name, model) in enumerate(fitted_models.items(), start=1):
        plt.subplot(1, len(fitted_models), i)
        y_pred = model.predict(X_test)
        plt.scatter(y_test, y_pred, alpha=0.7)

        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

        plt.xlabel("Ist (Tonnen)")
        plt.ylabel("Prognose (Tonnen)")
        plt.title(name)

    plt.suptitle("Ist vs. Modellprognose – Vergleich der Modelle (Scatterplot)", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

# -------------------------------------------------------------------
# 8. Vorhersagefenster: 4 Wochen im Voraus (28 Tage)
# -------------------------------------------------------------------

def forecast_window(run_date):
    run_date = pd.Timestamp(run_date).normalize()
    start = run_date + pd.Timedelta(days=1)
    end = start + pd.Timedelta(weeks=4) - pd.Timedelta(days=1)
    return start, end

letztes_datum = daily["datum"].max()
run_date = letztes_datum

start_forecast, end_forecast = forecast_window(run_date)
print(f"\nVorhersagefenster basierend auf run_date={run_date.date()}:")
print(f"Start: {start_forecast.date()}, Ende: {end_forecast.date()}")

forecast_dates = pd.date_range(start=start_forecast, end=end_forecast, freq="D")

# -------------------------------------------------------------------
# 9. Forecast – autoregressiv mit bestem Modell
# -------------------------------------------------------------------

def prepare_full_series_for_forecast(daily_df):
    df = daily_df.copy()
    df = df.set_index("datum").asfreq("D")
    df["tonnen"] = df["tonnen"].fillna(0.0)
    return df

series_full = prepare_full_series_for_forecast(daily)

def create_single_day_features(df_series, current_date, feature_cols):
    if current_date not in df_series.index:
        df_series.loc[current_date, "tonnen"] = np.nan
        df_series.sort_index(inplace=True)

    # Lags
    df_series["lag_1"] = df_series["tonnen"].shift(1)
    df_series["lag_7"] = df_series["tonnen"].shift(7)
    df_series["lag_14"] = df_series["tonnen"].shift(14)

    # Rolling Means
    df_series["roll_mean_7"] = df_series["tonnen"].shift(1).rolling(7).mean()
    df_series["roll_mean_14"] = df_series["tonnen"].shift(1).rolling(14).mean()
    df_series["roll_mean_28"] = df_series["tonnen"].shift(1).rolling(28).mean()

    # Datumskomponenten
    feat_all = pd.DataFrame(index=[current_date])
    feat_all["year"] = current_date.year
    feat_all["month"] = current_date.month
    feat_all["day"] = current_date.day
    feat_all["dayofweek"] = current_date.dayofweek
    feat_all["weekofyear"] = current_date.isocalendar().week

    # Lags/Rollings übernehmen
    feat_all["lag_1"] = df_series.loc[current_date, "lag_1"]
    feat_all["lag_7"] = df_series.loc[current_date, "lag_7"]
    feat_all["lag_14"] = df_series.loc[current_date, "lag_14"]
    feat_all["roll_mean_7"] = df_series.loc[current_date, "roll_mean_7"]
    feat_all["roll_mean_14"] = df_series.loc[current_date, "roll_mean_14"]
    feat_all["roll_mean_28"] = df_series.loc[current_date, "roll_mean_28"]

    available_cols = [c for c in feature_cols if c in feat_all.columns]
    feat = feat_all[available_cols]

    return feat, df_series

# bestes Modell anhand R2 bestimmen
valid_results = {
    name: m for name, m in results_reg.items()
    if m["R2"] is not None and np.isfinite(m["R2"])
}

if valid_results:
    best_model_name = max(valid_results.items(), key=lambda kv: kv[1]["R2"])[0]
    print(f"\nBestes Regressionsmodell laut R2: {best_model_name}")
else:
    best_model_name = "GradientBoosting"
    print("\nKein sinnvolles R2 berechenbar – verwende GradientBoosting als Forecast-Modell.")

best_model = fitted_models[best_model_name]

forecast_values = []

for d in forecast_dates:
    X_f, series_full = create_single_day_features(series_full, d, feature_cols)

    if X_f.isna().any().any():
        X_f = X_f.fillna(0.0)

    y_pred_d = best_model.predict(X_f)[0]
    forecast_values.append(y_pred_d)
    series_full.loc[d, "tonnen"] = y_pred_d

forecast_df = pd.DataFrame({
    "datum": forecast_dates,
    "prognose_tonnen": forecast_values
})

print("\nBeispiel aus dem Vorhersagezeitraum:")
print(forecast_df.head())

# -------------------------------------------------------------------
# 10. Visualisierung: Prognosezeitraum + Wochenverteilung
# -------------------------------------------------------------------

plt.figure(figsize=(12, 6))
plt.plot(daily["datum"], daily["tonnen"], label="Historische Tonnen", linewidth=2)
plt.plot(forecast_df["datum"], forecast_df["prognose_tonnen"],
         label="Prognose Tonnen", linestyle="--", linewidth=2)
plt.axvline(run_date, color="gray", linestyle=":", label="Forecast-Run-Date")
plt.title("Export-Tonnen pro Tag: Historie und Prognose")
plt.xlabel("Datum")
plt.ylabel("Tonnen pro Tag")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

forecast_df["week"] = forecast_df["datum"].dt.isocalendar().week.astype(int)
forecast_df["year"] = forecast_df["datum"].dt.year

weekly_forecast = (
    forecast_df
    .groupby(["year", "week"])["prognose_tonnen"]
    .sum()
    .reset_index()
    .rename(columns={"prognose_tonnen": "sum_tonnen"})
)

plt.figure(figsize=(10, 4))
x_labels = weekly_forecast.apply(lambda r: f"{int(r['year'])}-KW{int(r['week'])}", axis=1)
plt.bar(x_labels, weekly_forecast["sum_tonnen"])
plt.xticks(rotation=45)
plt.ylabel("Tonnen pro Woche (Prognose)")
plt.title("Wochenverteilung der prognostizierten Auslastung")
plt.tight_layout()
plt.show()

forecast_df["weekday"] = forecast_df["datum"].dt.day_name()
weekday_forecast = forecast_df.groupby("weekday")["prognose_tonnen"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)

plt.figure(figsize=(8, 4))
plt.bar(weekday_forecast.index, weekday_forecast.values)
plt.xticks(rotation=45)
plt.ylabel("Ø Tonnen pro Tag (Prognose)")
plt.title("Durchschnittliche Auslastung nach Wochentag (Prognosezeitraum)")
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------
# 11. Feature Importances
# -------------------------------------------------------------------

def print_feature_importances(model, feature_names, model_name):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)
        print(f"\nFeature Importances für {model_name}:")
        print(imp_df)

print_feature_importances(fitted_models["RandomForest"], feature_cols, "RandomForest")
print_feature_importances(fitted_models["GradientBoosting"], feature_cols, "GradientBoosting")