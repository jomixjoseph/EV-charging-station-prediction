import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# Configuration and data/model loading
# Keep this app.py in the same folder as the CSV and PKL files.
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="EV Charging Analytics Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

def find_file(candidates):
    for candidate in candidates:
        path = BASE_DIR / candidate
        if path.exists():
            return path
    return None

@st.cache_data(show_spinner="Loading charging records...")
def load_csv(path_string):
    data = pd.read_csv(path_string)
    data = data.loc[:, ~data.columns.astype(str).str.startswith("Unnamed")]
    return data

@st.cache_resource(show_spinner="Loading regression models...")
def load_model(path_string):
    return joblib.load(path_string)

@st.cache_resource(show_spinner="Training the classification model...")
def train_classifier(path_string):
    data = pd.read_csv(path_string)
    data = data.loc[:, ~data.columns.astype(str).str.startswith("Unnamed")]
    median_demand = float(data["Demand"].median())
    features = [
        "Location", "ChargerType", "Start_Day", "Start_Weekday",
        "Start_Hour", "ChargerCompany", "Start_Month"
    ]
    X = data[features].copy()
    y = np.where(data["Demand"] >= median_demand, "High Demand", "Normal Demand")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    classifier = DecisionTreeClassifier(max_depth=3, random_state=42)
    classifier.fit(X_train, y_train)
    score = accuracy_score(y_test, classifier.predict(X_test))
    return classifier, median_demand, features, score

main_csv = find_file(["ChargingRecords_C3.csv", "ChargingRecords_C3 (1).csv"])
ts_csv = find_file([
    "ChargingRecords_C3.2(1).csv",
    "ChargingRecords_C3.2.csv",
    "ChargingRecords_C3.2 (1).csv",
])
model_paths = {
    "Linear Regression": find_file(["linear_model(1).pkl", "linear_model.pkl"]),
    "Decision Tree Regressor": find_file(["decision_tree_model.pkl"]),
    "Random Forest Regressor": find_file(["random_forest_model(1).pkl", "random_forest_model.pkl"]),
}

if main_csv is None:
    st.error("Could not find ChargingRecords_C3.csv. Put it in the same folder as app.py.")
    st.stop()
if ts_csv is None:
    st.error("Could not find ChargingRecords_C3.2(1).csv. Put it in the same folder as app.py.")
    st.stop()

df = load_csv(str(main_csv))
ts_df = load_csv(str(ts_csv))

required = {
    "UserID", "ChargerID", "ChargerCompany", "Location", "ChargerType",
    "Duration", "Demand", "Start_Year", "Start_Month", "Start_Day",
    "Start_Weekday", "Start_Hour", "End_Hour"
}
missing = sorted(required - set(df.columns))
if missing:
    st.error(f"The main CSV is missing required columns: {', '.join(missing)}")
    st.stop()

for col in ["Demand", "Duration", "Start_Year", "Start_Month", "Start_Day",
            "Start_Weekday", "Start_Hour", "Location", "ChargerType", "ChargerCompany"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Demand", "Duration", "Start_Year", "Start_Month", "Start_Day", "Start_Hour"])
df["Start_Timestamp"] = pd.to_datetime(
    dict(
        year=df["Start_Year"].astype(int),
        month=df["Start_Month"].astype(int),
        day=df["Start_Day"].astype(int),
        hour=df["Start_Hour"].astype(int),
    ),
    errors="coerce",
)
df = df.dropna(subset=["Start_Timestamp"]).copy()

classifier, demand_median, classifier_features, classifier_accuracy = train_classifier(str(main_csv))

st.title("⚡ EV Charging Analytics Dashboard")
st.caption("Charging usage overview • demand prediction • high-demand classification • time-series forecasting")

# Sidebar filters
st.sidebar.header("Dashboard filters")
locations = sorted(df["Location"].dropna().unique().tolist())
charger_types = sorted(df["ChargerType"].dropna().unique().tolist())
selected_locations = st.sidebar.multiselect("Location codes", locations, default=locations)
selected_types = st.sidebar.multiselect("Charger type codes", charger_types, default=charger_types)
filtered = df[
    df["Location"].isin(selected_locations) &
    df["ChargerType"].isin(selected_types)
].copy()
if filtered.empty:
    st.warning("No records match the selected filters. Choose at least one location and charger type.")
    st.stop()

# KPI row
total_sessions = len(filtered)
total_demand = filtered["Demand"].sum()
avg_demand = filtered["Demand"].mean()
avg_duration = filtered["Duration"].mean()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Charging sessions", f"{total_sessions:,.0f}")
k2.metric("Total demand", f"{total_demand:,.2f}")
k3.metric("Average session demand", f"{avg_demand:,.2f}")
k4.metric("Average duration", f"{avg_duration:,.1f} min")

tab_overview, tab_reg, tab_class, tab_ts, tab_predict = st.tabs([
    "Overview", "Regression", "Classification", "Time Series", "Predict new data"
])

with tab_overview:
    st.subheader("Charging demand by location and charger type")
    c1, c2 = st.columns(2)
    loc_summary = filtered.groupby("Location", as_index=False).agg(
        Sessions=("Demand", "size"), Total_Demand=("Demand", "sum")
    )
    type_summary = filtered.groupby("ChargerType", as_index=False).agg(
        Sessions=("Demand", "size"), Total_Demand=("Demand", "sum")
    )
    with c1:
        st.plotly_chart(px.bar(loc_summary, x="Location", y="Total_Demand",
                               title="Total demand by location", hover_data=["Sessions"]),
                        use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(type_summary, x="ChargerType", y="Total_Demand",
                               title="Total demand by charger type", hover_data=["Sessions"]),
                        use_container_width=True)

    st.subheader("Demand by time")
    hourly = filtered.groupby("Start_Hour", as_index=False)["Demand"].sum()
    weekday = filtered.groupby("Start_Weekday", as_index=False)["Demand"].sum()
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(px.line(hourly, x="Start_Hour", y="Demand", markers=True,
                                title="Demand by starting hour"), use_container_width=True)
    with c4:
        st.plotly_chart(px.bar(weekday, x="Start_Weekday", y="Demand",
                               title="Demand by weekday (0–6)"), use_container_width=True)

    st.subheader("Demand category distribution")
    if "Demand_Category" in filtered.columns:
        category = filtered["Demand_Category"].astype(str).value_counts().rename_axis("Category").reset_index(name="Sessions")
    else:
        category = pd.DataFrame({
            "Category": np.where(filtered["Demand"] >= demand_median, "High Demand", "Normal Demand")
        }).value_counts().reset_index(name="Sessions")
    st.plotly_chart(px.pie(category, names="Category", values="Sessions",
                           title="Session distribution"), use_container_width=True)

    with st.expander("View filtered records"):
        st.dataframe(filtered.drop(columns=["Start_Timestamp"], errors="ignore"),
                     use_container_width=True, hide_index=True)

with tab_reg:
    st.subheader("Regression: predicted session demand")
    available_models = [name for name, path in model_paths.items() if path is not None]
    if not available_models:
        st.error("No regression PKL files were found beside app.py.")
    else:
        model_name = st.selectbox("Select regression model", available_models,
                                  index=available_models.index("Random Forest Regressor")
                                  if "Random Forest Regressor" in available_models else 0)
        model = load_model(str(model_paths[model_name]))
        feature_names = list(getattr(model, "feature_names_in_", []))
        st.write("Model input features:", ", ".join(feature_names) if feature_names else "Model-defined feature order")
        if feature_names:
            sample = filtered[feature_names].dropna()
            if not sample.empty:
                sample = sample.sample(min(1000, len(sample)), random_state=42)
                preds = model.predict(sample[feature_names])
                actual = filtered.loc[sample.index, "Demand"]
                comparison = pd.DataFrame({"Actual demand": actual.values, "Predicted demand": preds})
                mae = float(np.mean(np.abs(comparison["Actual demand"] - comparison["Predicted demand"])))
                rmse = float(np.sqrt(np.mean((comparison["Actual demand"] - comparison["Predicted demand"]) ** 2)))
                r1, r2, r3 = st.columns(3)
                r1.metric("Sample MAE", f"{mae:.3f}")
                r2.metric("Sample RMSE", f"{rmse:.3f}")
                r3.metric("Sample size", f"{len(comparison):,}")
                st.plotly_chart(px.scatter(comparison, x="Actual demand", y="Predicted demand",
                                           title=f"{model_name}: actual vs predicted",
                                           opacity=0.65), use_container_width=True)
                st.caption("Metrics above are calculated on a random sample of the filtered records; they are an indicative dashboard check, not a fresh held-out evaluation.")
            else:
                st.info("No complete rows are available for this model's feature set under the current filters.")
        else:
            st.info("This saved model does not expose feature_names_in_; use the Predict new data tab to check its input requirements.")

with tab_class:
    st.subheader("Classification: high-demand session prediction")
    st.write(
        f"The classifier follows `calsstn.ipynb`: Decision Tree (max_depth=3), "
        f"with High Demand defined as session demand ≥ training-data median ({demand_median:.2f})."
    )
    st.metric("Classifier test accuracy (80/20 split)", f"{classifier_accuracy:.1%}")
    class_counts = pd.Series(classifier.predict(filtered[classifier_features]), name="Predicted category").value_counts().rename_axis("Category").reset_index(name="Sessions")
    st.plotly_chart(px.bar(class_counts, x="Category", y="Sessions",
                           title="Predicted high/normal demand sessions in filtered data"),
                    use_container_width=True)
    st.caption("Predictions are generated by the classifier trained at dashboard startup using the original C3 training data.")

with tab_ts:
    st.subheader("Time-series demand trends and forecast")
    ts_work = ts_df.copy()
    if "Demand" not in ts_work.columns or not {"Start_Year", "Start_Month", "Start_Day", "Start_Hour"}.issubset(ts_work.columns):
        st.error("The time-series CSV must contain Demand, Start_Year, Start_Month, Start_Day and Start_Hour.")
    else:
        ts_work["Demand"] = pd.to_numeric(ts_work["Demand"], errors="coerce")
        ts_work["Start_Timestamp"] = pd.to_datetime(
            dict(
                year=pd.to_numeric(ts_work["Start_Year"], errors="coerce"),
                month=pd.to_numeric(ts_work["Start_Month"], errors="coerce"),
                day=pd.to_numeric(ts_work["Start_Day"], errors="coerce"),
                hour=pd.to_numeric(ts_work["Start_Hour"], errors="coerce"),
            ), errors="coerce"
        )
        ts_work = ts_work.dropna(subset=["Start_Timestamp", "Demand"]).sort_values("Start_Timestamp")
        daily = ts_work.set_index("Start_Timestamp")["Demand"].resample("D").sum().asfreq("D", fill_value=0)
        hourly_ts = ts_work.set_index("Start_Timestamp")["Demand"].resample("h").sum()
        freq = st.radio("Trend granularity", ["Daily", "Hourly"], horizontal=True)
        series = daily if freq == "Daily" else hourly_ts
        st.plotly_chart(px.line(series.rename("Demand").reset_index(), x="Start_Timestamp",
                                y="Demand", title=f"{freq} total EV charging demand"),
                        use_container_width=True)

        if len(daily) >= 2:
            daily_trend = daily.rolling(7, min_periods=1).mean()
            alpha = 0.3
            smoothed = daily.ewm(alpha=alpha, adjust=False).mean()
            trend_fig = go.Figure()
            trend_fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Daily demand", opacity=0.45))
            trend_fig.add_trace(go.Scatter(x=daily_trend.index, y=daily_trend.values, name="7-day moving average"))
            trend_fig.add_trace(go.Scatter(x=smoothed.index, y=smoothed.values, name="Exponential smoothing"))
            trend_fig.update_layout(title="Daily demand: moving average and exponential smoothing",
                                    xaxis_title="Date", yaxis_title="Total demand")
            st.plotly_chart(trend_fig, use_container_width=True)

            horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
            # Iterative 7-day moving-average forecast, matching the notebook approach.
            history = list(daily.astype(float).values)
            ma_forecast = []
            for _ in range(horizon):
                next_value = float(np.mean(history[-7:])) if history else 0.0
                ma_forecast.append(next_value)
                history.append(next_value)
            future_dates = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
            forecast_fig = go.Figure()
            forecast_fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Historical daily demand"))
            forecast_fig.add_trace(go.Scatter(x=future_dates, y=ma_forecast, name="7-day moving-average forecast",
                                              line=dict(dash="dash")))
            forecast_fig.update_layout(title="Daily demand forecast", xaxis_title="Date", yaxis_title="Total demand")
            st.plotly_chart(forecast_fig, use_container_width=True)
            st.caption("Forecast is a simple baseline based on the notebook's 7-day moving-average method; it is not a separately trained forecasting model.")
        else:
            st.info("At least two daily observations are needed to display a forecast.")

with tab_predict:
    st.subheader("Predict new user input")
    st.write("Enter a new charging session. Coded location, charger type and company values follow the codes in your dataset.")
    with st.form("single_prediction_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            location_value = st.selectbox("Location code", locations, key="new_location")
            charger_type_value = st.selectbox("Charger type code", charger_types, key="new_type")
            company_values = sorted(df["ChargerCompany"].dropna().unique().tolist())
            company_value = st.selectbox("Charger company code", company_values)
        with p2:
            start_day_value = st.number_input("Start day (1–31)", min_value=1, max_value=31, value=15)
            weekday_value = st.selectbox("Start weekday (0–6)", list(range(7)), index=2)
            month_value = st.number_input("Start month (1–12)", min_value=1, max_value=12, value=6)
        with p3:
            start_hour_value = st.number_input("Start hour (0–23)", min_value=0, max_value=23, value=12)
            duration_value = st.number_input("Duration (minutes)", min_value=1, max_value=1440, value=60)
            reg_choice = st.selectbox("Regression model", available_models,
                                      index=available_models.index("Random Forest Regressor")
                                      if "Random Forest Regressor" in available_models else 0)
        submit_one = st.form_submit_button("Predict this session", type="primary")

    if submit_one:
        user_values = {
            "Location": location_value, "ChargerType": charger_type_value,
            "Start_Day": start_day_value, "Start_Weekday": weekday_value,
            "Start_Hour": start_hour_value, "ChargerCompany": company_value,
            "Start_Month": month_value, "Duration": duration_value,
        }
        reg_model = load_model(str(model_paths[reg_choice]))
        reg_features = list(getattr(reg_model, "feature_names_in_", []))
        if not reg_features:
            st.error("Could not identify the selected model's feature names.")
        else:
            reg_input = pd.DataFrame([[user_values[f] for f in reg_features]], columns=reg_features)
            predicted_demand = float(np.asarray(reg_model.predict(reg_input)).ravel()[0])
            class_input = pd.DataFrame([[user_values[f] for f in classifier_features]], columns=classifier_features)
            predicted_class = str(classifier.predict(class_input)[0])
            probability = None
            if hasattr(classifier, "predict_proba"):
                probability = float(np.max(classifier.predict_proba(class_input)[0]))
            a, b, c = st.columns(3)
            a.metric("Predicted demand", f"{predicted_demand:.3f}")
            b.metric("Predicted demand category", predicted_class)
            c.metric("Classifier confidence", f"{probability:.1%}" if probability is not None else "Not available")
            st.caption("Demand is predicted by the selected saved regression model. The category is predicted independently by the Decision Tree Classifier.")

    st.divider()
    st.subheader("Batch prediction from CSV")
    st.write("Upload a CSV containing the feature columns required by the selected regression model and the classifier. The app adds prediction columns and provides a downloadable result.")
    uploaded = st.file_uploader("Upload new session data (.csv)", type=["csv"], key="batch_csv")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            batch.columns = batch.columns.astype(str).str.strip()
            batch_model_name = st.selectbox("Regression model for batch", available_models, key="batch_model")
            batch_model = load_model(str(model_paths[batch_model_name]))
            batch_reg_features = list(getattr(batch_model, "feature_names_in_", []))
            needed = sorted(set(batch_reg_features + classifier_features) - set(batch.columns))
            if needed:
                st.error("Your uploaded file is missing these required columns: " + ", ".join(needed))
            else:
                batch_out = batch.copy()
                batch_out["Predicted_Demand"] = batch_model.predict(batch_out[batch_reg_features])
                batch_out["Predicted_Demand_Category"] = classifier.predict(batch_out[classifier_features])
                st.success(f"Generated predictions for {len(batch_out):,} rows.")
                st.dataframe(batch_out.head(100), use_container_width=True, hide_index=True)
                st.download_button(
                    "Download predictions CSV",
                    data=batch_out.to_csv(index=False).encode("utf-8"),
                    file_name="ev_charging_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

st.sidebar.divider()
st.sidebar.caption("Model and forecast outputs are decision-support estimates. Check input codes and model limitations before operational use.")
