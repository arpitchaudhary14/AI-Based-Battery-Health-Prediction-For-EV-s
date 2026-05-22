import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
st.set_page_config(page_title="EV Battery Health AI", layout="wide")
sns.set_style("whitegrid")
df = pd.read_csv("Battery_dataset.csv")
df.drop_duplicates(inplace=True)
features = ["cycle", "chV", "chT", "disV", "disT"]
target = "SOH"
X = df[features]
y = df[target]
imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
rf_model = RandomForestRegressor(
    n_estimators=150,
    max_depth=8,
    random_state=42
)
rf_model.fit(X_train, y_train)
pred = rf_model.predict(X_test)
st.title("🔋 AI Battery Health Prediction Dashboard For EV's")
st.sidebar.header("Input Battery Parameters")
cycle = st.sidebar.number_input("Cycle Number", min_value=1.0)
chV = st.sidebar.number_input("Charge Voltage (Cell Voltage in Volts)")
chT = st.sidebar.number_input("Charge Temperature (°C)")
disV = st.sidebar.number_input("Discharge Voltage (Cell Voltage in Volts)")
disT = st.sidebar.number_input("Discharge Temperature (°C)")
if st.sidebar.button("Predict Battery Health"):
    input_df = pd.DataFrame(
        [[cycle, chV, chT, disV, disT]],
        columns=features
    )
    input_data = imputer.transform(input_df)
    predicted_soh = rf_model.predict(input_data)[0]
    health_score = (predicted_soh / 100) * 10
    if predicted_soh > 85:
        condition = "Excellent"
        risk = "Low"
    elif predicted_soh > 70:
        condition = "Good"
        risk = "Low"
    elif predicted_soh > 50:
        condition = "Moderate"
        risk = "Medium"
    else:
        condition = "Poor"
        risk = "High"
    avg_deg = (df["SOH"].iloc[0] - df["SOH"].iloc[-1]) / df["cycle"].iloc[-1]
    remaining_cycles = predicted_soh / avg_deg if avg_deg != 0 else 0
    eol_threshold = 80
    cycles_to_eol = (predicted_soh - eol_threshold) / avg_deg if avg_deg != 0 else 0
    cycles_to_eol = max(0, cycles_to_eol)
    if predicted_soh > 80:
        recommendation = "Battery healthy. Continue normal usage."
    elif predicted_soh > 60:
        recommendation = "Avoid deep discharge and high temperature."
    else:
        recommendation = "Battery degradation high. Plan replacement."
    simulated_input = pd.DataFrame(
        [[cycle, chV, chT + 5, disV, disT + 5]],
        columns=features
    )
    simulated_input = imputer.transform(simulated_input)
    simulated_soh = rf_model.predict(simulated_input)[0]
    if "battery_id" in df.columns:
        df_copy = df.copy()
        input_vector = np.array([[cycle, chV, chT, disV, disT]])
        dataset_features = df_copy[features].values
        scaler = StandardScaler()
        dataset_scaled = scaler.fit_transform(dataset_features)
        input_scaled = scaler.transform(input_vector)
        distances = euclidean_distances(input_scaled, dataset_scaled)[0]
        df_copy["distance"] = distances
        similar = df_copy.sort_values("distance").head(10)
        ranking = similar.groupby("battery_id")["SOH"].mean().sort_values(ascending=False)
        best_battery = ranking.index[0]
        worst_battery = ranking.index[-1]
    else:
        best_battery = "N/A"
        worst_battery = "N/A"
    st.subheader("Battery Health Report")
    col1, col2 = st.columns(2)
    col1.metric("Battery SOH", f"{predicted_soh:.2f}%")
    col2.metric("Health Score", f"{health_score:.2f}/10")
    st.write("Condition:", condition)
    st.write("Risk Level:", risk)
    st.write("Remaining Life:", f"{remaining_cycles:.0f} cycles")
    st.write("Cycles to EOL:", f"{cycles_to_eol:.0f}")
    st.subheader("🔋 Battery Health Gauge")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_soh,
        title={'text': "Battery Health (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "white"},
            'steps': [
                {'range': [0, 50], 'color': "red"},
                {'range': [50, 70], 'color': "orange"},
                {'range': [70, 85], 'color': "yellow"},
                {'range': [85, 100], 'color': "green"}
            ]
        }
    ))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Recommendation")
    if condition in ["Excellent", "Good"]:
        st.success(recommendation)
    elif condition == "Moderate":
        st.warning(recommendation)
    else:
        st.error(recommendation)
    st.subheader("What-If Simulation (Temperature +5°C)")
    st.write(f"Predicted SOH: **{simulated_soh:.2f}%**")
    st.subheader("Battery Comparison")
    st.write("Best Battery (Similar Conditions):", best_battery)
    st.write("Worst Battery (Similar Conditions):", worst_battery)
    st.subheader("Model Performance Graphs")
    fig2, axs = plt.subplots(3, 1, figsize=(7, 10))
    axs[0].scatter(y_test, pred)
    axs[0].plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        'r--'
    )
    axs[0].set_title("Actual vs Predicted")
    residuals = y_test - pred
    axs[1].hist(residuals, bins=20)
    axs[1].set_title("Residual Distribution")
    axs[2].plot(y_test.values, label="Actual")
    axs[2].plot(pred, label="Predicted")
    axs[2].legend()
    axs[2].set_title("Trend")
    fig2.tight_layout()
    st.pyplot(fig2)
    st.subheader("Battery Degradation Curve")
    fig3, ax3 = plt.subplots()
    ax3.plot(df["cycle"], df["SOH"])
    ax3.set_xlabel("Cycle Number")
    ax3.set_ylabel("State of Health (%)")
    ax3.set_title("Battery Degradation Over Charging Cycles")
    st.pyplot(fig3)