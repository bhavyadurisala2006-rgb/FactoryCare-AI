import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="FactoryCare AI",
    page_icon="🏭",
    layout="wide"
)

# ---------------- SAMPLE DATA ----------------

if "inventory" not in st.session_state:

    st.session_state.inventory = pd.DataFrame({
        "Part": ["Bearing", "Motor", "Belt", "Filter", "Pump"],
        "Stock": [8, 4, 25, 6, 3],
        "Minimum Stock": [15, 8, 10, 12, 5]
    })

machines = pd.DataFrame({
    "Machine": ["M-101", "M-102", "M-103", "M-104"],
    "Criticality": [5, 3, 4, 2],
    "Vibration": [90, 20, 65, 35],
    "Temperature": [95, 40, 80, 50],
    "Failures": [3, 0, 2, 1]
})

inventory = st.session_state.inventory

# ---------------- DEMAND PREDICTION ----------------

@st.cache_resource
def train_model():

    rng = np.random.default_rng(42)

    parts = ["Bearing", "Motor", "Belt", "Filter", "Pump"]
    baselines = [25, 12, 35, 18, 10]

    history = {}
    training_rows = []

    for code, part in enumerate(parts):

        values = []

        for month in range(24):
            demand = max(
                1,
                int(
                    baselines[code]
                    + month * 0.15
                    + 3 * np.sin(month / 3)
                    + rng.normal(0, 2)
                )
            )
            values.append(demand)

        history[part] = values

        for month in range(3, 24):
            training_rows.append([
                code,
                month,
                values[month - 1],
                np.mean(values[month - 3:month]),
                values[month]
            ])

    data = pd.DataFrame(
        training_rows,
        columns=["PartCode", "Month", "Previous", "Average3", "Demand"]
    )

    X = data[["PartCode", "Month", "Previous", "Average3"]]
    y = data["Demand"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model, history, parts


model, history, parts = train_model()

forecasts = {}

for code, part in enumerate(parts):

    values = history[part]

    features = pd.DataFrame([[
        code,
        24,
        values[-1],
        np.mean(values[-3:])
    ]], columns=["PartCode", "Month", "Previous", "Average3"])

    forecasts[part] = max(
        1,
        round(float(model.predict(features)[0]))
    )

# ---------------- MAINTENANCE PRIORITY ----------------

def calculate_priority(row):

    criticality_score = row["Criticality"] / 5 * 100
    vibration_score = row["Vibration"]
    temperature_score = np.clip(
        (row["Temperature"] - 30) / 70 * 100, 0, 100
    )
    failure_score = min(row["Failures"] / 5 * 100, 100)

    score = (
        criticality_score * 0.35
        + vibration_score * 0.25
        + temperature_score * 0.20
        + failure_score * 0.20
    )

    return round(score, 1)


machines["Priority Score"] = machines.apply(
    calculate_priority, axis=1
)

def priority_label(score):

    if score >= 70:
        return "Critical"
    elif score >= 45:
        return "High"
    elif score >= 25:
        return "Medium"
    return "Low"


machines["Priority"] = machines["Priority Score"].apply(
    priority_label
)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏭 FactoryCare AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Inventory",
        "Demand Forecast",
        "Maintenance",
        "AI Recommendations",
        "Alerts"
    ]
)

st.sidebar.caption("Smart Manufacturing Assistant")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("FactoryCare AI Dashboard")
    st.write("Smart Spare Parts and Maintenance Planner")

    low_stock = len(
        inventory[inventory["Stock"] < inventory["Minimum Stock"]]
    )

    critical = len(
        machines[machines["Priority"] == "Critical"]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Machines", len(machines))
    c2.metric("Spare Parts", len(inventory))
    c3.metric("Low Stock Parts", low_stock)
    c4.metric("Critical Machines", critical)

    st.subheader("Machine Maintenance Overview")

    fig = px.bar(
        machines,
        x="Machine",
        y="Priority Score",
        color="Priority",
        title="Machine Priority Scores",
        range_y=[0, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Inventory Overview")

    st.dataframe(inventory, use_container_width=True)

    st.info(
        "FactoryCare AI helps reduce machine downtime "
        "and unnecessary inventory costs."
    )

# ---------------- INVENTORY ----------------

elif page == "Inventory":

    st.title("Spare Parts Inventory")

    st.dataframe(inventory, use_container_width=True)

    st.subheader("Update Stock")

    selected = st.selectbox(
        "Select spare part",
        inventory["Part"].tolist()
    )

    current_stock = int(
        inventory.loc[
            inventory["Part"] == selected, "Stock"
        ].iloc[0]
    )

    new_stock = st.number_input(
        "Enter available stock",
        min_value=0,
        value=current_stock
    )

    if st.button("Update Inventory"):

        st.session_state.inventory.loc[
            st.session_state.inventory["Part"] == selected,
            "Stock"
        ] = new_stock

        st.success("Inventory updated successfully!")

        st.rerun()

    st.subheader("Stock Status")

    for _, row in inventory.iterrows():

        if row["Stock"] < row["Minimum Stock"]:
            st.error(f"{row['Part']}: Low stock!")
        else:
            st.success(f"{row['Part']}: Stock sufficient")

# ---------------- DEMAND FORECAST ----------------

elif page == "Demand Forecast":

    st.title("AI Spare Parts Demand Forecast")

    st.write(
        "Random Forest predicts next-month demand "
        "using historical spare parts consumption."
    )

    part = st.selectbox("Select spare part", parts)

    st.metric(
        "Predicted Next Month Demand",
        f"{forecasts[part]} units"
    )

    chart_data = pd.DataFrame({
        "Month": range(1, 25),
        "Demand": history[part]
    })

    fig = px.line(
        chart_data,
        x="Month",
        y="Demand",
        markers=True,
        title=f"{part} - Historical Monthly Usage"
    )

    fig.add_scatter(
        x=[25],
        y=[forecasts[part]],
        mode="markers",
        name="Predicted Demand",
        marker=dict(size=12, color="red")
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"AI predicts approximately {forecasts[part]} "
        f"{part} units will be needed next month."
    )

# ---------------- MAINTENANCE ----------------

elif page == "Maintenance":

    st.title("Maintenance Prioritization")

    st.write(
        "Machines are ranked using criticality, vibration, "
        "temperature and previous failures."
    )

    result = machines.sort_values(
        "Priority Score", ascending=False
    )

    st.dataframe(result, use_container_width=True)

    fig = px.bar(
        result,
        x="Machine",
        y="Priority Score",
        color="Priority",
        range_y=[0, 100],
        title="Maintenance Priority Ranking"
    )

    st.plotly_chart(fig, use_container_width=True)

    for _, row in result.iterrows():

        st.write(
            f"**{row['Machine']}** — "
            f"{row['Priority']} ({row['Priority Score']}/100)"
        )

# ---------------- AI RECOMMENDATIONS ----------------

elif page == "AI Recommendations":

    st.title("AI Recommendations")

    st.write("Suggested actions based on factory data.")

    for _, row in machines.iterrows():

        if row["Priority"] in ["Critical", "High"]:

            st.warning(
                f"Inspect {row['Machine']} first. "
                f"Priority score: {row['Priority Score']}."
            )

    for _, row in inventory.iterrows():

        if row["Stock"] < row["Minimum Stock"]:

            part = row["Part"]
            demand = forecasts[part]

            reorder = max(
                0,
                demand + row["Minimum Stock"] - row["Stock"]
            )

            st.info(
                f"Reorder {reorder} units of {part}. "
                f"Available stock: {row['Stock']}, "
                f"predicted demand: {demand}."
            )

    st.success(
        "These recommendations help reduce downtime "
        "and prevent spare part shortages."
    )

# ---------------- ALERTS ----------------

elif page == "Alerts":

    st.title("Factory Alerts")

    alerts_found = False

    for _, row in inventory.iterrows():

        if row["Stock"] < row["Minimum Stock"]:

            st.error(
                f"LOW STOCK: {row['Part']} "
                f"has only {row['Stock']} units."
            )

            alerts_found = True

    for _, row in machines.iterrows():

        if row["Priority"] in ["Critical", "High"]:

            st.warning(
                f"MAINTENANCE ALERT: {row['Machine']} "
                f"requires attention. "
                f"Priority: {row['Priority']}."
            )

            alerts_found = True

    if not alerts_found:
        st.success("No active alerts!")

# ---------------- FOOTER ----------------

st.sidebar.divider()
st.sidebar.caption("FactoryCare AI | TCS Hackathon Demo")

