
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FactoryCare AI",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background-color: #142d4e;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    color: #17365d;
    font-size: 32px;
    font-weight: 800;
}
.sub-title {
    color: #64748b;
    font-size: 15px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. SAMPLE FACTORY DATA
# =====================================================

if "inventory" not in st.session_state:

    st.session_state.inventory = pd.DataFrame({
        "Part": [
            "Bearing", "Motor", "Belt", "Filter", "Pump"
        ],
        "Stock": [8, 4, 25, 6, 3],
        "Minimum Stock": [15, 8, 10, 12, 5],
        "Lead Time (Days)": [7, 14, 5, 10, 12],
        "Unit Cost": [500, 5000, 300, 200, 3500]
    })

if "machines" not in st.session_state:

    st.session_state.machines = pd.DataFrame({
        "Machine": ["M-101", "M-102", "M-103", "M-104", "M-105"],
        "Criticality": [5, 3, 4, 2, 5],
        "Vibration": [90, 20, 65, 35, 80],
        "Temperature": [95, 40, 80, 50, 85],
        "Previous Failures": [3, 0, 2, 1, 4],
        "Production Impact": [5, 2, 4, 2, 5],
        "Required Part": [
            "Bearing", "Belt", "Motor", "Filter", "Pump"
        ]
    })

inventory = st.session_state.inventory.copy()
machines = st.session_state.machines.copy()

# =====================================================
# 4. HISTORICAL DEMAND DATA
# =====================================================

@st.cache_resource
def train_demand_model():

    rng = np.random.default_rng(42)

    parts = [
        "Bearing", "Motor", "Belt", "Filter", "Pump"
    ]

    base_demand = [25, 12, 35, 18, 10]

    history = {}
    training_data = []

    for code, part in enumerate(parts):

        monthly_usage = []

        for month in range(24):

            usage = max(
                1,
                int(
                    base_demand[code]
                    + month * 0.15
                    + 3 * np.sin(month / 3)
                    + rng.normal(0, 2)
                )
            )

            monthly_usage.append(usage)

        history[part] = monthly_usage

        for month in range(3, 24):

            training_data.append([
                code,
                month,
                monthly_usage[month - 1],
                np.mean(monthly_usage[month - 3:month]),
                monthly_usage[month]
            ])

    data = pd.DataFrame(
        training_data,
        columns=[
            "PartCode", "Month",
            "PreviousUsage", "AverageUsage", "Demand"
        ]
    )

    X = data[
        ["PartCode", "Month", "PreviousUsage", "AverageUsage"]
    ]

    y = data["Demand"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model, history, parts


model, history, parts = train_demand_model()

# =====================================================
# 5. DEMAND FORECASTING
# =====================================================

forecasts = {}

for code, part in enumerate(parts):

    values = history[part]

    features = pd.DataFrame([[
        code,
        24,
        values[-1],
        np.mean(values[-3:])
    ]], columns=[
        "PartCode", "Month",
        "PreviousUsage", "AverageUsage"
    ])

    predicted = model.predict(features)[0]

    forecasts[part] = max(1, round(float(predicted)))

# =====================================================
# 6. MAINTENANCE PRIORITY CALCULATION
# =====================================================

def calculate_priority(row):

    criticality = row["Criticality"] / 5 * 100

    vibration = np.clip(row["Vibration"], 0, 100)

    temperature = np.clip(
        (row["Temperature"] - 30) / 70 * 100,
        0, 100
    )

    failures = min(
        row["Previous Failures"] / 5 * 100,
        100
    )

    production = row["Production Impact"] / 5 * 100

    score = (
        criticality * 0.25
        + vibration * 0.20
        + temperature * 0.20
        + failures * 0.20
        + production * 0.15
    )

    return round(score, 1)


def get_priority(score):

    if score >= 70:
        return "Critical"
    elif score >= 50:
        return "High"
    elif score >= 30:
        return "Medium"
    else:
        return "Low"


machines["Priority Score"] = machines.apply(
    calculate_priority, axis=1
)

machines["Priority"] = machines["Priority Score"].apply(
    get_priority
)

# =====================================================
# 7. REORDER CALCULATION
# =====================================================

def calculate_reorder(row):

    part = row["Part"]

    demand = forecasts[part]

    # Daily average demand
    daily_demand = demand / 30

    # Demand during supplier lead time
    lead_time_demand = daily_demand * row["Lead Time (Days)"]

    # Safety stock based on minimum stock
    safety_stock = row["Minimum Stock"]

    reorder_point = np.ceil(
        lead_time_demand + safety_stock
    )

    # Target stock: 1.5 months of forecast demand
    target_stock = np.ceil(demand * 1.5)

    reorder_quantity = max(
        0,
        int(target_stock - row["Stock"])
    )

    return (
        int(reorder_point),
        reorder_quantity
    )


inventory["Predicted Demand"] = inventory["Part"].map(
    forecasts
)

inventory["Reorder Point"] = inventory.apply(
    lambda row: calculate_reorder(row)[0],
    axis=1
)

inventory["Reorder Quantity"] = inventory.apply(
    lambda row: calculate_reorder(row)[1],
    axis=1
)

inventory["Status"] = inventory.apply(
    lambda row:
    "Low Stock" if row["Stock"] <= row["Reorder Point"]
    else "Available",
    axis=1
)

# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🏭 FactoryCare AI")

st.sidebar.caption(
    "Smart Manufacturing Assistant"
)

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Inventory Management",
        "Demand Forecasting",
        "Maintenance Priority",
        "AI Recommendations",
        "Alerts",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered planning for smarter manufacturing."
)

st.sidebar.caption("TCS Hackathon Project")

# =====================================================
# 9. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<p class="main-title">Factory Overview Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">Real-time sample factory inventory '
        'and maintenance insights</p>',
        unsafe_allow_html=True
    )

    total_machines = len(machines)

    low_stock = len(
        inventory[inventory["Status"] == "Low Stock"]
    )

    critical_machines = len(
        machines[machines["Priority"] == "Critical"]
    )

    total_parts = len(inventory)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Machines", total_machines)

    c2.metric("Spare Parts", total_parts)

    c3.metric("Low Stock Items", low_stock)

    c4.metric("Critical Machines", critical_machines)

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Machine Priority Overview")

        fig = px.bar(
            machines,
            x="Machine",
            y="Priority Score",
            color="Priority",
            range_y=[0, 100],
            title="Machine Risk Scores"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Inventory Status")

        fig = px.pie(
            inventory,
            names="Status",
            title="Spare Parts Availability",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Top Maintenance Priorities")

    st.dataframe(
        machines.sort_values(
            "Priority Score", ascending=False
        )[[
            "Machine", "Priority Score", "Priority"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "FactoryCare AI combines demand forecasting, "
        "inventory monitoring and maintenance planning."
    )

# =====================================================
# 10. INVENTORY MANAGEMENT
# =====================================================

elif page == "Inventory Management":

    st.title("📦 Spare Parts Inventory Management")

    st.write(
        "Monitor stock, update inventory and identify "
        "spare parts that require reordering."
    )

    st.subheader("Current Inventory")

    edited_inventory = st.data_editor(
        inventory[[
            "Part", "Stock", "Minimum Stock",
            "Lead Time (Days)", "Unit Cost"
        ]],
        use_container_width=True,
        hide_index=True,
        disabled=["Part"],
        column_config={
            "Stock": st.column_config.NumberColumn(
                min_value=0, step=1
            ),
            "Minimum Stock": st.column_config.NumberColumn(
                min_value=0, step=1
            ),
            "Lead Time (Days)": st.column_config.NumberColumn(
                min_value=1, step=1
            )
        }
    )

    if st.button("💾 Save Inventory Changes"):

        st.session_state.inventory = edited_inventory.copy()

        st.success("Inventory successfully updated!")

        st.rerun()

    st.divider()

    st.subheader("Stock Analysis")

    st.dataframe(
        inventory[[
            "Part", "Stock", "Minimum Stock",
            "Predicted Demand", "Reorder Point",
            "Reorder Quantity", "Status"
        ]],
        use_container_width=True,
        hide_index=True
    )

    for _, row in inventory.iterrows():

        if row["Status"] == "Low Stock":

            st.error(
                f"⚠️ {row['Part']} stock is below its "
                f"reorder point. Suggested reorder: "
                f"{row['Reorder Quantity']} units."
            )

        else:

            st.success(
                f"{row['Part']}: Stock is currently sufficient."
            )

# =====================================================
# 11. DEMAND FORECASTING
# =====================================================

elif page == "Demand Forecasting":

    st.title("📈 AI-Based Demand Forecasting")

    st.write(
        "Random Forest Regression predicts next-month "
        "spare parts requirements using historical usage."
    )

    selected_part = st.selectbox(
        "Select Spare Part",
        parts
    )

    predicted_demand = forecasts[selected_part]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Demand",
        f"{predicted_demand} units"
    )

    col2.metric(
        "Previous Month Usage",
        f"{history[selected_part][-1]} units"
    )

    col3.metric(
        "3-Month Average",
        f"{np.mean(history[selected_part][-3:]):.1f} units"
    )

    st.divider()

    st.subheader("Historical Usage and Prediction")

    chart_data = pd.DataFrame({
        "Month": list(range(1, 25)),
        "Usage": history[selected_part]
    })

    fig = px.line(
        chart_data,
        x="Month",
        y="Usage",
        markers=True,
        title=f"{selected_part} Monthly Consumption"
    )

    fig.add_scatter(
        x=[25],
        y=[predicted_demand],
        mode="markers+text",
        name="Predicted Demand",
        text=["Forecast"],
        textposition="top center",
        marker=dict(size=14, color="red")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        f"AI predicts approximately {predicted_demand} "
        f"units of {selected_part} will be needed next month."
    )

    st.caption(
        "Model: Random Forest Regression. "
        "Training data is synthetic demonstration data."
    )

# =====================================================
# 12. MAINTENANCE PRIORITIZATION
# =====================================================

elif page == "Maintenance Priority":

    st.title("🔧 Maintenance Prioritization")

    st.write(
        "Identify machines that require immediate attention "
        "using machine condition and operational criticality."
    )

    result = machines.sort_values(
        "Priority Score",
        ascending=False
    )

    st.subheader("Machine Priority Ranking")

    st.dataframe(
        result[[
            "Machine", "Criticality", "Vibration",
            "Temperature", "Previous Failures",
            "Priority Score", "Priority"
        ]],
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        result,
        x="Machine",
        y="Priority Score",
        color="Priority",
        range_y=[0, 100],
        title="Maintenance Priority Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Machine Health Details")

    selected_machine = st.selectbox(
        "Select Machine",
        machines["Machine"].tolist()
    )

    machine = machines[
        machines["Machine"] == selected_machine
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric("Vibration", f"{machine['Vibration']}%")

    b.metric("Temperature", f"{machine['Temperature']}°C")

    c.metric("Priority Score", machine["Priority Score"])

    st.warning(
        f"{selected_machine} has {machine['Priority']} "
        "maintenance priority."
    )

    st.write(
        f"Required spare part: **{machine['Required Part']}**"
    )

    st.write(
        f"Previous failures: **{machine['Previous Failures']}**"
    )

# =====================================================
# 13. AI RECOMMENDATIONS
# =====================================================

elif page == "AI Recommendations":

    st.title("🤖 AI Recommendations")

    st.write(
        "Actionable recommendations based on inventory, "
        "predicted demand and machine health."
    )

    st.subheader("Maintenance Recommendations")

    ranked = machines.sort_values(
        "Priority Score",
        ascending=False
    )

    for _, row in ranked.iterrows():

        if row["Priority"] in ["Critical", "High"]:

            st.warning(
                f"**{row['Machine']} – {row['Priority']}**\n\n"
                f"Priority score: {row['Priority Score']}/100. "
                f"Check vibration, temperature and previous failures. "
                f"Schedule inspection."
            )

    st.divider()

    st.subheader("Spare Parts Purchase Recommendations")

    for _, row in inventory.iterrows():

        if row["Status"] == "Low Stock":

            st.info(
                f"**{row['Part']}**\n\n"
                f"Current stock: {row['Stock']} units.\n\n"
                f"Predicted demand: {row['Predicted Demand']} units.\n\n"
                f"Supplier lead time: {row['Lead Time (Days)']} days.\n\n"
                f"Suggested order quantity: "
                f"{row['Reorder Quantity']} units."
            )

    st.divider()

    st.subheader("Combined Planning Advice")

    for _, machine in ranked.iterrows():

        part = machine["Required Part"]

        part_data = inventory[
            inventory["Part"] == part
        ].iloc[0]

        if (
            machine["Priority"] in ["Critical", "High"]
            and part_data["Status"] == "Low Stock"
        ):

            st.error(
                f"URGENT: {machine['Machine']} requires "
                f"maintenance and its required part ({part}) "
                f"is below the reorder point. Prioritize "
                f"procurement and maintenance coordination."
            )

    st.success(
        "Recommendations are generated from the current "
        "sample factory data."
    )

# =====================================================
# 14. ALERTS
# =====================================================

elif page == "Alerts":

    st.title("🔔 Factory Alerts")

    st.write(
        "Monitor inventory shortages and machines "
        "that need maintenance."
    )

    alert_count = 0

    st.subheader("Inventory Alerts")

    for _, row in inventory.iterrows():

        if row["Status"] == "Low Stock":

            st.error(
                f"LOW STOCK: {row['Part']} has only "
                f"{row['Stock']} units. "
                f"Reorder point: {row['Reorder Point']}."
            )

            alert_count += 1

    st.subheader("Maintenance Alerts")

    for _, row in machines.iterrows():

        if row["Priority"] in ["Critical", "High"]:

            st.warning(
                f"{row['Machine']}: {row['Priority']} "
                f"priority. Score: {row['Priority Score']}/100."
            )

            alert_count += 1

    if alert_count == 0:

        st.success("No active alerts. Factory operations look normal.")

    else:

        st.info(f"Total active alerts: {alert_count}")

# =====================================================
# 15. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About FactoryCare AI")

    st.subheader("Problem Statement")

    st.write(
        "Manufacturing industries struggle to balance spare "
        "parts availability with maintenance costs. "
        "Unexpected machine failures and spare parts shortages "
        "cause production delays and increased operating costs."
    )

    st.subheader("Our Solution")

    st.write(
        "FactoryCare AI is an intelligent decision-support "
        "application that predicts spare parts demand, "
        "monitors inventory, prioritizes machine maintenance "
        "and generates actionable recommendations."
    )

    st.subheader("Main Technologies")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Random Forest Regression
    - Plotly
    """)

    st.subheader("Business Benefits")

    st.success("Reduces the risk of production downtime.")

    st.success("Helps avoid unnecessary spare parts inventory.")

    st.success("Improves maintenance planning.")

    st.success("Supports faster operational decisions.")

    st.info(
        "This hackathon prototype uses synthetic factory "
        "data. Real deployment would require integration "
        "with actual industrial records and sensor systems."
    )

# =====================================================
# 16. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "FactoryCare AI | Smart Manufacturing"
)

st.sidebar.caption(
    "TCS Hackathon Demonstration"
)
