import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Dynamic DSS — Decision Matrix & Uncertainty Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Preset Business Scenarios (1-Click Switching for Live Demos)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "Shipping Partner Selection (NileCart E-Commerce)": {
        "company": "NileCart E-Commerce",
        "problem": (
            "NileCart ships ~4,500 orders/month across Egypt and faces rising shipping "
            "costs, delivery delays, and parcel damage complaints. Select the optimal primary shipping partner."
        ),
        "criteria": pd.DataFrame(
            {
                "Criterion": [
                    "Shipping Cost (EGP)",
                    "Delivery Time (Days)",
                    "Quality Score (1-10)",
                    "Damage Risk (%)",
                    "Expected Profit (k EGP)",
                ],
                "Direction": [
                    "Cost (Lower is Better)",
                    "Cost (Lower is Better)",
                    "Benefit (Higher is Better)",
                    "Cost (Lower is Better)",
                    "Benefit (Higher is Better)",
                ],
                "Weight": [0.30, 0.25, 0.20, 0.15, 0.10],
            }
        ),
        "dm_data": pd.DataFrame(
            {
                "Alternative": ["Bosta", "Aramex", "Mylerz", "DHL Express"],
                "Shipping Cost (EGP)": [55.0, 72.0, 60.0, 115.0],
                "Delivery Time (Days)": [2.2, 2.0, 2.8, 1.4],
                "Quality Score (1-10)": [8.2, 8.8, 7.5, 9.6],
                "Damage Risk (%)": [2.5, 1.5, 3.2, 0.6],
                "Expected Profit (k EGP)": [180.0, 165.0, 155.0, 120.0],
            }
        ),
        "states": pd.DataFrame(
            {
                "State of Nature": ["High Demand (6,500 orders)", "Medium Demand (4,500 orders)", "Low Demand (2,500 orders)"],
                "Probability": [0.30, 0.50, 0.20],
            }
        ),
        "payoff_data": pd.DataFrame(
            {
                "Alternative": ["Bosta", "Aramex", "Mylerz", "DHL Express"],
                "High Demand (6,500 orders)": [250.0, 230.0, 210.0, 195.0],
                "Medium Demand (4,500 orders)": [180.0, 165.0, 155.0, 120.0],
                "Low Demand (2,500 orders)": [80.0, 105.0, 65.0, 40.0],
            }
        ),
    },
    "Warehouse Expansion Location": {
        "company": "Misr Logistics Group",
        "problem": (
            "Select the best city to open a new regional distribution hub balancing "
            "lease cost, transit time, infrastructure quality, and demand uncertainty."
        ),
        "criteria": pd.DataFrame(
            {
                "Criterion": ["Annual Lease (k EGP)", "Avg Transit (Hrs)", "Hub Readiness (1-10)", "Flood/Delay Risk (%)"],
                "Direction": ["Cost (Lower is Better)", "Cost (Lower is Better)", "Benefit (Higher is Better)", "Cost (Lower is Better)"],
                "Weight": [0.35, 0.25, 0.25, 0.15],
            }
        ),
        "dm_data": pd.DataFrame(
            {
                "Alternative": ["10th of Ramadan", "6th of October", "Borg El Arab"],
                "Annual Lease (k EGP)": [420.0, 490.0, 360.0],
                "Avg Transit (Hrs)": [3.5, 3.0, 4.8],
                "Hub Readiness (1-10)": [8.7, 9.2, 7.6],
                "Flood/Delay Risk (%)": [1.5, 1.2, 2.8],
            }
        ),
        "states": pd.DataFrame(
            {
                "State of Nature": ["Economic Boom", "Stable Growth", "Slowdown"],
                "Probability": [0.25, 0.50, 0.25],
            }
        ),
        "payoff_data": pd.DataFrame(
            {
                "Alternative": ["10th of Ramadan", "6th of October", "Borg El Arab"],
                "Economic Boom": [320.0, 350.0, 260.0],
                "Stable Growth": [210.0, 200.0, 185.0],
                "Slowdown": [95.0, 60.0, 110.0],
            }
        ),
    },
}


# ---------------------------------------------------------------------------
# Fast Vectorized Decision Algorithms (Cached Pure NumPy)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute_decision_matrix(
    matrix_values: tuple,
    weights_tuple: tuple,
    types_tuple: tuple,
    alternatives_tuple: tuple,
    criteria_tuple: tuple,
):
    X = np.array(matrix_values, dtype=float)
    w = np.array(weights_tuple, dtype=float)
    alts = list(alternatives_tuple)
    crits = list(criteria_tuple)

    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    span = col_max - col_min

    norm = np.ones_like(X, dtype=float)
    for j in range(X.shape[1]):
        if span[j] > 1e-12:
            if types_tuple[j].startswith("Benefit"):
                norm[:, j] = (X[:, j] - col_min[j]) / span[j]
            else:
                norm[:, j] = (col_max[j] - X[:, j]) / span[j]

    weighted = norm * w
    scores = weighted.sum(axis=1)

    res_df = pd.DataFrame(
        {
            "Alternative": alts,
            "Weighted Score": np.round(scores, 4),
            "Rank": pd.Series(scores).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values("Rank")

    return (
        pd.DataFrame(norm, index=alts, columns=crits).round(4),
        pd.DataFrame(weighted, index=alts, columns=crits).round(4),
        res_df,
    )


@st.cache_data(show_spinner=False)
def compute_uncertainty_analysis(
    payoff_values: tuple,
    probs_tuple: tuple,
    alternatives_tuple: tuple,
    states_tuple: tuple,
):
    """
    Technique 2: Decision Analysis under Uncertainty & Risk
    - Maximax (Optimistic): max_i (max_j P_ij)
    - Maximin (Conservative): max_i (min_j P_ij)
    - Minimax Regret: min_i (max_j (max_k P_kj - P_ij))
    - Expected Monetary Value (EMV): max_i sum_j (p_j * P_ij)
    """
    P = np.array(payoff_values, dtype=float)
    probs = np.array(probs_tuple, dtype=float)
    alts = list(alternatives_tuple)
    states = list(states_tuple)

    maximax = P.max(axis=1)
    maximin = P.min(axis=1)
    col_best = P.max(axis=0)
    regret_matrix = col_best - P
    max_regret = regret_matrix.max(axis=1)
    emv = P @ probs

    res_df = pd.DataFrame(
        {
            "Alternative": alts,
            "Maximax (Optimistic)": np.round(maximax, 2),
            "Maximin (Conservative)": np.round(maximin, 2),
            "Max Regret": np.round(max_regret, 2),
            "EMV": np.round(emv, 2),
            "EMV Rank": pd.Series(emv).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values("EMV Rank")

    regret_df = pd.DataFrame(np.round(regret_matrix, 2), index=alts, columns=states)
    regret_df["Max Regret"] = np.round(max_regret, 2)

    winners = {
        "Maximax": alts[int(np.argmax(maximax))],
        "Maximin": alts[int(np.argmax(maximin))],
        "Minimax Regret": alts[int(np.argmin(max_regret))],
        "EMV": alts[int(np.argmax(emv))],
    }
    return regret_df, res_df, winners


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def load_scenario(name: str):
    sc = SCENARIOS[name]
    st.session_state.company_name = sc["company"]
    st.session_state.problem_desc = sc["problem"]
    st.session_state.criteria_df = sc["criteria"].copy()
    st.session_state.dm_data_df = sc["dm_data"].copy()
    st.session_state.states_df = sc["states"].copy()
    st.session_state.payoff_data_df = sc["payoff_data"].copy()


if "criteria_df" not in st.session_state:
    load_scenario("Shipping Partner Selection (NileCart E-Commerce)")

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚡ DSS Control Panel")
    selected_scenario = st.selectbox("Load Preset Scenario", list(SCENARIOS.keys()))
    if st.button("Reset / Load Selected Scenario", use_container_width=True):
        load_scenario(selected_scenario)
        st.rerun()

    st.divider()
    live_mode = st.toggle("Live Auto-Recalculate", value=True, help="Updates results instantly on any edit")
    st.subheader("C. Select Techniques")
    use_dm = st.checkbox("1. Weighted Decision Matrix", value=True)
    use_unc = st.checkbox("2. Decision Analysis (Uncertainty & Risk)", value=True)

# ---------------------------------------------------------------------------
# Main Title
# ---------------------------------------------------------------------------
st.title("📦 Dynamic Decision Support System (DSS)")
st.caption("Weighted Decision Matrix + Decision Analysis (Uncertainty & Risk) · Instant Live Recalculation")

# ---------------------------------------------------------------------------
# A. Problem Definition
# ---------------------------------------------------------------------------
with st.expander("A. Problem Definition", expanded=True):
    col_a1, col_a2 = st.columns([1, 2])
    with col_a1:
        company_name = st.text_input("Company / Organization Name", key="company_name")
    with col_a2:
        problem_desc = st.text_area("Business Problem Description", key="problem_desc", height=70)

# ---------------------------------------------------------------------------
# B. Dynamic Data Input (Both Techniques Share the Same Alternatives!)
# ---------------------------------------------------------------------------
st.header("B. Dynamic Data Input")

tab_in_dm, tab_in_unc = st.tabs(
    ["📋 1. Decision Matrix Inputs (Criteria & Weights)", "🎲 2. Uncertainty & Risk Inputs (Payoff Table & Probabilities)"]
)

with tab_in_dm:
    c1, c2 = st.columns([1.05, 1.95], gap="large")
    with c1:
        st.subheader("Criteria & Weights")
        st.caption("Add, rename, or delete criteria dynamically.")
        edited_criteria = st.data_editor(
            st.session_state.criteria_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Criterion": st.column_config.TextColumn("Criterion Name", required=True),
                "Direction": st.column_config.SelectboxColumn(
                    "Direction",
                    options=["Cost (Lower is Better)", "Benefit (Higher is Better)"],
                    default="Cost (Lower is Better)",
                    required=True,
                ),
                "Weight": st.column_config.NumberColumn("Weight", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"),
            },
            key="criteria_editor",
        )

    edited_criteria = edited_criteria.dropna(subset=["Criterion"]).copy()
    edited_criteria["Criterion"] = edited_criteria["Criterion"].astype(str).str.strip()
    edited_criteria = edited_criteria[edited_criteria["Criterion"] != ""]
    edited_criteria["Weight"] = pd.to_numeric(edited_criteria["Weight"], errors="coerce").fillna(0.1)
    edited_criteria["Direction"] = edited_criteria["Direction"].fillna("Cost (Lower is Better)")

    if len(edited_criteria) < 1:
        st.error("Please keep at least 1 criterion.")
        st.stop()

    crit_names = edited_criteria["Criterion"].tolist()
    crit_types = edited_criteria["Direction"].tolist()
    raw_weights = edited_criteria["Weight"].to_numpy(dtype=float)
    w_sum = raw_weights.sum()
    if w_sum <= 0:
        st.error("Total criteria weight must be greater than 0.")
        st.stop()
    norm_weights = raw_weights / w_sum

    dm_df = st.session_state.dm_data_df.copy()
    if "Alternative" not in dm_df.columns:
        dm_df.insert(0, "Alternative", [f"Option {i+1}" for i in range(len(dm_df))])
    for col in crit_names:
        if col not in dm_df.columns:
            dm_df[col] = 1.0
    dm_df = dm_df[["Alternative"] + crit_names]

    with c2:
        st.subheader("Alternatives & Criterion Values")
        st.caption("Add or remove alternatives (`+` at bottom) and edit any score.")
        edited_dm_data = st.data_editor(
            dm_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="dm_data_editor",
        )

    st.session_state.dm_data_df = edited_dm_data.copy()
    edited_dm_data = edited_dm_data.dropna(subset=["Alternative"]).copy()
    edited_dm_data["Alternative"] = edited_dm_data["Alternative"].astype(str).str.strip()
    edited_dm_data = edited_dm_data[edited_dm_data["Alternative"] != ""]
    for col in crit_names:
        edited_dm_data[col] = pd.to_numeric(edited_dm_data[col], errors="coerce").fillna(0.0)

    if not np.isclose(w_sum, 1.0):
        st.info(f"Criteria weights sum to **{w_sum:.2f}** — auto-normalized to **1.00**.")

with tab_in_unc:
    u1, u2 = st.columns([1.0, 2.0], gap="large")
    with u1:
        st.subheader("States of Nature & Probabilities")
        st.caption("Add, rename, or delete demand/market states.")
        edited_states = st.data_editor(
            st.session_state.states_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "State of Nature": st.column_config.TextColumn("State of Nature", required=True),
                "Probability": st.column_config.NumberColumn("Probability", min_value=0.0, max_value=1.0, step=0.05, format="%.2f"),
            },
            key="states_editor",
        )

    edited_states = edited_states.dropna(subset=["State of Nature"]).copy()
    edited_states["State of Nature"] = edited_states["State of Nature"].astype(str).str.strip()
    edited_states = edited_states[edited_states["State of Nature"] != ""]
    edited_states["Probability"] = pd.to_numeric(edited_states["Probability"], errors="coerce").fillna(0.1)

    if len(edited_states) < 1:
        st.error("Please keep at least 1 State of Nature.")
        st.stop()

    state_names = edited_states["State of Nature"].tolist()
    raw_probs = edited_states["Probability"].to_numpy(dtype=float)
    p_sum = raw_probs.sum()
    if p_sum <= 0:
        st.error("Total probability must be greater than 0.")
        st.stop()
    norm_probs = raw_probs / p_sum

    # Sync alternatives from Decision Matrix tab so both techniques evaluate identical alternatives!
    alts_list = edited_dm_data["Alternative"].tolist()
    payoff_df = st.session_state.payoff_data_df.copy()
    payoff_sync = pd.DataFrame({"Alternative": alts_list})
    for st_name in state_names:
        if st_name in payoff_df.columns:
            mapping = dict(zip(payoff_df["Alternative"], payoff_df[st_name]))
            payoff_sync[st_name] = [float(mapping.get(a, 100.0)) for a in alts_list]
        else:
            payoff_sync[st_name] = 100.0

    with u2:
        st.subheader("Payoff Table (Expected Profit / Payoff)")
        st.caption("Automatically synced with your Alternatives list. Edit payoffs below:")
        edited_payoff = st.data_editor(
            payoff_sync,
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            disabled=["Alternative"],
            key="payoff_editor",
        )

    st.session_state.payoff_data_df = edited_payoff.copy()
    for st_name in state_names:
        edited_payoff[st_name] = pd.to_numeric(edited_payoff[st_name], errors="coerce").fillna(0.0)

    if not np.isclose(p_sum, 1.0):
        st.info(f"Probabilities sum to **{p_sum:.2f}** — auto-normalized to **1.00**.")

if len(edited_dm_data) < 2:
    st.warning("Please enter at least 2 alternatives to compare.")
    st.stop()

run_now = live_mode or st.button("⚡ Calculate / Recalculate Decision", type="primary", use_container_width=True)
if not run_now:
    st.stop()

# ---------------------------------------------------------------------------
# Compute Results (Cached & Vectorized)
# ---------------------------------------------------------------------------
alts_tuple = tuple(edited_dm_data["Alternative"].tolist())
dm_norm_df, dm_weighted_df, dm_res = compute_decision_matrix(
    tuple(map(tuple, edited_dm_data[crit_names].to_numpy(dtype=float))),
    tuple(norm_weights.tolist()),
    tuple(crit_types),
    alts_tuple,
    tuple(crit_names),
)

regret_df, unc_res, unc_winners = compute_uncertainty_analysis(
    tuple(map(tuple, edited_payoff[state_names].to_numpy(dtype=float))),
    tuple(norm_probs.tolist()),
    alts_tuple,
    tuple(state_names),
)

best_dm = dm_res.iloc[0]
best_emv = unc_res.iloc[0]

# ---------------------------------------------------------------------------
# D. Results & Recommendation
# ---------------------------------------------------------------------------
st.header("D. Results & Recommendation")

k1, k2, k3, k4 = st.columns(4)
k1.metric("1. Decision Matrix (#1)", best_dm["Alternative"], f"Score: {best_dm['Weighted Score']:.4f}")
k2.metric("2. EMV Risk (#1)", best_emv["Alternative"], f"EMV: {best_emv['EMV']:.2f}")
k3.metric("Maximin / Minimax Regret", f"{unc_winners['Maximin']}", f"Regret: {unc_winners['Minimax Regret']}")
consensus = "Agreement ✅" if best_dm["Alternative"] == best_emv["Alternative"] else "Divergence ⚠️"
k4.metric("DM vs. EMV Consensus", consensus, company_name)

tab_res, tab_comp, tab_math = st.tabs(
    ["📊 Rankings & Recommendation", "⚖️ Comparison & Payoff Chart", "🔍 Step-by-Step Verification"]
)

with tab_res:
    r1, r2 = st.columns(2)
    if use_dm:
        with r1:
            st.subheader("1. Weighted Decision Matrix")
            st.dataframe(dm_res, use_container_width=True, hide_index=True)
    if use_unc:
        with r2:
            st.subheader("2. Uncertainty & Risk Analysis")
            st.dataframe(unc_res, use_container_width=True, hide_index=True)

    st.markdown("#### Decision Criteria Summary (Uncertainty & Risk)")
    c_sum1, c_sum2, c_sum3, c_sum4 = st.columns(4)
    c_sum1.info(f"**Maximax (Optimistic):**\n{unc_winners['Maximax']}")
    c_sum2.info(f"**Maximin (Conservative):**\n{unc_winners['Maximin']}")
    c_sum3.info(f"**Minimax Regret:**\n{unc_winners['Minimax Regret']}")
    c_sum4.info(f"**Expected Value (EMV):**\n{unc_winners['EMV']}")

    if best_dm["Alternative"] == best_emv["Alternative"]:
        st.success(
            f"**Recommended Decision for {company_name}: {best_dm['Alternative']}** — "
            f"Both Weighted Decision Matrix ({best_dm['Weighted Score']:.4f}) and EMV ({best_emv['EMV']:.2f}) agree on #1."
        )
    else:
        st.warning(
            f"**Techniques Diverge on #1:** Weighted Decision Matrix selects **{best_dm['Alternative']}** "
            f"(Score: {best_dm['Weighted Score']:.4f}), whereas EMV selects **{best_emv['Alternative']}** "
            f"(EMV: {best_emv['EMV']:.2f})."
        )

    merged_export = pd.merge(dm_res, unc_res, on="Alternative")
    st.download_button(
        "⬇️ Download Combined Results (CSV)",
        data=merged_export.to_csv(index=False).encode("utf-8"),
        file_name="dss_decision_matrix_uncertainty.csv",
        mime="text/csv",
    )

with tab_comp:
    ch1, ch2 = st.columns(2)
    with ch1:
        fig_dm = px.bar(
            dm_res,
            x="Alternative",
            y="Weighted Score",
            text_auto=".3f",
            title="Weighted Decision Matrix Scores",
            color="Alternative",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_dm.update_layout(yaxis_range=[0, 1.05], showlegend=False)
        st.plotly_chart(fig_dm, use_container_width=True)

    with ch2:
        fig_emv = px.bar(
            unc_res,
            x="Alternative",
            y="EMV",
            text_auto=".1f",
            title="Expected Monetary Value (EMV) Across Demand States",
            color="Alternative",
            color_discrete_sequence=px.colors.qualitative.Prism,
        )
        fig_emv.update_layout(showlegend=False)
        st.plotly_chart(fig_emv, use_container_width=True)

    st.markdown(
        """
**Why do Decision Matrix and Uncertainty Analysis sometimes recommend different alternatives?**
- **Weighted Decision Matrix** evaluates *multi-criteria operational trade-offs* (cost, speed, quality, risk) using normalized scores and weights.
- **Decision Analysis under Uncertainty & Risk** evaluates *financial payoffs across uncertain future states* (High/Medium/Low demand). An aggressive low-cost option can lead in **EMV** and **Maximax**, while a balanced option often wins **Maximin** and **Minimax Regret** for downside protection.
"""
    )

with tab_math:
    st.subheader("1. Weighted Decision Matrix — Intermediate Tables")
    st.write("**Min-Max Normalized Matrix**")
    st.dataframe(dm_norm_df, use_container_width=True)
    st.write("**Weighted Normalized Matrix (Normalized × Weight)**")
    st.dataframe(dm_weighted_df, use_container_width=True)

    st.divider()
    st.subheader("2. Uncertainty & Risk — Opportunity Loss (Regret) Table")
    st.write("**Regret Matrix ($R_{ij} = \\max_k(P_{kj}) - P_{ij}$)**")
    st.dataframe(regret_df, use_container_width=True)