import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Optional Scikit-Criteria integration (mentioned in DSS_Project.pdf)
try:
    import skcriteria as skc
    from skcriteria.agg.simple import WeightedSumModel
    from skcriteria.preprocessing.invert_objectives import InvertMinimize
    from skcriteria.preprocessing.scalers import MinMaxScaler

    HAS_SKCRITERIA = True
except Exception:
    HAS_SKCRITERIA = False

st.set_page_config(
    page_title="Universal DSS — Make the Best Decision in Minutes",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom SaaS-Style CSS (Inspired by Page 3 Mockup in DSS_Project.pdf)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background-color: #F4F7FB;
    }
    .dss-hero {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
    }
    .dss-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .dss-hero p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        margin-bottom: 1rem;
    }
    .winner-box {
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
        border: 1px solid #FCD34D;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
    }
    .winner-badge {
        display: inline-block;
        background-color: #D97706;
        color: white;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .winner-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.35rem 0 0.2rem 0;
    }
    .rank-row {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
    }
    .lib-pill {
        display: inline-block;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.22);
        color: #E2E8F0;
        font-size: 0.75rem;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        margin-right: 0.35rem;
        margin-top: 0.45rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

STORAGE_FILE = Path("saved_decisions.json")

# ---------------------------------------------------------------------------
# Built-in Starter Templates (Any Domain, Not Just One Problem)
# ---------------------------------------------------------------------------
TEMPLATES = {
    "Custom Decision (Blank)": {
        "company": "My Organization / Personal Decision",
        "problem": "Describe the decision you want to evaluate and compare.",
        "criteria": [
            {"Criterion": "Cost", "Direction": "Cost (Lower is Better)", "Weight": 0.40},
            {"Criterion": "Quality", "Direction": "Benefit (Higher is Better)", "Weight": 0.35},
            {"Criterion": "Speed / Time", "Direction": "Cost (Lower is Better)", "Weight": 0.25},
        ],
        "dm_data": [
            {"Alternative": "Option A", "Cost": 100.0, "Quality": 8.0, "Speed / Time": 3.0},
            {"Alternative": "Option B", "Cost": 130.0, "Quality": 9.2, "Speed / Time": 2.0},
            {"Alternative": "Option C", "Cost": 85.0, "Quality": 7.0, "Speed / Time": 4.5},
        ],
        "states": [
            {"State of Nature": "Best Case", "Probability": 0.30},
            {"State of Nature": "Expected Case", "Probability": 0.50},
            {"State of Nature": "Worst Case", "Probability": 0.20},
        ],
        "payoff_data": [
            {"Alternative": "Option A", "Best Case": 200.0, "Expected Case": 140.0, "Worst Case": 70.0},
            {"Alternative": "Option B", "Best Case": 220.0, "Expected Case": 135.0, "Worst Case": 85.0},
            {"Alternative": "Option C", "Best Case": 170.0, "Expected Case": 125.0, "Worst Case": 55.0},
        ],
    },
    "Shipping Partner (NileCart)": {
        "company": "NileCart E-Commerce",
        "problem": "Select the optimal primary shipping partner balancing cost, speed, quality, risk, and demand uncertainty.",
        "criteria": [
            {"Criterion": "Shipping Cost (EGP)", "Direction": "Cost (Lower is Better)", "Weight": 0.30},
            {"Criterion": "Delivery Time (Days)", "Direction": "Cost (Lower is Better)", "Weight": 0.25},
            {"Criterion": "Quality Score (1-10)", "Direction": "Benefit (Higher is Better)", "Weight": 0.20},
            {"Criterion": "Damage Risk (%)", "Direction": "Cost (Lower is Better)", "Weight": 0.15},
            {"Criterion": "Expected Profit (k EGP)", "Direction": "Benefit (Higher is Better)", "Weight": 0.10},
        ],
        "dm_data": [
            {"Alternative": "Bosta", "Shipping Cost (EGP)": 55.0, "Delivery Time (Days)": 2.2, "Quality Score (1-10)": 8.2, "Damage Risk (%)": 2.5, "Expected Profit (k EGP)": 180.0},
            {"Alternative": "Aramex", "Shipping Cost (EGP)": 72.0, "Delivery Time (Days)": 2.0, "Quality Score (1-10)": 8.8, "Damage Risk (%)": 1.5, "Expected Profit (k EGP)": 165.0},
            {"Alternative": "Mylerz", "Shipping Cost (EGP)": 60.0, "Delivery Time (Days)": 2.8, "Quality Score (1-10)": 7.5, "Damage Risk (%)": 3.2, "Expected Profit (k EGP)": 155.0},
            {"Alternative": "DHL Express", "Shipping Cost (EGP)": 115.0, "Delivery Time (Days)": 1.4, "Quality Score (1-10)": 9.6, "Damage Risk (%)": 0.6, "Expected Profit (k EGP)": 120.0},
        ],
        "states": [
            {"State of Nature": "High Demand (6,500)", "Probability": 0.30},
            {"State of Nature": "Medium Demand (4,500)", "Probability": 0.50},
            {"State of Nature": "Low Demand (2,500)", "Probability": 0.20},
        ],
        "payoff_data": [
            {"Alternative": "Bosta", "High Demand (6,500)": 250.0, "Medium Demand (4,500)": 180.0, "Low Demand (2,500)": 80.0},
            {"Alternative": "Aramex", "High Demand (6,500)": 230.0, "Medium Demand (4,500)": 165.0, "Low Demand (2,500)": 105.0},
            {"Alternative": "Mylerz", "High Demand (6,500)": 210.0, "Medium Demand (4,500)": 155.0, "Low Demand (2,500)": 65.0},
            {"Alternative": "DHL Express", "High Demand (6,500)": 195.0, "Medium Demand (4,500)": 120.0, "Low Demand (2,500)": 40.0},
        ],
    },
    "Laptop / Tech Purchase": {
        "company": "IT Hardware Procurement",
        "problem": "Choose the best laptop model for engineering and analytics teams.",
        "criteria": [
            {"Criterion": "Price (k EGP)", "Direction": "Cost (Lower is Better)", "Weight": 0.35},
            {"Criterion": "Performance (1-10)", "Direction": "Benefit (Higher is Better)", "Weight": 0.35},
            {"Criterion": "Battery Life (Hrs)", "Direction": "Benefit (Higher is Better)", "Weight": 0.20},
            {"Criterion": "Weight (kg)", "Direction": "Cost (Lower is Better)", "Weight": 0.10},
        ],
        "dm_data": [
            {"Alternative": "MacBook Air M3", "Price (k EGP)": 62.0, "Performance (1-10)": 9.3, "Battery Life (Hrs)": 15.0, "Weight (kg)": 1.24},
            {"Alternative": "Dell XPS 13", "Price (k EGP)": 58.0, "Performance (1-10)": 8.7, "Battery Life (Hrs)": 11.5, "Weight (kg)": 1.19},
            {"Alternative": "Lenovo ThinkPad X1", "Price (k EGP)": 54.0, "Performance (1-10)": 8.5, "Battery Life (Hrs)": 12.0, "Weight (kg)": 1.12},
        ],
        "states": [
            {"State of Nature": "Heavy Workload", "Probability": 0.40},
            {"State of Nature": "Standard Office", "Probability": 0.60},
        ],
        "payoff_data": [
            {"Alternative": "MacBook Air M3", "Heavy Workload": 95.0, "Standard Office": 90.0},
            {"Alternative": "Dell XPS 13", "Heavy Workload": 82.0, "Standard Office": 88.0},
            {"Alternative": "Lenovo ThinkPad X1", "Heavy Workload": 80.0, "Standard Office": 86.0},
        ],
    },
}


# ---------------------------------------------------------------------------
# Persistence Helpers (Save / Load Any Decision Problem)
# ---------------------------------------------------------------------------
def load_saved_store() -> dict:
    if STORAGE_FILE.exists():
        try:
            data = json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return dict(TEMPLATES)


def persist_store(store: dict):
    try:
        STORAGE_FILE.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def apply_problem_to_state(name: str, payload: dict):
    st.session_state.active_name = name
    st.session_state.company_name = payload.get("company", "My Decision")
    st.session_state.problem_desc = payload.get("problem", "")
    st.session_state.criteria_df = pd.DataFrame(payload["criteria"])
    st.session_state.dm_data_df = pd.DataFrame(payload["dm_data"])
    st.session_state.states_df = pd.DataFrame(payload["states"])
    st.session_state.payoff_data_df = pd.DataFrame(payload["payoff_data"])


# ---------------------------------------------------------------------------
# Fast Decision Engines (Scikit-Criteria + NumPy + Pandas)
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

    # Min-Max normalization (0 to 1) so every criterion is on a comparable scale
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

    # Use Scikit-Criteria WeightedSumModel when available (per PDF recommendation)
    engine_label = "NumPy + Pandas"
    if HAS_SKCRITERIA and np.all(norm >= 0):
        try:
            dm_obj = skc.mkdm(
                matrix=norm,
                objectives=[max] * len(crits),
                weights=w,
                alternatives=alts,
                criteria=crits,
            )
            rank_res = WeightedSumModel().evaluate(dm_obj)
            scores = np.array(rank_res.e_.score, dtype=float)
            engine_label = "Scikit-Criteria (WeightedSumModel)"
        except Exception:
            scores = weighted.sum(axis=1)
    else:
        scores = weighted.sum(axis=1)

    res_df = pd.DataFrame(
        {
            "Alternative": alts,
            "Weighted Score": np.round(scores, 4),
            "Rank": pd.Series(scores).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values("Rank")

    # Identify top strength criterion for winner explanation
    best_idx = int(np.argmax(scores))
    top_crit_idx = int(np.argmax(weighted[best_idx]))
    top_driver = crits[top_crit_idx]

    return (
        pd.DataFrame(norm, index=alts, columns=crits).round(4),
        pd.DataFrame(weighted, index=alts, columns=crits).round(4),
        res_df,
        top_driver,
        engine_label,
    )


@st.cache_data(show_spinner=False)
def compute_uncertainty_analysis(
    payoff_values: tuple,
    probs_tuple: tuple,
    alternatives_tuple: tuple,
    states_tuple: tuple,
    alpha: float = 0.70,
):
    P = np.array(payoff_values, dtype=float)
    probs = np.array(probs_tuple, dtype=float)
    alts = list(alternatives_tuple)
    states = list(states_tuple)

    maximax = P.max(axis=1)
    maximin = P.min(axis=1)
    laplace = P.mean(axis=1)
    hurwicz = alpha * maximax + (1.0 - alpha) * maximin
    col_best = P.max(axis=0)
    regret_matrix = col_best - P
    max_regret = regret_matrix.max(axis=1)
    emv = P @ probs

    res_df = pd.DataFrame(
        {
            "Alternative": alts,
            "Maximax": np.round(maximax, 2),
            "Maximin": np.round(maximin, 2),
            "Max Regret": np.round(max_regret, 2),
            "Laplace": np.round(laplace, 2),
            f"Hurwicz (α={alpha:.2f})": np.round(hurwicz, 2),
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
        "Laplace": alts[int(np.argmax(laplace))],
        "Hurwicz": alts[int(np.argmax(hurwicz))],
        "EMV": alts[int(np.argmax(emv))],
    }
    return regret_df, res_df, winners


# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------
if "saved_store" not in st.session_state:
    st.session_state.saved_store = load_saved_store()

if "criteria_df" not in st.session_state:
    first_key = list(st.session_state.saved_store.keys())[0]
    apply_problem_to_state(first_key, st.session_state.saved_store[first_key])

# ---------------------------------------------------------------------------
# Top Hero Banner (UtiliBox-Inspired Header)
# ---------------------------------------------------------------------------
sk_badge = "Scikit-Criteria Active" if HAS_SKCRITERIA else "NumPy + Pandas Engine"
st.markdown(
    f"""
<div class="dss-hero">
    <h1>🧭 Universal Decision Support System</h1>
    <p>Make the best decision in minutes — build, save, and compare any business or personal decision.</p>
    <span class="lib-pill">Streamlit UI</span>
    <span class="lib-pill">{sk_badge}</span>
    <span class="lib-pill">Pandas & NumPy</span>
    <span class="lib-pill">Plotly Interactive Charts</span>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top Quick-Start Bar: Saved Decisions Library + New / Import / Export
# ---------------------------------------------------------------------------
with st.container():
    q1, q2, q3, q4 = st.columns([2.2, 1.4, 1.0, 1.0])
    saved_names = list(st.session_state.saved_store.keys())
    default_idx = saved_names.index(st.session_state.active_name) if st.session_state.active_name in saved_names else 0
    with q1:
        chosen_problem = st.selectbox(
            "📂 What do you want to decide? (Saved Problems & Templates)",
            options=saved_names,
            index=default_idx,
        )
    with q2:
        st.write("")
        st.write("")
        b_load, b_new, b_del = st.columns(3)
        if b_load.button("Load", use_container_width=True):
            apply_problem_to_state(chosen_problem, st.session_state.saved_store[chosen_problem])
            st.rerun()
        if b_new.button("+ New", use_container_width=True):
            apply_problem_to_state("Custom Decision (Blank)", TEMPLATES["Custom Decision (Blank)"])
            st.rerun()
        if b_del.button("🗑️", use_container_width=True, help="Delete selected saved problem"):
            if chosen_problem == "Custom Decision (Blank)":
                st.toast("Cannot delete the default blank template.", icon="⚠️")
            elif chosen_problem in st.session_state.saved_store and len(st.session_state.saved_store) > 1:
                del st.session_state.saved_store[chosen_problem]
                persist_store(st.session_state.saved_store)
                next_key = list(st.session_state.saved_store.keys())[0]
                apply_problem_to_state(next_key, st.session_state.saved_store[next_key])
                st.toast(f"Deleted '{chosen_problem}'", icon="🗑️")
                st.rerun()
    with q3:
        st.write("")
        st.write("")
        save_title = st.text_input("Save as...", value=st.session_state.get("active_name", "My Decision"), label_visibility="collapsed")
    with q4:
        st.write("")
        st.write("")
        if st.button("💾 Save Problem", type="primary", use_container_width=True):
            clean_name = save_title.strip() or "Untitled Decision"
            st.session_state.saved_store[clean_name] = {
                "company": st.session_state.company_name,
                "problem": st.session_state.problem_desc,
                "criteria": st.session_state.criteria_df.to_dict(orient="records"),
                "dm_data": st.session_state.dm_data_df.to_dict(orient="records"),
                "states": st.session_state.states_df.to_dict(orient="records"),
                "payoff_data": st.session_state.payoff_data_df.to_dict(orient="records"),
            }
            st.session_state.active_name = clean_name
            persist_store(st.session_state.saved_store)
            st.toast(f"Saved '{clean_name}' to your library!", icon="✅")

# ---------------------------------------------------------------------------
# Main Two-Column SaaS Workspace (Left: Inputs | Right: Live Result Card)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.65, 1.0], gap="large")

with left_col:
    # A. Problem Definition
    with st.expander("A. Problem Definition", expanded=True):
        c_a1, c_a2 = st.columns([1, 1.6])
        with c_a1:
            company_name = st.text_input("Decision Title / Organization", key="company_name")
        with c_a2:
            problem_desc = st.text_area("Problem Description", key="problem_desc", height=68)

    # B. Data Input
    st.subheader("B. Criteria, Alternatives & Payoff Inputs")
    tab_dm_in, tab_unc_in, tab_io = st.tabs(
        ["📋 Decision Matrix", "🎲 Uncertainty & Risk (Payoff)", "🔄 Backup (JSON)"]
    )

    with tab_dm_in:
        st.markdown("**1. Define Criteria & Weights** *(add/edit/delete rows)*")
        edited_criteria = st.data_editor(
            st.session_state.criteria_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Criterion": st.column_config.TextColumn("Criterion", required=True),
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
        st.session_state.criteria_df = edited_criteria.copy()

        if len(edited_criteria) < 1:
            st.error("Add at least 1 criterion.")
            st.stop()

        crit_names = edited_criteria["Criterion"].tolist()
        crit_types = edited_criteria["Direction"].tolist()
        raw_weights = edited_criteria["Weight"].to_numpy(dtype=float)
        w_sum = raw_weights.sum()
        if w_sum <= 0:
            st.error("Total weight must be > 0.")
            st.stop()
        norm_weights = raw_weights / w_sum

        dm_df = st.session_state.dm_data_df.copy()
        if "Alternative" not in dm_df.columns:
            dm_df.insert(0, "Alternative", [f"Option {i+1}" for i in range(len(dm_df))])
        for col in crit_names:
            if col not in dm_df.columns:
                dm_df[col] = 1.0
        dm_df = dm_df[["Alternative"] + crit_names]

        st.markdown("**2. Alternatives & Scores** *(add/edit/delete rows)*")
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
            st.caption(f"ℹ️ Weights sum to {w_sum:.2f} — auto-normalized to 1.00.")

    with tab_unc_in:
        st.markdown("**1. Future States & Probabilities**")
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
        st.session_state.states_df = edited_states.copy()

        if len(edited_states) < 1:
            st.error("Add at least 1 state of nature.")
            st.stop()

        state_names = edited_states["State of Nature"].tolist()
        raw_probs = edited_states["Probability"].to_numpy(dtype=float)
        p_sum = raw_probs.sum()
        if p_sum <= 0:
            st.error("Total probability must be > 0.")
            st.stop()
        norm_probs = raw_probs / p_sum

        alts_list = edited_dm_data["Alternative"].tolist()
        payoff_df = st.session_state.payoff_data_df.copy()
        payoff_sync = pd.DataFrame({"Alternative": alts_list})
        for st_name in state_names:
            if st_name in payoff_df.columns:
                mapping = dict(zip(payoff_df["Alternative"], payoff_df[st_name]))
                payoff_sync[st_name] = [float(mapping.get(a, 100.0)) for a in alts_list]
            else:
                payoff_sync[st_name] = 100.0

        st.markdown("**2. Payoff Table (Expected Profit / Outcome)**")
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
        hurwicz_alpha = st.slider(
            "Hurwicz Realism Coefficient (α) — 1 = Optimistic, 0 = Conservative",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.05,
        )

    with tab_io:
        st.caption("Download your decision problem as JSON or upload a saved file anytime:")
        current_json = json.dumps(
            {
                "company": st.session_state.company_name,
                "problem": st.session_state.problem_desc,
                "criteria": st.session_state.criteria_df.to_dict(orient="records"),
                "dm_data": st.session_state.dm_data_df.to_dict(orient="records"),
                "states": st.session_state.states_df.to_dict(orient="records"),
                "payoff_data": st.session_state.payoff_data_df.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        )
        st.download_button(
            "⬇️ Export Problem (.json)",
            data=current_json.encode("utf-8"),
            file_name="decision_problem.json",
            mime="application/json",
        )
        uploaded_json = st.file_uploader("⬆️ Import Problem (.json)", type=["json"])
        if uploaded_json is not None:
            try:
                loaded = json.loads(uploaded_json.read().decode("utf-8"))
                name_imp = loaded.get("company", "Imported Decision")
                st.session_state.saved_store[name_imp] = loaded
                persist_store(st.session_state.saved_store)
                apply_problem_to_state(name_imp, loaded)
                st.rerun()
            except Exception as e:
                st.error(f"Invalid JSON file: {e}")

if len(edited_dm_data) < 2:
    st.warning("Enter at least 2 alternatives to compute rankings.")
    st.stop()

# ---------------------------------------------------------------------------
# Compute Results
# ---------------------------------------------------------------------------
alts_tuple = tuple(edited_dm_data["Alternative"].tolist())
dm_norm_df, dm_weighted_df, dm_res, top_driver, engine_label = compute_decision_matrix(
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
    alpha=hurwicz_alpha,
)

best_dm = dm_res.iloc[0]
best_emv = unc_res.iloc[0]

# ---------------------------------------------------------------------------
# Right Column: Live UtiliBox-Style Result Card
# ---------------------------------------------------------------------------
with right_col:
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.subheader("🏆 Live Decision Result")
    st.caption(f"Engine: {engine_label}")

    st.markdown(
        f"""
    <div class="winner-box">
        <span class="winner-badge">Best Choice So Far (Decision Matrix)</span>
        <div class="winner-title">🏆 {best_dm['Alternative']}</div>
        <div style="color:#475569;font-size:0.9rem;">
            Score: <strong>{best_dm['Weighted Score']*100:.1f}%</strong> &nbsp;|&nbsp; Top Driver: <strong>{top_driver}</strong>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("**Decision Matrix Ranking**")
    for _, row in dm_res.iterrows():
        pct = max(0.0, min(1.0, float(row["Weighted Score"])))
        st.markdown(f"**#{int(row['Rank'])} {row['Alternative']}** — `{pct*100:.1f}%`")
        st.progress(pct)

    st.divider()
    st.markdown("**Uncertainty & Risk Summary**")
    u_c1, u_c2 = st.columns(2)
    u_c1.metric("EMV Winner", unc_winners["EMV"], f"{best_emv['EMV']:.1f}")
    u_c2.metric("Maximin (Safe)", unc_winners["Maximin"])
    u_c1.metric("Maximax (Optimistic)", unc_winners["Maximax"])
    u_c2.metric("Minimax Regret", unc_winners["Minimax Regret"])
    u_c1.metric("Laplace (Equal Prob)", unc_winners["Laplace"])
    u_c2.metric(f"Hurwicz (α={hurwicz_alpha:.2f})", unc_winners["Hurwicz"])

    if best_dm["Alternative"] == best_emv["Alternative"]:
        st.success(f"**Consensus:** Both Decision Matrix & EMV recommend **{best_dm['Alternative']}**.")
    else:
        st.warning(
            f"**Divergence:** Decision Matrix picks **{best_dm['Alternative']}**, while EMV picks **{best_emv['Alternative']}**."
        )
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Bottom Full-Width Analytical Tabs (Charts + Verification Math)
# ---------------------------------------------------------------------------
st.subheader("D. Visual Analytics & Step-by-Step Verification")
t_chart, t_tables, t_math = st.tabs(
    ["📊 Comparison Charts", "📋 Full Ranking Tables", "🔍 Step-by-Step Math"]
)

with t_chart:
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
            title="Expected Monetary Value (EMV)",
            color="Alternative",
            color_discrete_sequence=px.colors.qualitative.Prism,
        )
        fig_emv.update_layout(showlegend=False)
        st.plotly_chart(fig_emv, use_container_width=True)

with t_tables:
    tb1, tb2 = st.columns(2)
    with tb1:
        st.markdown("**1. Weighted Decision Matrix Results**")
        st.dataframe(dm_res, use_container_width=True, hide_index=True)
    with tb2:
        st.markdown("**2. Uncertainty & Risk Analysis Results**")
        st.dataframe(unc_res, use_container_width=True, hide_index=True)

    merged_export = pd.merge(dm_res, unc_res, on="Alternative")
    st.download_button(
        "⬇️ Download Combined Results (CSV)",
        data=merged_export.to_csv(index=False).encode("utf-8"),
        file_name="dss_results.csv",
        mime="text/csv",
    )

with t_math:
    st.markdown("**Weighted Decision Matrix — Normalized Matrix**")
    st.dataframe(dm_norm_df, use_container_width=True)
    st.markdown("**Weighted Decision Matrix — Weighted Scores**")
    st.dataframe(dm_weighted_df, use_container_width=True)
    st.divider()
    st.markdown("**Uncertainty & Risk — Regret (Opportunity Loss) Matrix**")
    st.dataframe(regret_df, use_container_width=True)
