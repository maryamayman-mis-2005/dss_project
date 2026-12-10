import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import skcriteria as skc
    from skcriteria.agg.simple import WeightedSumModel

    HAS_SKCRITERIA = True
except Exception:
    HAS_SKCRITERIA = False

st.set_page_config(
    page_title="Model-Driven DSS | نظام دعم القرار",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Bilingual Dictionary (EN / AR)
# ---------------------------------------------------------------------------
TXT = {
    "en": {
        "title": "Model-Driven Decision Support System",
        "subtitle": "Decision Matrix · Uncertainty Rules (Maximax, Maximin, Hurwicz, Laplace, Minimax Regret) · Risk Analysis (EMV)",
        "select_problem": "Choose a Case Study or Saved Problem",
        "load": "Load",
        "new": "+ New",
        "delete": "Delete",
        "save_as": "Save problem as...",
        "save": "Save",
        "step1": "1. Problem Definition",
        "org_label": "Organization / Decision Title",
        "prob_label": "Business Problem Description",
        "step2": "2. Technique 1: Weighted Decision Matrix (Certainty)",
        "dm_mode": "Scoring Mode",
        "dm_mode_raw": "Min-Max Auto-Normalize (Raw Units: EGP, Days, %)",
        "dm_mode_15": "Direct Weighted Sum (1–5 Scale, Lecture 4 Method)",
        "crit_header": "Criteria & Weights (Edit % directly)",
        "alt_header": "Alternatives & Scores (Edit any cell)",
        "weight_sum": "Total Weight",
        "step3": "3. Technique 2: Uncertainty & Risk (Payoff Table)",
        "states_header": "States of Nature & Probabilities (%)",
        "payoff_header": "Payoff Table (Net Profit / Impact)",
        "prob_sum": "Total Probability",
        "alpha_label": "Hurwicz Optimism Coefficient (α)",
        "live_panel": "Live Decision Result",
        "best_dm": "Best Choice — Decision Matrix",
        "best_emv": "Best Choice — Risk (EMV)",
        "consensus_ok": "Both methods agree on the #1 choice!",
        "consensus_diff": "Methods diverge: operational weights vs. financial risk prioritize different options.",
        "unc_summary": "5 Uncertainty Rules + EMV Summary",
        "step4": "4. How Everything Was Calculated (Step-by-Step Breakdown)",
        "tab_dm_math": "Decision Matrix Calculations",
        "tab_unc_math": "Uncertainty & Risk Calculations",
        "tab_charts": "Interactive Charts",
        "tab_backup": "Export / Import (JSON & CSV)",
        "norm_title": "Step 1: Normalized Matrix (0 to 1)",
        "contrib_title": "Step 2: Cell-by-Cell Weighted Contributions (Score × Weight)",
        "regret_title": "Minimax Regret (Savage): Cell-by-Cell Opportunity Loss (Col Best − Payoff)",
        "emv_title": "EMV Risk Calculation: Cell-by-Cell (Probability × Payoff)",
        "hurwicz_laplace_title": "Hurwicz & Equal Likelihood (Laplace) Step-by-Step Formulas",
        "how_help": "Edit any percentage, score, or payoff above — every calculation and chart updates automatically.",
    },
    "ar": {
        "title": "نظام دعم القرار الذكي (Model-Driven DSS)",
        "subtitle": "مصفوفة القرار · قواعد عدم التأكد (Maximax, Maximin, Hurwicz, Laplace, Minimax Regret) · تحليل المخاطرة (EMV)",
        "select_problem": "اختر مسألة جاهزة أو مسألة محفوظة",
        "load": "تحميل",
        "new": "+ جديد",
        "delete": "حذف",
        "save_as": "احفظ المسألة باسم...",
        "save": "حفظ",
        "step1": "1. تعريف المشكلة (Problem Definition)",
        "org_label": "اسم الشركة / عنوان القرار",
        "prob_label": "وصف المشكلة الإدارية أو الاقتصادية",
        "step2": "2. الطريقة الأولى: مصفوفة القرار الموزونة (Decision Matrix)",
        "dm_mode": "طريقة الحساب",
        "dm_mode_raw": "تطبيع تلقائي Min-Max (للقيم الحقيقية: جنيه، أيام، %)",
        "dm_mode_15": "ضرب مباشر في الوزن (مقياس 1–5 كما في المحاضرة)",
        "crit_header": "المعايير والنسب المئوية للأوزان (عدّل النسب بيدك)",
        "alt_header": "البدائل والدرجات (عدّل أي رقم في الجدول)",
        "weight_sum": "مجموع الأوزان",
        "step3": "3. الطريقة الثانية: اتخاذ القرار في ظل عدم التأكد والمخاطرة",
        "states_header": "حالات الطبيعة والاحتمالات المئوية (%)",
        "payoff_header": "جدول العوائد (Payoff Table)",
        "prob_sum": "مجموع الاحتمالات",
        "alpha_label": "معامل التفاؤل Hurwicz (α)",
        "live_panel": "النتيجة الفورية للقرار",
        "best_dm": "أفضل بديل — مصفوفة القرار",
        "best_emv": "أفضل بديل — المخاطرة (EMV)",
        "consensus_ok": "الطريقتان متفقتان على نفس البديل الأفضل!",
        "consensus_diff": "اختلاف بين الطريقتين: الأوزان التشغيلية مقابل العائد المالي المتوقع.",
        "unc_summary": "ملخص الـ 5 قواعد لعدم التأكد + EMV",
        "step4": "4. كيف تم حساب كل رقم بالتفصيل (Step-by-Step Breakdown)",
        "tab_dm_math": "تفاصيل حسابات Decision Matrix",
        "tab_unc_math": "تفاصيل حسابات عدم التأكد والمخاطرة",
        "tab_charts": "الرسوم البيانية التفاعلية",
        "tab_backup": "تصدير واستيراد (JSON و CSV)",
        "norm_title": "الخطوة 1: المصفوفة المطبّعة (من 0 إلى 1)",
        "contrib_title": "الخطوة 2: تفصيل كل خانة (الدرجة × الوزن = المساهمة)",
        "regret_title": "جدول الندم (Minimax Regret): تفصيل كل خانة (أعلى قيمة في العمود − العائد)",
        "emv_title": "تفصيل حساب القيمة المتوقعة (EMV): (الاحتمال × العائد) لكل خانة",
        "hurwicz_laplace_title": "معادلات Hurwicz و Laplace خطوة بخطوة",
        "how_help": "عدّل أي نسبة مئوية أو درجة أو عائد بالأعلى — وستظهر كل المعادلات والنتائج فوراً.",
    },
}

# ---------------------------------------------------------------------------
# Built-in Case Studies (Including Lecture 4 Running Cases + NileCart)
# ---------------------------------------------------------------------------
TEMPLATES = {
    "Uber Egypt — Fuel Scenarios & Hub (Lecture 4)": {
        "company": "Uber Egypt (Alexandria Case)",
        "problem": "Evaluate 4 operational strategies under 3 uncertain fuel-price scenarios (Lecture 4 Running Case).",
        "dm_mode": "1-5",
        "criteria": [
            {"Criterion": "Near Hot Zones", "Direction": "Benefit (Higher is Better)", "Weight (%)": 35.0},
            {"Criterion": "Parking Space", "Direction": "Benefit (Higher is Better)", "Weight (%)": 30.0},
            {"Criterion": "Affordable Rent", "Direction": "Benefit (Higher is Better)", "Weight (%)": 20.0},
            {"Criterion": "Road Access", "Direction": "Benefit (Higher is Better)", "Weight (%)": 15.0},
        ],
        "dm_data": [
            {"Alternative": "A. Incentive (Smouha)", "Near Hot Zones": 5.0, "Parking Space": 4.0, "Affordable Rent": 2.0, "Road Access": 4.0},
            {"Alternative": "B. Surge (Sidi Gaber)", "Near Hot Zones": 4.0, "Parking Space": 3.0, "Affordable Rent": 3.0, "Road Access": 5.0},
            {"Alternative": "C. Commission Cut (Moharram Bek)", "Near Hot Zones": 3.0, "Parking Space": 5.0, "Affordable Rent": 4.0, "Road Access": 3.0},
            {"Alternative": "D. Do Nothing (Mansheya)", "Near Hot Zones": 2.0, "Parking Space": 1.0, "Affordable Rent": 3.0, "Road Access": 4.0},
        ],
        "states": [
            {"State of Nature": "S1: No Fuel Rise", "Probability (%)": 50.0},
            {"State of Nature": "S2: Moderate Rise (+10%)", "Probability (%)": 30.0},
            {"State of Nature": "S3: Sharp Rise (+25%)", "Probability (%)": 20.0},
        ],
        "payoff_data": [
            {"Alternative": "A. Incentive (Smouha)", "S1: No Fuel Rise": 90.0, "S2: Moderate Rise (+10%)": 50.0, "S3: Sharp Rise (+25%)": -20.0},
            {"Alternative": "B. Surge (Sidi Gaber)", "S1: No Fuel Rise": 120.0, "S2: Moderate Rise (+10%)": 40.0, "S3: Sharp Rise (+25%)": -60.0},
            {"Alternative": "C. Commission Cut (Moharram Bek)", "S1: No Fuel Rise": -106.0, "S2: Moderate Rise (+10%)": 10.0, "S3: Sharp Rise (+25%)": 60.0},
            {"Alternative": "D. Do Nothing (Mansheya)", "S1: No Fuel Rise": -99.0, "S2: Moderate Rise (+10%)": -150.0, "S3: Sharp Rise (+25%)": -240.0},
        ],
    },
    "NileCart E-Commerce — Shipping Partner": {
        "company": "NileCart E-Commerce",
        "problem": "Select the optimal primary shipping partner balancing cost, speed, quality, risk, and demand uncertainty.",
        "dm_mode": "minmax",
        "criteria": [
            {"Criterion": "Shipping Cost (EGP)", "Direction": "Cost (Lower is Better)", "Weight (%)": 30.0},
            {"Criterion": "Delivery Time (Days)", "Direction": "Cost (Lower is Better)", "Weight (%)": 25.0},
            {"Criterion": "Quality Score (1-10)", "Direction": "Benefit (Higher is Better)", "Weight (%)": 20.0},
            {"Criterion": "Damage Risk (%)", "Direction": "Cost (Lower is Better)", "Weight (%)": 15.0},
            {"Criterion": "Expected Profit (k EGP)", "Direction": "Benefit (Higher is Better)", "Weight (%)": 10.0},
        ],
        "dm_data": [
            {"Alternative": "Bosta", "Shipping Cost (EGP)": 55.0, "Delivery Time (Days)": 2.2, "Quality Score (1-10)": 8.2, "Damage Risk (%)": 2.5, "Expected Profit (k EGP)": 180.0},
            {"Alternative": "Aramex", "Shipping Cost (EGP)": 72.0, "Delivery Time (Days)": 2.0, "Quality Score (1-10)": 8.8, "Damage Risk (%)": 1.5, "Expected Profit (k EGP)": 165.0},
            {"Alternative": "Mylerz", "Shipping Cost (EGP)": 60.0, "Delivery Time (Days)": 2.8, "Quality Score (1-10)": 7.5, "Damage Risk (%)": 3.2, "Expected Profit (k EGP)": 155.0},
            {"Alternative": "DHL Express", "Shipping Cost (EGP)": 115.0, "Delivery Time (Days)": 1.4, "Quality Score (1-10)": 9.6, "Damage Risk (%)": 0.6, "Expected Profit (k EGP)": 120.0},
        ],
        "states": [
            {"State of Nature": "High Demand (6,500)", "Probability (%)": 30.0},
            {"State of Nature": "Medium Demand (4,500)", "Probability (%)": 50.0},
            {"State of Nature": "Low Demand (2,500)", "Probability (%)": 20.0},
        ],
        "payoff_data": [
            {"Alternative": "Bosta", "High Demand (6,500)": 250.0, "Medium Demand (4,500)": 180.0, "Low Demand (2,500)": 80.0},
            {"Alternative": "Aramex", "High Demand (6,500)": 230.0, "Medium Demand (4,500)": 165.0, "Low Demand (2,500)": 105.0},
            {"Alternative": "Mylerz", "High Demand (6,500)": 210.0, "Medium Demand (4,500)": 155.0, "Low Demand (2,500)": 65.0},
            {"Alternative": "DHL Express", "High Demand (6,500)": 195.0, "Medium Demand (4,500)": 120.0, "Low Demand (2,500)": 40.0},
        ],
    },
    "Custom Decision (Blank)": {
        "company": "My Custom Decision",
        "problem": "Describe your decision problem here and customize criteria, alternatives, and payoff states.",
        "dm_mode": "minmax",
        "criteria": [
            {"Criterion": "Cost", "Direction": "Cost (Lower is Better)", "Weight (%)": 40.0},
            {"Criterion": "Quality", "Direction": "Benefit (Higher is Better)", "Weight (%)": 35.0},
            {"Criterion": "Speed", "Direction": "Cost (Lower is Better)", "Weight (%)": 25.0},
        ],
        "dm_data": [
            {"Alternative": "Option A", "Cost": 100.0, "Quality": 8.0, "Speed": 3.0},
            {"Alternative": "Option B", "Cost": 130.0, "Quality": 9.2, "Speed": 2.0},
            {"Alternative": "Option C", "Cost": 85.0, "Quality": 7.0, "Speed": 4.5},
        ],
        "states": [
            {"State of Nature": "Best Case", "Probability (%)": 30.0},
            {"State of Nature": "Normal Case", "Probability (%)": 50.0},
            {"State of Nature": "Worst Case", "Probability (%)": 20.0},
        ],
        "payoff_data": [
            {"Alternative": "Option A", "Best Case": 200.0, "Normal Case": 140.0, "Worst Case": 70.0},
            {"Alternative": "Option B", "Best Case": 220.0, "Normal Case": 135.0, "Worst Case": 85.0},
            {"Alternative": "Option C", "Best Case": 170.0, "Normal Case": 125.0, "Worst Case": 55.0},
        ],
    },
}

STORAGE_FILE = Path("saved_decisions_v2.json")


def load_store() -> dict:
    if STORAGE_FILE.exists():
        try:
            d = json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict) and len(d) > 0:
                return d
        except Exception:
            pass
    return dict(TEMPLATES)


def save_store(store: dict):
    try:
        STORAGE_FILE.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def load_problem(name: str, payload: dict):
    st.session_state.active_name = name
    st.session_state.company_name = payload.get("company", name)
    st.session_state.problem_desc = payload.get("problem", "")
    st.session_state.dm_mode = payload.get("dm_mode", "minmax")
    st.session_state.criteria_df = pd.DataFrame(payload["criteria"])
    st.session_state.dm_data_df = pd.DataFrame(payload["dm_data"])
    st.session_state.states_df = pd.DataFrame(payload["states"])
    st.session_state.payoff_data_df = pd.DataFrame(payload["payoff_data"])


# ---------------------------------------------------------------------------
# Fast Cached Computation + Cell-by-Cell Formula Strings
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_dm(matrix_vals: tuple, weights_pct: tuple, types_tup: tuple, alts: tuple, crits: tuple, mode: str):
    X = np.array(matrix_vals, dtype=float)
    w = np.array(weights_pct, dtype=float) / 100.0
    alts_l, crits_l = list(alts), list(crits)

    if mode == "1-5":
        base = X.copy()
        norm_df = pd.DataFrame(np.round(base, 2), index=alts_l, columns=crits_l)
    else:
        col_min, col_max = X.min(axis=0), X.max(axis=0)
        span = col_max - col_min
        base = np.ones_like(X, dtype=float)
        for j in range(X.shape[1]):
            if span[j] > 1e-12:
                if types_tup[j].startswith("Benefit"):
                    base[:, j] = (X[:, j] - col_min[j]) / span[j]
                else:
                    base[:, j] = (col_max[j] - X[:, j]) / span[j]
        norm_df = pd.DataFrame(np.round(base, 4), index=alts_l, columns=crits_l)

    weighted = base * w
    engine = "NumPy + Pandas"
    if HAS_SKCRITERIA and np.all(base >= 0):
        try:
            dm_obj = skc.mkdm(matrix=base, objectives=[max] * len(crits_l), weights=w, alternatives=alts_l, criteria=crits_l)
            scores = np.array(WeightedSumModel().evaluate(dm_obj).e_.score, dtype=float)
            engine = "Scikit-Criteria (WeightedSumModel)"
        except Exception:
            scores = weighted.sum(axis=1)
    else:
        scores = weighted.sum(axis=1)

    # Cell-by-cell formula breakdown table (like Lecture 4 slides 15 & 17)
    formula_rows = {}
    for i, a in enumerate(alts_l):
        formula_rows[a] = [
            f"{base[i, j]:.2f} × {w[j]*100:.0f}% = {weighted[i, j]:.3f}" for j in range(len(crits_l))
        ] + [f"{scores[i]:.3f}"]
    contrib_df = pd.DataFrame.from_dict(formula_rows, orient="index", columns=crits_l + ["Total Score"])

    res_df = pd.DataFrame(
        {
            "Alternative": alts_l,
            "Score": np.round(scores, 4),
            "Rank": pd.Series(scores).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values("Rank")

    best_idx = int(np.argmax(scores))
    top_driver = crits_l[int(np.argmax(weighted[best_idx]))]
    return norm_df, contrib_df, res_df, top_driver, engine


@st.cache_data(show_spinner=False)
def run_uncertainty(payoff_vals: tuple, probs_pct: tuple, alts: tuple, states: tuple, alpha: float):
    P = np.array(payoff_vals, dtype=float)
    p = np.array(probs_pct, dtype=float) / 100.0
    alts_l, states_l = list(alts), list(states)

    row_max = P.max(axis=1)
    row_min = P.min(axis=1)
    laplace = P.mean(axis=1)
    hurwicz = alpha * row_max + (1.0 - alpha) * row_min

    col_best = P.max(axis=0)
    regret = col_best - P
    max_regret = regret.max(axis=1)

    emv_contrib = P * p
    emv = emv_contrib.sum(axis=1)

    # Regret breakdown table (like Slide 24: "120 - 90 = 30")
    regret_str = {}
    for i, a in enumerate(alts_l):
        regret_str[a] = [
            f"{col_best[j]:.0f} − ({P[i, j]:.0f}) = {regret[i, j]:.0f}" for j in range(len(states_l))
        ] + [f"{max_regret[i]:.0f}"]
    regret_detail_df = pd.DataFrame.from_dict(regret_str, orient="index", columns=states_l + ["Max Regret"])

    # EMV breakdown table (like Slide 29: "0.5 × 90 = 45")
    emv_str = {}
    for i, a in enumerate(alts_l):
        emv_str[a] = [
            f"{p[j]*100:.0f}% × ({P[i, j]:.0f}) = {emv_contrib[i, j]:.1f}" for j in range(len(states_l))
        ] + [f"{emv[i]:.2f}"]
    emv_detail_df = pd.DataFrame.from_dict(emv_str, orient="index", columns=states_l + ["EMV Total"])

    # Hurwicz & Laplace formula table (like Slide 23)
    hl_rows = {}
    for i, a in enumerate(alts_l):
        hl_rows[a] = {
            "Best (Max)": f"{row_max[i]:.1f}",
            "Worst (Min)": f"{row_min[i]:.1f}",
            f"Hurwicz (α={alpha:.2f})": f"{alpha:.2f}({row_max[i]:.0f}) + {1-alpha:.2f}({row_min[i]:.0f}) = {hurwicz[i]:.2f}",
            "Laplace (Equal Avg)": f"Sum ÷ {len(states_l)} = {laplace[i]:.2f}",
        }
    hl_df = pd.DataFrame.from_dict(hl_rows, orient="index")

    res_df = pd.DataFrame(
        {
            "Alternative": alts_l,
            "Maximax": np.round(row_max, 2),
            "Maximin": np.round(row_min, 2),
            f"Hurwicz (α={alpha:.2f})": np.round(hurwicz, 2),
            "Laplace": np.round(laplace, 2),
            "Minimax Regret": np.round(max_regret, 2),
            "EMV": np.round(emv, 2),
            "EMV Rank": pd.Series(emv).rank(ascending=False, method="min").astype(int),
        }
    ).sort_values("EMV Rank")

    winners = {
        "Maximax": alts_l[int(np.argmax(row_max))],
        "Maximin": alts_l[int(np.argmax(row_min))],
        "Hurwicz": alts_l[int(np.argmax(hurwicz))],
        "Laplace": alts_l[int(np.argmax(laplace))],
        "Minimax Regret": alts_l[int(np.argmin(max_regret))],
        "EMV": alts_l[int(np.argmax(emv))],
    }
    return regret_detail_df, emv_detail_df, hl_df, res_df, winners


# ---------------------------------------------------------------------------
# State Initialization
# ---------------------------------------------------------------------------
if "store" not in st.session_state:
    st.session_state.store = load_store()
if "lang" not in st.session_state:
    st.session_state.lang = "en"
if "criteria_df" not in st.session_state:
    first_k = list(st.session_state.store.keys())[0]
    load_problem(first_k, st.session_state.store[first_k])

# ---------------------------------------------------------------------------
# Top Bar: Language Toggle + World-Class Hero Header
# ---------------------------------------------------------------------------
top_l, top_en, top_ar = st.columns([3.6, 1.2, 1.2])
with top_l:
    st.markdown(
        '<div style="font-size:0.95rem;font-weight:700;color:#1E3A8A;padding-top:0.45rem;">🌐 Language / اللغة</div>',
        unsafe_allow_html=True,
    )
with top_en:
    if st.button("🇬🇧 English", type="primary" if st.session_state.lang == "en" else "secondary", use_container_width=True, key="btn_lang_en"):
        st.session_state.lang = "en"
        st.rerun()
with top_ar:
    if st.button("🇪🇬 العربية", type="primary" if st.session_state.lang == "ar" else "secondary", use_container_width=True, key="btn_lang_ar"):
        st.session_state.lang = "ar"
        st.rerun()
lang = st.session_state.lang
T = TXT[lang]

dir_css = "direction: rtl; text-align: right;" if lang == "ar" else "direction: ltr; text-align: left;"
st.markdown(
    f"""
<style>
    .stApp {{ background-color: #F4F7FB; }}
    .block-container {{ padding-top: 2.2rem; {dir_css} }}
    .hero-banner {{
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
        padding: 1.5rem 2rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }}
    .hero-banner h1 {{ margin: 0; font-size: 1.8rem; font-weight: 800; color: #FFFFFF; }}
    .hero-banner p {{ margin: 0.4rem 0 0 0; color: #CBD5E1; font-size: 0.95rem; }}
    .card-panel {{
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px;
        padding: 1.25rem; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); margin-bottom: 1rem;
    }}
    .winner-card {{
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
        border: 1px solid #F59E0B; border-radius: 14px; padding: 1rem 1.1rem; margin-bottom: 0.85rem;
    }}
    .pill-ok {{ display:inline-block; background:#DCFCE7; color:#166534; padding:0.2rem 0.65rem; border-radius:999px; font-weight:700; font-size:0.82rem; }}
    .pill-warn {{ display:inline-block; background:#FEF3C7; color:#92400E; padding:0.2rem 0.65rem; border-radius:999px; font-weight:700; font-size:0.82rem; }}
</style>
<div class="hero-banner">
    <h1>🧭 {T['title']}</h1>
    <p>{T['subtitle']}</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Problem Library Bar (Load / New / Delete / Save)
# ---------------------------------------------------------------------------
names_list = list(st.session_state.store.keys())
idx_def = names_list.index(st.session_state.active_name) if st.session_state.active_name in names_list else 0

q1, q2, q3, q4 = st.columns([2.3, 1.5, 1.2, 0.9])
with q1:
    selected_prob = st.selectbox(T["select_problem"], names_list, index=idx_def)
with q2:
    st.write("")
    st.write("")
    b1, b2, b3 = st.columns(3)
    if b1.button(T["load"], use_container_width=True):
        load_problem(selected_prob, st.session_state.store[selected_prob])
        st.rerun()
    if b2.button(T["new"], use_container_width=True):
        load_problem("Custom Decision (Blank)", TEMPLATES["Custom Decision (Blank)"])
        st.rerun()
    if b3.button(f"🗑️", use_container_width=True, help=T["delete"]):
        if selected_prob != "Custom Decision (Blank)" and len(st.session_state.store) > 1:
            del st.session_state.store[selected_prob]
            save_store(st.session_state.store)
            first_k = list(st.session_state.store.keys())[0]
            load_problem(first_k, st.session_state.store[first_k])
            st.rerun()
with q3:
    st.write("")
    st.write("")
    save_name = st.text_input(T["save_as"], value=st.session_state.get("active_name", "My Decision"), label_visibility="collapsed")
with q4:
    st.write("")
    st.write("")
    if st.button(f"💾 {T['save']}", type="primary", use_container_width=True):
        key_n = save_name.strip() or "Untitled Decision"
        st.session_state.store[key_n] = {
            "company": st.session_state.company_name,
            "problem": st.session_state.problem_desc,
            "dm_mode": st.session_state.dm_mode,
            "criteria": st.session_state.criteria_df.to_dict(orient="records"),
            "dm_data": st.session_state.dm_data_df.to_dict(orient="records"),
            "states": st.session_state.states_df.to_dict(orient="records"),
            "payoff_data": st.session_state.payoff_data_df.to_dict(orient="records"),
        }
        st.session_state.active_name = key_n
        save_store(st.session_state.store)
        st.toast(f"Saved '{key_n}'", icon="✅")

st.info(f"💡 {T['how_help']}")

# ---------------------------------------------------------------------------
# Main Workspace: Left Guided Inputs | Right Live Result Spotlight
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.65, 1.0], gap="large")

with left_col:
    # Step 1
    with st.expander(T["step1"], expanded=True):
        c1, c2 = st.columns([1, 1.6])
        c1.text_input(T["org_label"], key="company_name")
        c2.text_area(T["prob_label"], key="problem_desc", height=68)

    # Step 2: Decision Matrix
    with st.expander(T["step2"], expanded=True):
        mode_opts = {"minmax": T["dm_mode_raw"], "1-5": T["dm_mode_15"]}
        chosen_mode = st.radio(
            T["dm_mode"],
            options=["minmax", "1-5"],
            format_func=lambda k: mode_opts[k],
            index=0 if st.session_state.get("dm_mode", "minmax") == "minmax" else 1,
            horizontal=True,
        )
        st.session_state.dm_mode = chosen_mode

        st.markdown(f"**{T['crit_header']}**")
        ed_crit = st.data_editor(
            st.session_state.criteria_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Criterion": st.column_config.TextColumn("Criterion", required=True),
                "Direction": st.column_config.SelectboxColumn(
                    "Direction", options=["Cost (Lower is Better)", "Benefit (Higher is Better)"], required=True
                ),
                "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0.0, max_value=100.0, step=5.0, format="%.1f%%"),
            },
            key="crit_ed",
        )
        ed_crit = ed_crit.dropna(subset=["Criterion"]).copy()
        ed_crit["Criterion"] = ed_crit["Criterion"].astype(str).str.strip()
        ed_crit = ed_crit[ed_crit["Criterion"] != ""]
        ed_crit["Weight (%)"] = pd.to_numeric(ed_crit["Weight (%)"], errors="coerce").fillna(10.0)
        ed_crit["Direction"] = ed_crit["Direction"].fillna("Benefit (Higher is Better)")
        st.session_state.criteria_df = ed_crit.copy()

        if len(ed_crit) < 1:
            st.error("Add at least 1 criterion.")
            st.stop()

        w_raw = ed_crit["Weight (%)"].to_numpy(dtype=float)
        w_total = float(w_raw.sum())
        if w_total <= 0:
            st.error("Total Weight (%) must be > 0.")
            st.stop()
        pill_cls = "pill-ok" if np.isclose(w_total, 100.0) else "pill-warn"
        norm_note = "" if np.isclose(w_total, 100.0) else " → Auto-normalized to 100%"
        st.markdown(f'<span class="{pill_cls}">{T["weight_sum"]}: {w_total:.1f}%{norm_note}</span>', unsafe_allow_html=True)
        w_pct_norm = (w_raw / w_total) * 100.0

        crit_names = ed_crit["Criterion"].tolist()
        crit_types = ed_crit["Direction"].tolist()

        dm_df = st.session_state.dm_data_df.copy()
        if "Alternative" not in dm_df.columns:
            dm_df.insert(0, "Alternative", [f"Option {i+1}" for i in range(len(dm_df))])
        for col in crit_names:
            if col not in dm_df.columns:
                dm_df[col] = 3.0 if chosen_mode == "1-5" else 50.0
        dm_df = dm_df[["Alternative"] + crit_names]

        st.markdown(f"**{T['alt_header']}**")
        ed_dm = st.data_editor(dm_df, num_rows="dynamic", use_container_width=True, hide_index=True, key="dm_ed")
        st.session_state.dm_data_df = ed_dm.copy()
        ed_dm = ed_dm.dropna(subset=["Alternative"]).copy()
        ed_dm["Alternative"] = ed_dm["Alternative"].astype(str).str.strip()
        ed_dm = ed_dm[ed_dm["Alternative"] != ""]
        for col in crit_names:
            ed_dm[col] = pd.to_numeric(ed_dm[col], errors="coerce").fillna(0.0)

    # Step 3: Uncertainty & Risk
    with st.expander(T["step3"], expanded=True):
        st.markdown(f"**{T['states_header']}**")
        ed_states = st.data_editor(
            st.session_state.states_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "State of Nature": st.column_config.TextColumn("State of Nature", required=True),
                "Probability (%)": st.column_config.NumberColumn("Probability (%)", min_value=0.0, max_value=100.0, step=5.0, format="%.1f%%"),
            },
            key="states_ed",
        )
        ed_states = ed_states.dropna(subset=["State of Nature"]).copy()
        ed_states["State of Nature"] = ed_states["State of Nature"].astype(str).str.strip()
        ed_states = ed_states[ed_states["State of Nature"] != ""]
        ed_states["Probability (%)"] = pd.to_numeric(ed_states["Probability (%)"], errors="coerce").fillna(10.0)
        st.session_state.states_df = ed_states.copy()

        if len(ed_states) < 1:
            st.error("Add at least 1 state of nature.")
            st.stop()

        p_raw = ed_states["Probability (%)"].to_numpy(dtype=float)
        p_total = float(p_raw.sum())
        if p_total <= 0:
            st.error("Total Probability (%) must be > 0.")
            st.stop()
        p_pill = "pill-ok" if np.isclose(p_total, 100.0) else "pill-warn"
        p_note = "" if np.isclose(p_total, 100.0) else " → Auto-normalized to 100%"
        st.markdown(f'<span class="{p_pill}">{T["prob_sum"]}: {p_total:.1f}%{p_note}</span>', unsafe_allow_html=True)
        p_pct_norm = (p_raw / p_total) * 100.0

        state_names = ed_states["State of Nature"].tolist()
        alts_list = ed_dm["Alternative"].tolist()

        pay_df = st.session_state.payoff_data_df.copy()
        pay_sync = pd.DataFrame({"Alternative": alts_list})
        for s_n in state_names:
            if s_n in pay_df.columns:
                mp = dict(zip(pay_df["Alternative"], pay_df[s_n]))
                pay_sync[s_n] = [float(mp.get(a, 0.0)) for a in alts_list]
            else:
                pay_sync[s_n] = 0.0

        st.markdown(f"**{T['payoff_header']}**")
        ed_pay = st.data_editor(pay_sync, num_rows="fixed", use_container_width=True, hide_index=True, disabled=["Alternative"], key="pay_ed")
        st.session_state.payoff_data_df = ed_pay.copy()
        for s_n in state_names:
            ed_pay[s_n] = pd.to_numeric(ed_pay[s_n], errors="coerce").fillna(0.0)

        alpha_val = st.slider(T["alpha_label"], min_value=0.0, max_value=1.0, value=0.60, step=0.05)

if len(ed_dm) < 2:
    st.warning("Enter at least 2 alternatives.")
    st.stop()

# ---------------------------------------------------------------------------
# Compute Results
# ---------------------------------------------------------------------------
alts_tup = tuple(ed_dm["Alternative"].tolist())
norm_df, contrib_df, dm_res, top_driver, engine_name = run_dm(
    tuple(map(tuple, ed_dm[crit_names].to_numpy(dtype=float))),
    tuple(w_pct_norm.tolist()),
    tuple(crit_types),
    alts_tup,
    tuple(crit_names),
    chosen_mode,
)

regret_detail_df, emv_detail_df, hl_df, unc_res, unc_winners = run_uncertainty(
    tuple(map(tuple, ed_pay[state_names].to_numpy(dtype=float))),
    tuple(p_pct_norm.tolist()),
    alts_tup,
    tuple(state_names),
    alpha_val,
)

best_dm = dm_res.iloc[0]
best_emv = unc_res.iloc[0]

# ---------------------------------------------------------------------------
# Right Column: World-Class Live Result Spotlight
# ---------------------------------------------------------------------------
with right_col:
    st.markdown('<div class="card-panel">', unsafe_allow_html=True)
    st.subheader(f"🏆 {T['live_panel']}")
    st.caption(f"Engine: {engine_name}")

    max_sc = float(dm_res["Score"].max()) or 1.0
    st.markdown(
        f"""
    <div class="winner-card">
        <div style="font-size:0.75rem;font-weight:700;color:#B45309;text-transform:uppercase;">{T['best_dm']}</div>
        <div style="font-size:1.35rem;font-weight:800;color:#0F172A;margin:0.2rem 0;">🏆 {best_dm['Alternative']}</div>
        <div style="font-size:0.9rem;color:#334155;">Score: <strong>{best_dm['Score']:.3f}</strong> · Top Driver: <strong>{top_driver}</strong></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    for _, row in dm_res.iterrows():
        ratio = max(0.0, min(1.0, float(row["Score"]) / (5.0 if chosen_mode == "1-5" else 1.0)))
        st.markdown(f"**#{int(row['Rank'])} {row['Alternative']}** — `{row['Score']:.3f}`")
        st.progress(ratio)

    st.divider()
    st.markdown(f"**{T['unc_summary']}**")
    m1, m2 = st.columns(2)
    m1.metric("EMV (Risk #1)", unc_winners["EMV"], f"{best_emv['EMV']:.1f}")
    m2.metric("Maximax (Optimistic)", unc_winners["Maximax"])
    m1.metric("Maximin (Wald)", unc_winners["Maximin"])
    m2.metric("Minimax Regret", unc_winners["Minimax Regret"])
    m1.metric("Laplace (Equal)", unc_winners["Laplace"])
    m2.metric(f"Hurwicz (α={alpha_val:.2f})", unc_winners["Hurwicz"])

    if best_dm["Alternative"] == best_emv["Alternative"]:
        st.success(T["consensus_ok"])
    else:
        st.warning(T["consensus_diff"])
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Step 4: Transparent Step-by-Step Math & Interactive Charts
# ---------------------------------------------------------------------------
st.subheader(T["step4"])
tab_m1, tab_m2, tab_ch, tab_bk = st.tabs(
    [T["tab_dm_math"], T["tab_unc_math"], T["tab_charts"], T["tab_backup"]]
)

with tab_m1:
    st.markdown(f"**{T['norm_title']}**")
    st.dataframe(norm_df, use_container_width=True)
    st.markdown(f"**{T['contrib_title']}**")
    st.dataframe(contrib_df, use_container_width=True)

with tab_m2:
    st.markdown(f"**{T['emv_title']}**")
    st.dataframe(emv_detail_df, use_container_width=True)
    st.markdown(f"**{T['regret_title']}**")
    st.dataframe(regret_detail_df, use_container_width=True)
    st.markdown(f"**{T['hurwicz_laplace_title']}**")
    st.dataframe(hl_df, use_container_width=True)
    st.markdown("**Full Uncertainty & Risk Summary Table**")
    st.dataframe(unc_res, use_container_width=True, hide_index=True)

with tab_ch:
    ch1, ch2 = st.columns(2)
    with ch1:
        fig1 = px.bar(dm_res, x="Alternative", y="Score", text_auto=".3f", title="Decision Matrix Scores", color="Alternative")
        fig1.update_layout(showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
    with ch2:
        fig2 = px.bar(unc_res, x="Alternative", y="EMV", text_auto=".1f", title="Expected Monetary Value (EMV)", color="Alternative")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

with tab_bk:
    b_c1, b_c2 = st.columns(2)
    with b_c1:
        merged_csv = pd.merge(dm_res, unc_res, on="Alternative").to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Combined Results (.csv)", data=merged_csv, file_name="dss_results.csv", mime="text/csv")
        cur_json = json.dumps(
            {
                "company": st.session_state.company_name,
                "problem": st.session_state.problem_desc,
                "dm_mode": st.session_state.dm_mode,
                "criteria": st.session_state.criteria_df.to_dict(orient="records"),
                "dm_data": st.session_state.dm_data_df.to_dict(orient="records"),
                "states": st.session_state.states_df.to_dict(orient="records"),
                "payoff_data": st.session_state.payoff_data_df.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        )
        st.download_button("⬇️ Export Problem (.json)", data=cur_json.encode("utf-8"), file_name="decision_problem.json", mime="application/json")
    with b_c2:
        up_json = st.file_uploader("⬆️ Import Problem (.json)", type=["json"])
        if up_json is not None:
            try:
                loaded = json.loads(up_json.read().decode("utf-8"))
                nm = loaded.get("company", "Imported Problem")
                st.session_state.store[nm] = loaded
                save_store(st.session_state.store)
                load_problem(nm, loaded)
                st.rerun()
            except Exception as e:
                st.error(f"Invalid JSON: {e}")
