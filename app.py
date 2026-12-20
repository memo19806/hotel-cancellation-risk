"""
Hotel Cancellation Risk Manager – Streamlit app (decision support, NOT auto-cancel).

Run locally:   streamlit run app.py
The app never trains anything: it loads the fitted pipeline saved by the notebook
(models/hotel_cancellation_model.joblib) and the same feature code (hotel_ml.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import hotel_ml as H

ROOT = Path(__file__).parent
st.set_page_config(page_title="Hotel Cancellation Risk Manager", page_icon="🏨", layout="wide")

RED, AMBER, GREEN = "#C8553D", "#E0A030", "#3C9D6B"


# --------------------------------------------------------------------------
# Load saved artefacts (cached) – friendly error instead of a traceback
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_bundle():
    return joblib.load(ROOT / "models" / "hotel_cancellation_model.joblib")


@st.cache_resource(show_spinner=False)
def load_explainer(_pipe):
    import shap
    return shap.TreeExplainer(_pipe.named_steps["model"])


@st.cache_data(show_spinner=False)
def load_stats():
    return json.loads((ROOT / "assets" / "dashboard_stats.json").read_text())


try:
    bundle = load_bundle()
    pipe, calibrator, meta = bundle["pipeline"], bundle["calibrator"], bundle["metadata"]
except Exception as exc:  # noqa: BLE001
    st.error("The trained model could not be loaded. Make sure `models/hotel_cancellation_model.joblib` exists "
             "and that the package versions in `requirements.txt` are installed.")
    st.caption(f"Technical detail: {type(exc).__name__}")
    st.stop()

# the app must use the same schema as training
if meta["raw_features"] != H.RAW_FEATURES:
    st.error("Schema mismatch between the app code and the trained model. Re-run the notebook.")
    st.stop()

T = meta["thresholds"]
USE_PROB = bool(meta["use_probability"])
BOUNDS, LEVELS, D = meta["bounds"], meta["levels"], meta["defaults"]


def tier_of(score: float) -> str:
    return "Low" if score < T["low"] else ("High" if score >= T["high"] else "Medium")


def display_value(raw_score: float) -> float:
    """Percentage shown to the user: calibrated probability if justified, else the raw score."""
    return float(calibrator.predict([raw_score])[0] if USE_PROB else raw_score) * 100


def score_frame(X: pd.DataFrame) -> pd.DataFrame:
    raw = pipe.predict_proba(X)[:, 1]
    out = pd.DataFrame({"risk_score": raw})
    out["shown_%"] = [display_value(r) for r in raw]
    out["tier"] = [tier_of(r) for r in raw]
    return out


# --------------------------------------------------------------------------
# Sidebar – booking form
# --------------------------------------------------------------------------
st.sidebar.title("🏨 New booking")
st.sidebar.caption("Enter what the hotel knows **at the moment the booking is made**, then press *Assess risk*.")

with st.sidebar.form("booking_form"):
    with st.expander("Stay", expanded=True):
        hotel = st.selectbox("Hotel type", LEVELS["hotel"], index=LEVELS["hotel"].index(D["hotel"]))
        lead = st.slider("Lead time (days between booking and arrival)", 0, 700, int(D["lead_time"]))
        month = st.selectbox("Arrival month", H.MONTHS, index=H.MONTHS.index(D["arrival_date_month"]))
        c1, c2 = st.columns(2)
        wk_end = c1.number_input("Weekend nights", 0, 19, int(D["stays_in_weekend_nights"]))
        wk_day = c2.number_input("Week nights", 0, 50, int(D["stays_in_week_nights"]))
        room = st.selectbox("Reserved room type", LEVELS["reserved_room_type"], index=LEVELS["reserved_room_type"].index(D["reserved_room_type"]))
        meal = st.selectbox("Meal plan", LEVELS["meal"], index=LEVELS["meal"].index(D["meal"]),
                            help="BB = bed & breakfast, HB = half board, FB = full board, SC = no meal package")
    with st.expander("Guests", expanded=True):
        c1, c2, c3 = st.columns(3)
        adults = c1.number_input("Adults", 0, 10, int(D["adults"]))
        children = c2.number_input("Children", 0, 5, int(D["children"]))
        babies = c3.number_input("Babies", 0, 3, int(D["babies"]))
        cust = st.selectbox("Customer type", LEVELS["customer_type"], index=LEVELS["customer_type"].index(D["customer_type"]))
        repeated = st.checkbox("Repeated guest", value=bool(D["is_repeated_guest"]))
        c1, c2 = st.columns(2)
        prev_c = c1.number_input("Previous cancellations", 0, 26, int(D["previous_cancellations"]))
        prev_ok = c2.number_input("Previous completed stays", 0, 72, int(D["previous_bookings_not_canceled"]))
    with st.expander("Booking terms", expanded=True):
        deposit = st.selectbox("Deposit type", LEVELS["deposit_type"], index=LEVELS["deposit_type"].index(D["deposit_type"]))
        segment = st.selectbox("Market segment", LEVELS["market_segment"], index=LEVELS["market_segment"].index(D["market_segment"]))
        channel = st.selectbox("Distribution channel", LEVELS["distribution_channel"], index=LEVELS["distribution_channel"].index(D["distribution_channel"]))
        adr = st.number_input("Price per night – ADR (€)", 0.0, 1000.0, float(D["adr"]), step=5.0)
        requests = st.slider("Special requests", 0, 5, int(D["total_of_special_requests"]))
    submitted = st.form_submit_button("Assess risk", type="primary", width="stretch")

row = pd.DataFrame([{
    "hotel": hotel, "lead_time": lead, "arrival_date_month": month, "stays_in_weekend_nights": wk_end,
    "stays_in_week_nights": wk_day, "adults": adults, "children": children, "babies": babies, "meal": meal,
    "market_segment": segment, "distribution_channel": channel, "is_repeated_guest": int(repeated),
    "previous_cancellations": prev_c, "previous_bookings_not_canceled": prev_ok, "reserved_room_type": room,
    "deposit_type": deposit, "customer_type": cust, "adr": adr,
    "total_of_special_requests": requests}])[H.RAW_FEATURES]


# --------------------------------------------------------------------------
# Helpers for the explanation
# --------------------------------------------------------------------------
def fmt_value(feature: str, v) -> str:
    if feature in ("adr", "adr_per_guest", "total_price"):
        return f"€{float(v):,.0f}"
    if feature == "log_lead_time":
        return f"{np.expm1(float(v)):.0f} days"
    if feature == "lead_time":
        return f"{float(v):.0f} days"
    if feature in ("has_kids", "is_repeated_guest"):
        return "yes" if float(v) >= 0.5 else "no"
    if isinstance(v, str):
        return v
    return f"{float(v):g}"


# engineered features that merely repeat another one are merged for readability
MERGE = {"log_lead_time": "lead_time", "adr_per_guest": "adr", "total_price": "adr"}


def driver_table(contrib: pd.Series, feats: pd.Series) -> pd.DataFrame:
    c = contrib.copy()
    for src, dst in MERGE.items():
        if src in c.index:
            c[dst] = c.get(dst, 0) + c.pop(src)
    df = pd.DataFrame({"feature": c.index, "contribution": c.values})
    df["label"] = [H.FRIENDLY.get(f, f) for f in df.feature]
    df["value"] = [fmt_value(f, feats[f]) if f in feats.index else "" for f in df.feature]
    df["abs"] = df.contribution.abs()
    return df.sort_values("abs", ascending=False).reset_index(drop=True)


def because_sentence(drivers: pd.DataFrame, tier: str) -> str:
    ups = drivers[drivers.contribution > 0.05].head(3)
    downs = drivers[drivers.contribution < -0.05].head(2)
    parts = []
    if len(ups):
        parts.append("**pushing the risk up:** " + ", ".join(f"{r.label} = {r.value}" for r in ups.itertuples()))
    if len(downs):
        parts.append("**pushing it down:** " + ", ".join(f"{r.label} = {r.value}" for r in downs.itertuples()))
    return ("Main reasons for this score – " + "; ".join(parts) + ".") if parts else "No single factor dominates this booking."


def recommendations(tier: str, x: pd.Series) -> list[str]:
    if tier == "High":
        recs = ["📧 Ask the guest to **reconfirm** the booking within 48 hours.",
                "🎁 Consider offering a **better deal** (flexible rate, upgrade or late check-out) to secure commitment."]
        if x.deposit_type == "No Deposit":
            recs.append("💳 Offer a small discount in exchange for a **deposit / card guarantee**.")
        if x.lead_time > 180:
            recs.append("📅 Long lead time: schedule a **second reconfirmation ~30 days before arrival**.")
        recs.append("🏨 If the date is tight, keep the room on the resale list but do **not** cancel it automatically.")
    elif tier == "Medium":
        recs = ["📧 Send an automatic **reminder e-mail 7–14 days before arrival**.",
                "👀 Keep the booking on a watch-list; escalate to *High* handling if the guest changes dates or ignores the reminder."]
    else:
        recs = ["✅ Standard confirmation only – no extra effort needed.",
                "📌 Cancellations are still possible; the model only estimates risk."]
    return recs


def gauge(shown: float, tier: str) -> go.Figure:
    lo, hi = display_value(T["low"]), display_value(T["high"])
    color = {"Low": GREEN, "Medium": AMBER, "High": RED}[tier]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=shown, number={"suffix": "%", "valueformat": ".0f"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.35},
               "steps": [{"range": [0, lo], "color": "#D8EEDF"}, {"range": [lo, hi], "color": "#F8EAC8"}, {"range": [hi, 100], "color": "#F3D3CB"}]}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0))
    return fig


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
st.title("🏨 Hotel Cancellation Risk Manager")
st.caption("Predicts, at the moment a booking is made, how likely it is to be cancelled – so the hotel can send a reminder, "
           "ask for confirmation or offer a better deal. **Decision support only: the hotel manager makes the final decision.**")
tab_pred, tab_dash, tab_batch, tab_about = st.tabs(["🔮 Risk assessment", "📊 Dashboard", "📁 Batch scoring", "ℹ️ About & limits"])

# ============================ TAB 1 : single prediction ====================
with tab_pred:
    X, row_err, glob_err = H.validate_inputs(row, BOUNDS, LEVELS)
    if glob_err or row_err[0]:
        st.error("Please correct the input before the model can run:")
        for e in (glob_err or row_err[0].split("; ")):
            st.markdown(f"- {e}")
    else:
        try:
            raw_score = float(pipe.predict_proba(X)[:, 1][0])
            tier, shown = tier_of(raw_score), display_value(raw_score)
            color = {"Low": GREEN, "Medium": AMBER, "High": RED}[tier]
            label = "estimated cancellation probability" if USE_PROB else "risk score (not a calibrated probability)"
            left, right = st.columns([1.1, 1])
            with left:
                st.markdown(
                    f"<div style='background:{color};padding:22px;border-radius:14px;color:white'>"
                    f"<div style='font-size:15px;opacity:.9'>{'HIGH' if tier=='High' else 'MEDIUM' if tier=='Medium' else 'LOW'} CANCELLATION RISK</div>"
                    f"<div style='font-size:46px;font-weight:700;line-height:1.1'>{shown:.0f}%</div>"
                    f"<div style='font-size:14px;opacity:.95'>{label}</div></div>", unsafe_allow_html=True)
                st.markdown("&nbsp;")
                st.subheader("What to do")
                for r in recommendations(tier, X.iloc[0]):
                    st.markdown(f"- {r}")
            with right:
                st.plotly_chart(gauge(shown, tier), width="stretch")
                st.caption(f"Tiers: Low < {display_value(T['low']):.0f}% ≤ Medium < {display_value(T['high']):.0f}% ≤ High "
                           f"(thresholds chosen on 2015-16 data so that ≥ 90 % of cancellations are above *Low* and ≥ 75 % of *High* bookings cancel).")

            # ----- explanation -----
            contrib, base, feats = H.explain_rows(pipe, X, load_explainer(pipe))
            drivers = driver_table(contrib.iloc[0], feats.iloc[0])
            st.subheader("Why? – what pushes this booking's risk up or down")
            st.markdown(because_sentence(drivers, tier))
            top = drivers.head(8).iloc[::-1]
            fig = go.Figure(go.Bar(
                x=top.contribution, y=[f"{l}  ({v})" for l, v in zip(top.label, top.value)], orientation="h",
                marker_color=[RED if c > 0 else GREEN for c in top.contribution]))
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=30), xaxis_title="Contribution to risk (SHAP, log-odds) → right = higher risk",
                              yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
            st.caption("SHAP values show how the *model* reached this score (red = more risk, green = less risk). They describe model behaviour, not causes.")

            # ----- caveats specific to this input -----
            if deposit == "Non Refund":
                st.warning("**Data caveat:** in the training data *Non Refund* bookings were cancelled ~99 % of the time (the opposite of what a refund policy suggests – "
                           "a recording artefact of the two hotels). The model reproduces this, so treat the score for this deposit type with extra care.")
            if adr > meta["caps"]["adr"]:
                st.info(f"Prices above €{meta['caps']['adr']:.0f} are treated as €{meta['caps']['adr']:.0f} by the model (outlier cap learned from training data).")
            if repeated and prev_ok + prev_c == 0:
                st.info("Repeated guest is ticked but there are no previous stays/cancellations – please double-check.")
            if (not repeated) and prev_c > 0:
                st.info("Previous cancellations are entered for a guest who is not marked as repeated – please double-check.")
            with st.expander("All feature contributions"):
                st.dataframe(drivers[["label", "value", "contribution"]].rename(columns={"label": "Feature", "value": "Value", "contribution": "SHAP (log-odds)"}).round(3), hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.error("The prediction failed for this input. Check the values and try again.")
            st.caption(f"Technical detail: {type(exc).__name__}: {exc}")

# ============================ TAB 2 : dashboard ============================
with tab_dash:
    try:
        S = load_stats()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Bookings analysed", f"{S['overall']['bookings']:,}")
        k2.metric("Overall cancellation rate", f"{S['overall']['cancel_rate']*100:.1f}%")
        k3.metric("Test ROC-AUC (2017)", f"{meta['test_metrics']['ROC-AUC']:.3f}")
        k4.metric("Test F1 (cancelled)", f"{meta['test_metrics']['F1']:.2f}")
        st.caption(f"Historical bookings of two Portuguese hotels, arrivals {S['overall']['period']} (descriptive statistics of the cleaned data).")

        def bar(d, x, title, order=None, color=RED):
            df = pd.DataFrame(d)
            if order: df[x] = pd.Categorical(df[x], order, ordered=True); df = df.sort_values(x)
            f = go.Figure(go.Bar(x=df[x], y=df.cancel_rate * 100, marker_color=color, text=[f"{v*100:.0f}%" for v in df.cancel_rate], textposition="outside",
                                 customdata=df.bookings, hovertemplate="%{x}<br>%{y:.1f}% cancelled<br>%{customdata:,} bookings<extra></extra>"))
            f.update_layout(title=title, height=330, margin=dict(l=10, r=10, t=45, b=10), yaxis_title="cancellation rate %", yaxis_range=[0, max(df.cancel_rate) * 118])
            return f
        c1, c2 = st.columns(2)
        c1.plotly_chart(bar(S["by_month"], "arrival_date_month", "Cancellation rate by arrival month", H.MONTHS), width="stretch")
        c2.plotly_chart(bar(S["by_deposit"], "deposit_type", "… by deposit type"), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(bar(S["by_hotel"], "hotel", "… by hotel"), width="stretch")
        c2.plotly_chart(bar(S["by_lead"], "lead_bucket", "… by lead time (days)", ["0-7", "8-30", "31-90", "91-180", "181-365", "366+"]), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(bar(S["by_segment"], "market_segment", "… by market segment"), width="stretch")
        c2.plotly_chart(bar(S["by_customer"], "customer_type", "… by customer type"), width="stretch")
        t = pd.DataFrame(S["by_time"])
        ft = go.Figure(go.Scatter(x=t.ym, y=t.cancel_rate * 100, mode="lines+markers", line_color=RED))
        ft.update_layout(title="Cancellation rate over time (by arrival month)", height=300, margin=dict(l=10, r=10, t=45, b=10), yaxis_title="%")
        st.plotly_chart(ft, width="stretch")

        with st.expander("Model performance on the untouched 2017 test period"):
            m = pd.Series(meta["test_metrics"]).round(3).rename("value").to_frame()
            st.dataframe(m)
            st.caption(f"Selected model: **{meta['selected_model']}**, trained on arrivals {meta['data_period']['train']}, tested on {meta['data_period']['test']}.")
            st.dataframe(pd.DataFrame(meta["tiers"]).rename(columns={"actual cancel rate_%": "actual cancel rate %", "share_%": "share %"}), hide_index=True)
            for f, cap in [("11_evaluation_curves.png", "Confusion matrix, ROC and precision–recall curves"),
                           ("15_shap_bar.png", "Global feature importance (SHAP)")]:
                p = ROOT / "figures" / f
                if p.exists(): st.image(str(p), caption=cap)
    except Exception as exc:  # noqa: BLE001
        st.error("Dashboard data could not be loaded (`assets/dashboard_stats.json`).")
        st.caption(f"Technical detail: {type(exc).__name__}")

# ============================ TAB 3 : batch scoring ========================
with tab_batch:
    st.subheader("Score many bookings at once")
    st.write("Upload a CSV with the columns below. Rows with problems are listed and skipped – the app never crashes on bad input.")
    template = pd.DataFrame([meta["defaults"]])[H.RAW_FEATURES]
    st.download_button("⬇️ Download CSV template", template.to_csv(index=False), "booking_template.csv", "text/csv")
    up = st.file_uploader("CSV file (max 5,000 rows)", type=["csv"])
    if up is not None:
        try:
            df_in = pd.read_csv(up)
        except Exception:  # noqa: BLE001
            st.error("This file could not be read as a CSV.")
            df_in = None
        if df_in is not None:
            if len(df_in) == 0:
                st.error("The file has no rows.")
            elif len(df_in) > 5000:
                st.error("Please upload at most 5,000 rows.")
            else:
                Xb, errs, gerr = H.validate_inputs(df_in, BOUNDS, LEVELS)
                if gerr:
                    st.error(" ".join(gerr))
                else:
                    ok = np.array([e == "" for e in errs])
                    if (~ok).any():
                        st.warning(f"{(~ok).sum()} row(s) skipped because of invalid values:")
                        st.dataframe(pd.DataFrame({"row": np.where(~ok)[0] + 2, "problem": np.array(errs)[~ok]}), hide_index=True)
                    if ok.any():
                        sc = score_frame(Xb[ok])
                        res = pd.concat([df_in[ok].reset_index(drop=True), sc], axis=1).sort_values("risk_score", ascending=False)
                        a, b, c = st.columns(3)
                        a.metric("Scored", f"{len(res):,}"); b.metric("High risk", int((res.tier == "High").sum())); c.metric("Medium risk", int((res.tier == "Medium").sum()))
                        st.dataframe(res.round(3), hide_index=True)
                        st.download_button("⬇️ Download scored bookings", res.to_csv(index=False), "scored_bookings.csv", "text/csv")

# ============================ TAB 4 : about ================================
with tab_about:
    st.subheader("What this app is – and is not")
    st.markdown(f"""
**Purpose.** Rank new bookings by cancellation risk *at booking time* so hotel staff can decide whether to send a reminder, ask for confirmation or offer a better deal.

**It is decision support, not auto-cancel.** The hotel manager always makes the final decision. A high score is a reason to *contact* a guest, never a reason to cancel a booking or refuse service.

**Model.** {meta['selected_model']} (tuned with time-aware cross-validation) inside one scikit-learn pipeline that also does cleaning, feature engineering and encoding.
Trained on arrivals **{meta['data_period']['train']}**, tested on **{meta['data_period']['test']}** (ROC-AUC {meta['test_metrics']['ROC-AUC']:.3f}).

**The percentage.** {"It is an isotonic-calibrated probability; calibration was checked on the 2017 test period (see the notebook), but real-world rates can drift." if USE_PROB else "It is a **risk score**, not a calibrated probability – use it for ranking and tiers."}

**Limitations**
- Only two Portuguese hotels (one resort, one city), July 2015 – August 2017; behaviour may differ elsewhere or today.
- *Non Refund* bookings were cancelled ~99 % of the time in this data – a recording artefact, not a causal rule. Retrain on the hotel's own data before relying on it.
- No nationality, agent or ID information is used (fairness). Segment features could still act as proxies for customer groups.
- SHAP explanations describe the model, not real-world causes.
- Special requests and price can change after the booking; the form expects the values known at booking. Parking requests were excluded: they are recorded only for guests who showed up (leakage).

**Data.** *Hotel Booking Demand* – Antonio, Almeida & Nunes (2019), Data in Brief 22:41-49, doi:10.1016/j.dib.2018.11.126, licence CC BY 4.0.
""")
