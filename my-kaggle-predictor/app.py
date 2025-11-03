import streamlit as st
import pandas as pd
import numpy as np
from datetime import date
from model_core import (
    TZ, forecast_day_with_overrides, set_checkpoint_from_folder,
    EVENTS_LIST, EVENTS_ON_DATE, ensure_ready
)

st.set_page_config(page_title="Bangladesh Demand Forecast", layout="centered")

st.title("Bangladesh Power Demand – 24h Forecast (Free App)")
st.caption("Hybrid (Ridge + TCN/GRU/Attention) with weather/holiday/event features")

with st.spinner("Loading model & data..."):
    ensure_ready()
    set_checkpoint_from_folder("./outputs/dynamic")

left, right = st.columns([1,1])
with left:
    d = st.date_input("Date (Asia/Dhaka)", value=date.today())
    treat_holiday = st.checkbox("Treat as Holiday", value=False)
with right:
    any_event = st.checkbox("Any Event?", value=False)
    scope = st.radio("Event scope", ["On selected date", "All events"], disabled=not any_event)

events = []
if any_event:
    if scope == "On selected date":
        events = st.multiselect("Pick events", EVENTS_ON_DATE(d))
    else:
        events = st.multiselect("Pick events", EVENTS_LIST)

st.subheader("Conservative settings")
c1, c2, c3 = st.columns([1,1,1])
with c1:
    calib_pct = st.selectbox("Calibrator percentile", [50, 75, 90, 95], index=1)
with c2:
    buffer_pct = st.slider("Safety buffer (%)", 0.0, 15.0, 3.0, 0.5)
with c3:
    floor_on = st.checkbox("Enforce ≥ floor", value=True)

run = st.button("📈 Forecast")

st.markdown("---")
have_actuals = st.checkbox("I have actuals for scoring")
if have_actuals:
    txt = st.text_area("Paste 24 numbers (comma-separated)", height=100, placeholder="e.g. 7234, 7050, ... (24 values)")
    score_btn = st.button("🔁 Score (compare)")

if run:
    day_str = pd.Timestamp(d).tz_localize(TZ).strftime("%Y-%m-%d")
    with st.spinner(f"Forecasting {day_str} ..."):
        fc_df, _ = forecast_day_with_overrides(
            day_str,
            is_holiday=treat_holiday if treat_holiday else None,
            is_event=(len(events) > 0 or scope in ["On selected date", "All events"]) if any_event else None,
            use_calibrator=True,
            window_days=28,
            calib_percentile=int(calib_pct),
            safety_buffer_pct=float(buffer_pct),
            enforce_floor=bool(floor_on),
        )

        st.subheader("24-Hour Forecast (MW)")
        st.dataframe(
            fc_df.round(2).rename_axis("timestamp").reset_index(),
            use_container_width=True
        )

        idx = fc_df.index.tz_convert(TZ).tz_localize(None)
        chart_df = pd.DataFrame({
            "Hour": [ts.strftime("%H") for ts in idx],
            "Hybrid (MW)": fc_df["forecast_mw"].astype(float).values,
            "Baseline (MW)": fc_df["baseline_mw"].astype(float).values if "baseline_mw" in fc_df else np.nan,
        })
        st.line_chart(chart_df.set_index("Hour"))

        csv_bytes = fc_df.round(3).to_csv().encode("utf-8")
        st.download_button("⬇️ Download 24h Forecast (CSV)", data=csv_bytes, file_name=f"forecast_{day_str}.csv", mime="text/csv")
        st.success(f"Done: {day_str}")

if have_actuals and score_btn:
    day_str = pd.Timestamp(d).tz_localize(TZ).strftime("%Y-%m-%d")
    try:
        vals = [x.strip() for x in txt.split(",") if x.strip()]
        if len(vals) != 24:
            st.error("Please provide exactly 24 comma-separated numbers.")
        else:
            with st.spinner("Scoring..."):
                fc_df, _ = forecast_day_with_overrides(
                    day_str,
                    is_holiday=treat_holiday if treat_holiday else None,
                    is_event=(len(events) > 0 or scope in ["On selected date", "All events"]) if any_event else None,
                    use_calibrator=True,
                    window_days=28,
                    calib_percentile=int(calib_pct),
                    safety_buffer_pct=float(buffer_pct),
                    enforce_floor=bool(floor_on),
                )
                true_24 = pd.Series([float(v) for v in vals], index=fc_df.index, dtype="float32")

                y  = true_24.values.astype(float)
                yh = fc_df["forecast_mw"].astype(float).values
                mae  = float(np.mean(np.abs(y - yh)))
                mape = float(np.mean(np.abs((y - yh)/np.maximum(np.abs(y),1e-6))) * 100.0)
                rmse = float(np.sqrt(np.mean((y - yh)**2)))

                st.write(f"**MAE**: {mae:.0f} MW   **MAPE**: {mape:.2f}%   **RMSE**: {rmse:.0f} MW")

                compact = pd.DataFrame({
                    "Hour": [ts.tz_convert(TZ).tz_localize(None).strftime("%H") for ts in fc_df.index],
                    "Actual (MW)": y,
                    "Forecast (MW)": yh,
                })
                compact["Deviation (MW)"] = compact["Forecast (MW)"] - compact["Actual (MW)"]
                compact["|Error| (MW)"]   = np.abs(compact["Deviation (MW)"])
                compact["MAPE (%)"]       = (compact["|Error| (MW)"]/np.maximum(np.abs(compact["Actual (MW)"]),1e-6))*100.0
                compact["Accuracy (%)"]   = 100.0 - compact["MAPE (%)"]
                st.dataframe(compact.round(2), use_container_width=True)

                plot_df = compact[["Hour","Actual (MW)","Forecast (MW)"]].set_index("Hour")
                st.line_chart(plot_df)
    except Exception as e:
        st.error(f"Scoring error: {e}")
