"""Monitoring: how wrong each forecast was, by operator and target day, beside the yardsticks."""

from datetime import timedelta

import plotly.express as px
import streamlit as st

import shared
from grid_forecast import charts, config, monitor, review

st.title("Monitoring")
log = shared.log()
daily = monitor.daily_errors(log)
if daily.empty:
    st.info(shared.EMPTY_LOG.format(state=shared.state()))
    st.stop()

first, last = daily["target_day"].min(), daily["target_day"].max()
st.caption(f"Target days scored: {first} to {last}. Errors are MAPE (%) against actuals as first reported. "
           "The served forecast differs from the model forecast only where a review overrode it.")

span = (last - first).days + 1
window = st.slider("Target days in the table", 1, span, min(span, monitor.settings()["window_days"])) if span > 1 else 1
table = monitor.performance(log, today=last + timedelta(days=1), window_days=window)
st.subheader(f"MAPE by operator, last {window} target days scored")
st.dataframe(table, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in monitor.FORECASTS})

st.subheader("Daily MAPE by operator")
operators = [o.name for o in config.operators()]
figure = px.line(daily, x="target_day", y="mape", color="forecast", facet_col="operator", facet_col_wrap=3,
                 category_orders={"operator": operators, "forecast": list(monitor.FORECASTS)},
                 color_discrete_map=charts.FORECAST_COLORS, line_dash="forecast",
                 line_dash_map={"model forecast": "solid", "served forecast": "dot", "naive forecast": "solid",
                                "operator forecast": "solid"},
                 labels={"target_day": "target day", "mape": "MAPE (%)"}, template=charts.TEMPLATE, height=560)
figure.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
figure.update_yaxes(matches=None, rangemode="tozero")
st.plotly_chart(figure)

st.subheader("Did review help?")
outcomes = review.outcomes(log, review.read_reviews(shared.state()))
if outcomes.empty:
    st.write("No reviewed target day has been scored yet.")
else:
    st.caption("Reviewed operator days scored so far: MAPE (%) of the model forecast and the forecast served.")
    st.dataframe(outcomes, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                          for c in ("model forecast", "served forecast")})
