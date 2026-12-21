"""The review queue: operator target days whose model forecast is far from the operator forecast."""

import plotly.express as px
import streamlit as st

import shared
from grid_forecast import charts, review

st.title("Review queue")
state, log, demand = shared.state(), shared.log(), shared.demand()
threshold = review.settings()["threshold"]
reviews = review.read_reviews(state)
st.caption(f"An operator's target day waits here when its model forecast differs from the operator forecast "
           f"by more than {threshold}% (the mean hourly gap as a share of the model forecast; "
           "config/review.yaml), until a person accepts or overrides it or the day is scored. Override serves "
           "the operator forecast for that whole day; the model forecast is kept, and both are scored.")

if log.empty:
    st.info(shared.EMPTY_LOG.format(state=state))
    st.stop()

if "decided" in st.session_state:
    st.success(st.session_state.pop("decided"))

waiting = review.queue(log, demand, reviews, threshold)
uncompared = review.differences(log, demand).query("hours_compared == 0")
if not uncompared.empty:
    days = ", ".join(f"{o} {t}" for o, t in zip(uncompared["operator"], uncompared["target_day"]))
    st.warning(f"No operator forecast on hand for {days}, so it can't be compared yet. Run "
               "`python -m grid_forecast.refresh` after EIA posts it, before the issue time.")
if waiting.empty:
    st.write("Nothing is waiting for review.")
else:
    st.dataframe(waiting[["operator", "target_day", "difference", "hours", "hours_compared", "model_version"]],
                 hide_index=True, column_config={
                     "target_day": "target day", "model_version": "champion version",
                     "hours_compared": "hours with an operator forecast",
                     "difference": st.column_config.NumberColumn("difference (%)", format="%.1f")})
    labels = [f"{o}, {t}, {d:.1f}% apart" for o, t, d in zip(waiting["operator"], waiting["target_day"],
                                                             waiting["difference"])]
    chosen = waiting.iloc[labels.index(st.selectbox("Operator target day", labels))]
    operator, target_day = chosen["operator"], chosen["target_day"]

    hours = review.hourly(log, demand, operator, target_day)
    shown = hours.melt(id_vars="hour", value_vars=["model forecast", "operator forecast", "naive forecast"],
                       var_name="forecast", value_name="MW")
    figure = px.line(shown, x="hour", y="MW", color="forecast", color_discrete_map=charts.FORECAST_COLORS,
                     labels={"hour": "target hour"}, template=charts.TEMPLATE, height=380,
                     title=f"{operator} on {target_day}")
    st.plotly_chart(figure)
    if chosen["hours_compared"] < chosen["hours"]:
        st.warning(f"{chosen['hours'] - chosen['hours_compared']} of {chosen['hours']} target hours have no "
                   "operator forecast. An override keeps the model forecast for those hours.")

    reviewer = st.text_input("Your name, for the review log")
    accept, override = st.columns(2)
    decision = None
    if accept.button("Accept the model forecast", key="accept"):
        decision = "accept"
    if override.button("Override: serve the operator forecast", key="override"):
        decision = "override"
    if decision:
        try:
            review.decide(state, demand, operator, target_day, decision, reviewer=reviewer.strip())
        except ValueError as e:
            st.error(str(e))
        else:
            st.session_state["decided"] = f"{decision.capitalize()} logged for {operator} on {target_day}."
            st.rerun()

st.subheader("Review log")
if reviews.empty:
    st.write("No reviews yet.")
else:
    st.dataframe(reviews.sort_values("decided_at", ascending=False), hide_index=True,
                 column_config={"difference": st.column_config.NumberColumn("difference (%)", format="%.1f")})
