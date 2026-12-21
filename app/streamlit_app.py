"""Level 2's Streamlit app: a monitoring page and the review queue.

    uv run streamlit run app/streamlit_app.py

Then open http://localhost:8501 (in a Codespace, port 8501 is forwarded). The app reads
the prediction log and the review log from the pipeline's state folder (the repository,
or the folder GRID_FORECAST_STATE names), and the data from the snapshot plus data/live.
The pages are thin: what they show and do is in grid_forecast.monitor and grid_forecast.review.
"""

import streamlit as st

st.set_page_config(page_title="Grid demand forecasting", layout="wide")

page = st.navigation([
    st.Page("monitoring.py", title="Monitoring", default=True),
    st.Page("review_queue.py", title="Review queue"),
])
page.run()
