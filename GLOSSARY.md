# Grid Demand Forecasting

Forecasts each operator's hourly electricity demand for the next day, once a day, and checks each forecast against what actually happened and against the operator's own forecast. It is the reference system for the Designing ML Systems path and BANA 7075.

## Language

### Who and when

**Operator**:
A grid operator whose demand the system forecasts: one EIA-930 balancing authority, such as ERCOT or PJM. Some are market operators and some are utilities; the system treats them alike.
_Avoid_: BA, balancing authority (except when quoting EIA), utility, region

**Issue time**:
The fixed time each day, 13:00 US Eastern, when the system makes its forecast. Nothing that wasn't available by the issue time may go into a forecast, in training or in production.
_Avoid_: Run time, cutoff, as-of time

**Target day**:
The calendar day being forecast: the day after the issue time, in the operator's own local time.
_Avoid_: Forecast day, prediction date, horizon

**Target hour**:
One of the hours of a target day, numbered from 1 as EIA numbers them in the operator's local time: 24 of them, or 23 and 25 on the days daylight saving time starts and ends.
_Avoid_: Timestep, period

### Forecasts and their yardsticks

**Model forecast**:
What the current champion predicts for an operator's target day.
_Avoid_: Prediction (alone), our forecast

**Served forecast**:
The forecast the system stands behind for an operator's target day: the model forecast, unless a review overrode it with the operator forecast. Both are kept and both are scored.
_Avoid_: Final forecast, published forecast

**Operator forecast**:
The operator's own day-ahead forecast of its demand, as published in EIA-930.
_Avoid_: Utility forecast, benchmark, official forecast

**Naive forecast**:
Demand at the same hour one week earlier, used as the floor any model should beat.
_Avoid_: Baseline (alone), persistence forecast

**Yardstick**:
A forecast reported beside the model's to give its error a scale, never used to decide a promotion: the naive forecast and the operator forecast.
_Avoid_: Benchmark, baseline

**Actuals**:
An operator's demand for a target day, as first reported the next day. Forecasts are scored against actuals as reported then; later revisions don't rescore them.
_Avoid_: Ground truth (alone), observed demand, labels

**Weather forecast**:
The temperature and other weather forecast for an operator's weather point, as it was forecast 48 hours before each target hour. The model trains and predicts on weather forecasts, never on observed weather.
_Avoid_: Weather (alone), weather data

**Weather point**:
The one city whose weather stands in for an operator's whole territory, chosen at its load center. A deliberate simplification.
_Avoid_: Station, location

### Models

**Champion**:
The model currently making model forecasts.
_Avoid_: Production model, current model, live model

**Candidate**:
A newly trained model waiting to be compared with the champion. It becomes champion only through the promotion gate, and from level 2 only with a person's approval too.
_Avoid_: Challenger, new model

**Promotion gate**:
The test a candidate must pass to be offered for promotion: lower error than the champion over the most recent six weeks, and no gated operator made worse by more than a set amount.
_Avoid_: Quality gate, deployment check

**Gated operator**:
An operator that counts in the promotion gate. An operator whose data can't be trusted (SRP, today) is still forecast and monitored but isn't gated.
_Avoid_: Core operator, active operator

**Approval**:
A person's decision to make one candidate that passed the promotion gate champion. From level 2, scheduled retraining leaves a candidate that passed awaiting approval; only an approval moves the champion, except for the very first one. Approving an earlier version that passed is a rollback.
_Avoid_: Sign-off, deployment, release

**Awaiting approval**:
Said of a candidate that passed the promotion gate on scheduled retraining and hasn't been approved. The champion keeps making model forecasts meanwhile.
_Avoid_: Pending, staged

### Data

**Snapshot**:
The fixed, committed copy of raw demand and weather data that lessons and labs reproduce against, re-cut between terms.
_Avoid_: Dataset, sample, extract

**Prediction log**:
The record of every forecast the system made: for each operator and target hour, the model forecast, the served forecast, the champion version that made it and the day it was issued, and, once scored, the actuals and the operator forecast. Each target day is forecast once and each hour scored once.
_Avoid_: Predictions table, forecast history

### Human review

**Review queue**:
The operator target days whose model forecast differs from the operator forecast by more than a set amount, waiting for a person to decide.
_Avoid_: Exceptions list, alerts, flags

**Override**:
A reviewer's choice to serve the operator forecast instead of the model forecast for one operator's target day. The alternative is to accept.
_Avoid_: Adjustment, manual forecast, correction
