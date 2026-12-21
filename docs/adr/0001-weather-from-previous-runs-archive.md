# Training weather is Open-Meteo's 48-hour-old forecast, from February 2024

The model must train on the weather it will have at serving time: a forecast issued before the 13:00 ET issue time on the day before the target day. Open-Meteo's Historical Forecast API looks like that archive, but it stitches together the first hours of each model run, which is close to observed weather. So training uses the Previous Runs API's `_previous_day2` values, forecast 48 hours before each hour. `_previous_day1` would, for afternoon and evening target hours, use forecasts issued after the issue time. That archive is patchy before February 2024, so weather and training rows start 2024-02-01 while demand still starts 2023-12-01. Observed weather (Historical Weather API) is kept only for stage 8's flawed variant.

Decided in the [grilling on #1](https://github.com/bradleyboehmke/grid-demand-forecasting/issues/1#issuecomment-7718859574).

## Considered Options

- **Historical Forecast API** (the original decision): rejected, near-observed lead times.
- **`_previous_day1`**: rejected, it uses forecasts issued after the issue time for late target hours.
- **Fill Dec 2023–Jan 2024 from Historical Forecast**: rejected, it mixes a flawed source into the correct model.
