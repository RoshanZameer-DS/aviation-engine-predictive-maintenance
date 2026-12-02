# Aviation Predictive Maintenance: Jet-Engine Remaining Life and Shop-Visit Planning

**Aviation predictive maintenance for turbofan jet engines.** Predict how many flight cycles an aircraft engine has left, then turn that forecast into a decision a maintenance planner can act on: **pull the engine for a shop visit, plan one, or keep flying.** The decision is priced against the usual alternative, pulling every engine at a fixed age.

I spent 14 years in aviation maintenance planning and production control, so the question I care about is not "what is the RMSE?" but "when do we take the engine off the wing, and what does being wrong cost?"

## Try it live (nothing to install)

- **[Fleet Control Tower](https://roshanzameer-ds.github.io/aviation-engine-predictive-maintenance/)** (GitHub Pages) · [same dashboard on Hugging Face](https://huggingface.co/spaces/Roshanz/Aviation_Fleet_Control_Tower)
- **[Aviation Engine Maintenance Planner](https://aviation-engine-planner.streamlit.app/)** (Streamlit): change the alert levels and costs and watch the savings recalculate. Free apps sleep when idle, so the first load can take a few seconds.

**Two dashboards from one project**

| | What it is | Live | Run it yourself |
|---|---|---|---|
| **Fleet Control Tower** | A standalone interactive dashboard (single HTML page, no server): fleet status, most at-risk engines, forecasts with uncertainty bands, pull-vs-schedule cost curves | [GitHub Pages](https://roshanzameer-ds.github.io/aviation-engine-predictive-maintenance/) · [Hugging Face](https://huggingface.co/spaces/Roshanz/Aviation_Fleet_Control_Tower) | open `docs/index.html` |
| **Aviation Engine Maintenance Planner** | A Streamlit app: engine-by-engine detail, adjustable alert levels and cost assumptions, live recalculation of the savings | [Streamlit](https://aviation-engine-planner.streamlit.app/) | `streamlit run app/streamlit_app.py`, or Docker |

![Fleet Control Tower](images/control_tower_overview.jpg)
![Forecasts and cost curves](images/control_tower_forecast.jpg)
![Pull vs. fixed schedule](images/control_tower_decision.jpg)
![Streamlit planner](images/app_screenshot.jpg)

## Data

NASA's **C-MAPSS** turbofan simulation (Saxena, Goebel, Simon and Eklund, 2008): four sets of engines run to failure, from 1 operating condition and 1 fault mode (FD001) up to 6 conditions and 2 fault modes (FD004). Each engine reports 21 sensors every flight cycle. The test engines are cut off before failure and come with their true remaining life, which is what every score below is measured on.

**This is simulated data, not real airline data.** Real engines are noisier.

**Where the files come from.** NASA's own download server (`phm-datasets.s3.amazonaws.com`) returned AccessDenied when I built this (2 December 2026), so `src/download_data.py` fetches NASA's unmodified files from a community mirror on Hugging Face. I checked the file hashes against a second independent mirror, and the engine and row counts match NASA's published figures (for example FD001: 100 train engines with 20,631 rows, 100 test engines with 13,096 rows). The script re-verifies the hashes of five key files on every download.

## Results

### 1. Forecast accuracy (NASA's official test engines, RMSE in flight cycles, lower is better)

| Set | Age-only baseline | Ridge | Gradient boosting | MAE (GB) | NASA score (GB) | 80% band covers |
|---|---|---|---|---|---|---|
| FD001 | 32.1 | 19.9 | **16.8** | 12.1 | 436 | 70% |
| FD002 | 38.2 | 30.0 | **27.4** | 18.7 | 9745 | 64% |
| FD003 | 35.3 | 20.5 | **16.7** | 12.5 | 536 | 62% |
| FD004 | 47.8 | 32.3 | **27.7** | 20.1 | 5608 | 54% |

The age-only baseline (predict life from engine age alone) shows how much the sensors add: roughly halving the error on the single-condition sets. Gradient boosting beats the linear model on every set. The NASA score is the dataset's asymmetric metric: predicting failure *later* than it happens is punished harder than predicting it early.

**What this is not.** It is not a state-of-the-art deep-learning result; published sequence models report lower errors on FD001. I chose tabular models on purpose, because they are fast, explainable to a planner, and the decision layer matters more to me than the last few cycles of RMSE.

**Uncertainty bands are still too narrow.** The 80% band should cover the true value for 80% of engines. After calibrating it on out-of-fold errors it covers 54% to 70% on the official test engines. (A first version using quantile models covered 52% to 64%; calibration helped but did not fix it.) Treat the bands as "tighter than they should be".

**Flagging engines that need a visit within 30 cycles** (at each engine's last recorded cycle):

| Set | Engines needing a visit | Caught | False alarms |
|---|---|---|---|
| FD001 | 25 | 17 | 2 |
| FD002 | 61 | 59 | 3 |
| FD003 | 20 | 16 | 0 |
| FD004 | 53 | 46 | 4 |

### 2. The decision layer: predictive pulls vs. a fixed schedule

Each engine is flown until it is pulled (a planned shop visit) or fails (an unplanned, far more expensive event), then renewed. I compare two policies by **cost per flown cycle**, so pulling too early is punished twice (wasted life and more visits) and flying to failure is punished too:

- **Fixed schedule:** pull every engine at the same age. This is the status quo the model has to beat.
- **Predictive:** pull when the smoothed forecast falls below a threshold.

Costs are relative (planned visit = 1, in-service failure = 10, each unused cycle thrown away = 0.005) and **illustrative, not airline data**. The Streamlit app lets you change them.

To avoid flattering the result, the best setting of each policy is **chosen on half of the engines and priced on the other half**, repeated over 30 random splits, using out-of-fold predictions (an engine is never scored by a model that saw it).

| Set | Saving vs best fixed schedule | Worst split | In-service failures: predictive vs scheduled | Typical pull threshold | Typical fixed interval |
|---|---|---|---|---|---|
| FD001 | 54% ± 10 | 25% | 1.1% vs 2.3% | 9 cycles left | every 130 cycles |
| FD002 | 51% ± 3 | 41% | 0.4% vs 1.8% | 12 cycles left | every 135 cycles |
| FD003 | 62% ± 6 | 38% | 0.3% vs 2.1% | 9 cycles left | every 140 cycles |
| FD004 | 59% ± 4 | 54% | 0.6% vs 2.6% | 21 cycles left | every 140 cycles |

**The saving depends on what a failure costs.** If a failure were only twice as costly as a planned visit, the gain is smaller:

| Failure costs (in planned visits) | 2x | 5x | 10x | 20x | 50x |
|---|---|---|---|---|---|
| FD001 | 36% | 50% | 53% | 50% | 47% |
| FD002 | 38% | 47% | 51% | 53% | 50% |
| FD003 | 47% | 59% | 61% | 61% | 62% |
| FD004 | 43% | 53% | 58% | 59% | 58% |

Why the fixed schedule loses so badly: engine lives in this data range from about 128 to 543 cycles, so any single interval is either too late for the weak engines (failures) or far too early for the strong ones (wasted life). Per-engine forecasts remove that trade-off. A real fleet may be less variable than this simulation, which would mean a smaller gain.

## How it works

```
data/raw (NASA)  ->  src/data.py  ->  src/features.py  ->  src/train.py  ->  models/, artifacts/, reports/metrics.json
                                                                   |
                          src/policy.py (price the decisions) <----+----> app/streamlit_app.py, docs/index.html
```

1. **Flight conditions** (`features.py`). FD002 and FD004 mix 6 flight conditions. K-means on the three operating settings finds them, and every sensor is standardised *within* its condition, so a sensor reading caused by a climb is not mistaken for wear.
2. **Features, past only.** Per engine and cycle: current value, 10-cycle exponential mean, 15-cycle slope, 10-cycle spread, plus engine age. Constant sensors are dropped. A test proves that editing the future of an engine never changes earlier features.
3. **Target.** Remaining useful life, capped at 125 cycles (the standard choice: early in life the exact remaining life is unknowable).
4. **Models.** Age-only baseline, Ridge, gradient boosting (`train.py`). The chosen model is gradient boosting.
5. **Honest evaluation.** Scores come from NASA's official test engines. Policy results use out-of-fold predictions grouped by engine, with tune/test halves on top.
6. **Decision layer** (`policy.py`). Predictions become pull / plan / healthy flags and are priced as above.

## Run it

```bash
pip install -r requirements.txt
python src/download_data.py          # 44 MB of NASA files into data/raw/ (hash-checked)
python src/train.py                  # about 5 minutes: models/, artifacts/, reports/metrics.json
python src/build_dashboard.py        # rebuilds docs/index.html
streamlit run app/streamlit_app.py   # the planner app
python src/predict.py FD001 data/raw/test_FD001.txt   # score engines with a saved model
```

The dashboards run from the committed `artifacts/` and `reports/metrics.json`, so you can open them without downloading anything.

**Docker**

```bash
docker build -t aviation-engine-predictive-maintenance .
docker run -p 8501:8501 aviation-engine-predictive-maintenance     # then open http://localhost:8501
```

**Tests** (`pytest tests`): RUL labels and cap, the NASA score, constant-sensor dropping, **no leakage from the future into features**, rolling slope, and the policy cost arithmetic.

## Limits, stated plainly

- The engines are simulated. Real sensor data has noise, missing values and maintenance history that C-MAPSS does not.
- Costs are illustrative. The policy comparison is only as good as the failure-cost assumption (see the sensitivity table).
- Engine sets are small (100 to 260 engines each), so the tune/test halves are noisy; FD001's saving varies by ±10 points across splits and its worst split saved only 25%.
- The uncertainty bands cover fewer engines than they claim (54% to 70% instead of 80%).
- RMSE is higher than published deep-learning results on the same data.

## Project structure

```
src/        download_data.py, data.py, features.py, train.py, policy.py, predict.py, build_dashboard.py
app/        streamlit_app.py
docs/       index.html + plotly.min.js (the Fleet Control Tower)
models/     one saved model per engine set (feature builder + gradient boosting)
artifacts/  test_predictions.csv.gz, oof_predictions.csv.gz (what the dashboards read)
reports/    metrics.json
tests/      test_core.py
```

## Credit

Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008, NASA Ames Prognostics Data Repository. Code: MIT license.
