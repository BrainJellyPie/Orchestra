# Orchestra

Orchestra corrects drifted sensors when a trained model moves to a new site. It needs the readings of the original site and unlabeled readings of the new site. The relations among the sensors separate drift from a new mix of cases.

This repository contains the code of the method, of the comparison methods and of the experiments. Data and results are not included.

## Installation

Python 3.10 or later:

```
pip install -r requirements.txt
```

## Example

```python
import sys
sys.path.insert(0, "src")
from orchestra import Orchestra

model = Orchestra(seed=0).fit(home_readings)    # samples x sensors, original site
corrected = model.tune(new_readings)            # raw readings of the new site
print(model.retuned)                            # True for every corrected sensor
curve = model.curve_of(0)                       # correction curve of the first sensor, a function of the raw reading
```

`orchestra.learn_penalty(X, groups)` returns the learned penalty for natural groups of home samples, such as periods or patients. It is passed as `Orchestra(penalty=...)`.

## Experiments

```
python run_all_orchestra_experiments.py all
python more_experiments.py all
python src/tuning.py tuning.csv
python src/tuning_baselines.py tuning_baselines.csv
```

Single stages are started by name, for example `python run_all_orchestra_experiments.py bench`. The stage `validation` reads the output of the stage `penalty`.

| Script | Stage | Content |
|---|---|---|
| run_all_orchestra_experiments.py | bench | comparison on 26 data sets |
| | variants | variants of the method |
| | amount, selection, samples | share and strength of drift, selection of cases, number of samples |
| | other_drift, models, home_simulation | other forms of drift, other models, simulated loss at home |
| | theory, identity | simulations with known distributions |
| | twin, twin_example | gas sensor arrays |
| | months, air, sites | gas sensors over 36 months, street monitor, stations, turbine, forecast, patients |
| | penalty | learned penalty |
| more_experiments.py | house | example with 17 channels |
| | constant_output | sensors with nearly constant output |
| | exchange, twin_repair, exchange_repair | exchange of channels between gas sensor arrays |
| | validation, random_groups | validation at the home site, penalty from random groups |
| | combined | combinations of comparison methods |
| | mixstrength, all_drifted | strength of the new mix, drift of all sensors |
| src/tuning.py, src/tuning_baselines.py | | hyperparameters on six separate data sets |

## Data and output

All data sets are public. They are downloaded from their sources (UCI Machine Learning Repository, OpenML, Penn Machine Learning Benchmarks and the tabular benchmark on Hugging Face) at the first use.

| Variable | Meaning | Value without a setting |
|---|---|---|
| `ORCHESTRA_DATA` | folder for the downloaded data | `data/` |
| `ORCHESTRA_OUT` | folder for the results | `output/` |
| `ORCHESTRA_JOBS` | number of parallel processes | 2 |

## Files

- `src/orchestra.py`: the method
- `src/baselines.py`: comparison methods
- `src/bench.py`: simulated changes of the cases and sensors, prediction models
- `src/tables.py`, `src/realdata.py`: public data sets and real recordings
