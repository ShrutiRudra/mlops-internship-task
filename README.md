# MLOps Rolling-Mean Signal Pipeline

A minimal, production-style batch job that loads OHLCV price data, computes a
rolling-mean signal, and writes structured metrics — fully Dockerized and
deterministic.

---

## Repository layout

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration
├── data.csv         # 10 000-row OHLCV dataset (BTC/USD, 1-minute bars)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input    data.csv    \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

Outputs:
- `metrics.json` — machine-readable metrics
- `run.log`      — detailed structured log

---

## Docker build & run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
1. Runs the full pipeline
2. Prints the final `metrics.json` to **stdout**
3. Exits `0` on success, non-zero on failure

### Persist outputs to the host (optional)

```bash
docker run --rm \
  -v "$(pwd)/output:/app" \
  mlops-task
```

> **Note:** mounting `/app` will overlay the container's bundled files, so
> make sure `data.csv` and `config.yaml` are also present in the host
> directory, or use a named sub-directory instead.

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility|
| `window`  | int    | Rolling-mean window size (rows)      |
| `version` | string | Pipeline version tag in metrics JSON |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Signal logic

```
rolling_mean[t] = mean(close[t-window+1 … t])   # min_periods = window
signal[t]       = 1  if close[t] > rolling_mean[t]
                  0  otherwise
```

The first `window - 1` rows yield `NaN` for `rolling_mean` and are **excluded**
from signal computation and from `rows_processed`.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 26,
  "seed": 42,
  "status": "success"
}
```

> `rows_processed` is 9 996 (10 000 rows minus the first 4 NaN rows that
> result from `window=5`).

---

## Error output

On any failure (missing file, bad config, missing column …) the pipeline:
- writes an error JSON to `--output`
- logs the full traceback to `--log-file`
- exits with a non-zero code

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: [...]"
}
```

---

## Reproducibility

Running the pipeline twice with the same `config.yaml` and `data.csv` always
produces **identical** `metrics.json` output.  The NumPy seed is set at
startup; pandas rolling operations are fully deterministic given the same
input.
