## moirai-ray-forecast

Time series forecasting CLI using Salesforce Moirai 2.0 via Uni2TS.

### Prerequisites

Ensure Python 3.10+ is available (3.11 recommended) and use a virtual environment.

macOS via Homebrew:

```bash
brew install python@3.11
echo 'export PATH="/opt/homebrew/opt/python@3.11/bin:$PATH"' >> ~/.zshrc
exec zsh
python3.11 --version
```

Alternative via pyenv:

```bash
brew install pyenv
pyenv install 3.11.9
pyenv local 3.11.9
python --version
```

Create a virtual environment and install the project:

```bash
cd /Users/kmanickavasakam/moirai_ray_forecast
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

If PyTorch isn't present, you may need to install a CPU wheel explicitly (platform-dependent):

```bash
# Example CPU install (macOS/Intel or Apple Silicon CPU-only)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install Uni2TS (from source recommended):

```bash
cd /Users/kmanickavasakam/moirai_ray_forecast
git clone https://github.com/SalesforceAIResearch/uni2ts.git vendor_uni2ts
python -m pip install -e 'vendor_uni2ts[notebook]'
```

Install Ray Data (required for the Ray pipeline):

```bash
python -m pip install 'ray[data]'
```

### Moirai 2.0

Moirai is now a required dependency. Install the project (this pulls `huggingface_hub` and `uni2ts` from GitHub):

```bash
python -m pip install -e .
```

Then download the Salesforce Moirai 2.0 R-Small snapshot into `./models/`:

```bash
moirai-download --repo-id Salesforce/moirai-2.0-R-small --target-dir ./models
```

Reference: [Salesforce/moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small)

### Run Moirai forecasting (Salesforce routing export)

Input CSV expected columns (typical Salesforce routing export):

- `RequestDateTime` (preferred), `AcceptDateTime`, or `AssignedDateTime` (used to bucket by week, Sunday start)
- `HandleTime` in seconds (converted to minutes for AHT)

Run end-to-end on the provided example and write output to `forecast_out.csv`:

```bash
cd /Users/kmanickavasakam/moirai_ray_forecast
source .venv/bin/activate

# Optional: download upfront; otherwise moirai-run will auto-download if needed
moirai-download --repo-id Salesforce/moirai-2.0-R-small --target-dir ./models

moirai-run \
  --input /Users/kmanickavasakam/moirai_ray_forecast/examples/daily.csv \
  --output forecast_out.csv \
  --model-dir ./models \
  --repo-id Salesforce/moirai-2.0-R-small \
  --horizon 3 \
  --timezone America/Los_Angeles \
  --time-zone-label "(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)" \
  --channel Case --region "" --skill "" --custom "" --service-territory SF
```

### Ray Data pipeline (read/clean/aggregate → forecast → write)

```bash
cd /Users/kmanickavasakam/moirai_ray_forecast
source .venv/bin/activate

moirai-ray \
  --input /Users/kmanickavasakam/moirai_ray_forecast/examples/daily.csv \
  --output forecast_out.csv \
  --model-dir ./models \
  --repo-id Salesforce/moirai-2.0-R-small \
  --horizon 3 \
  --timezone America/Los_Angeles \
  --time-zone-label "(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)" \
  --channel Case --region "" --skill "" --custom "" --service-territory SF
```

What this does:

- Uses Ray Data to read CSV and clean nulls
- Picks earliest of `RequestDateTime`/`AcceptDateTime`/`AssignedDateTime` per row
- Converts to your timezone and buckets into Sunday-start weeks
- Aggregates weekly volume and AHT (minutes)
- Calls Moirai 2.0 via Uni2TS for [0.1, 0.5, 0.9] quantiles
- Brings the forecast back into Ray and writes a single CSV

Notes:

- Moirai/Uni2TS is required. Install Uni2TS from `vendor_uni2ts` as shown above (recommended).
- If `--model-dir` is empty/missing, the model is auto-downloaded (requires network access).
- You can pipe CSV via stdin using `--input -`.
- Timestamp column is a weekly interval like `Oct 27, 2024 - Nov 02, 2024`.

Output columns:

```
Timestamp,Channel,Region,Skill,Custom,Current Forecasted Volume,Original Forecasted Volume,Volume Adjustment Reason,Forecasted Volume Upper Bound,Forecasted Volume Lower Bound,Current Forecasted Average Handle Time (Minutes),Original Forecasted Average Handle Time (Minutes),Average Handle Time Adjustment Reason,Forecasted Average Handle Time Upper Bound,Forecasted Average Handle Time Lower Bound,Workload Type,Time Zone,Service Territory
```

### CSV schema (Salesforce export)

The tool expects Salesforce routing export fields. Required:

- At least one of: `RequestDateTime`, `AcceptDateTime`, or `AssignedDateTime`
- `HandleTime` (seconds)

### Troubleshooting

- Error mentioning Uni2TS not found: ensure you ran the Uni2TS source install step:

```bash
cd /Users/kmanickavasakam/moirai_ray_forecast
python -m pip install -e 'vendor_uni2ts[notebook]'
```

- On fresh environments, also ensure core deps are present:

```bash
python -m pip install --upgrade pip
python -m pip install 'torch>=2.2' 'transformers>=4.40' 'huggingface_hub>=0.24'
```

### Testing (optional)

```bash
python -m pip install pytest
pytest -q
```


source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
cd /Users/kmanickavasakam/moirai_ray_forecast
python -m pip install -e 'vendor_uni2ts[notebook]'
python -m pip install --upgrade pip
python -m pip install 'torch>=2.2' 'transformers>=4.40' 'huggingface_hub>=0.24'
python -m pip install 'uni2ts @ git+https://github.com/SalesforceAIResearch/uni2ts.git'
moirai-download --repo-id Salesforce/moirai-2.0-R-small --target-dir ./models
moirai-run --input /Users/kmanickavasakam/moirai_ray_forecast/examples/daily.csv --output forecast_out.csv --model-dir ./models --repo-id Salesforce/moirai-2.0-R-small --horizon 3 --timezone America/Los_Angeles --time-zone-label "(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)" --channel Case --region "" --skill "" --custom "" --service-territory SF

python -m pip install 'ray[data]'
moirai-ray --input /Users/kmanickavasakam/moirai_ray_forecast/examples/daily.csv --output forecast_out.csv --model-dir ./models --repo-id Salesforce/moirai-2.0-R-small --horizon 3 --timezone America/Los_Angeles --time-zone-label "(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)" --channel Case --region "" --skill "" --custom "" --service-territory SF





