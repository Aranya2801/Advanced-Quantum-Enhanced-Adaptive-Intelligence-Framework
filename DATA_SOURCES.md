# Data Sources

## Primary dataset: synthetic building-energy telemetry (this repository)

| | |
|---|---|
| **Name** | `building_energy_synthetic.parquet` |
| **Generator** | `src/aqiaf/data/generate_synthetic.py` |
| **License** | Apache 2.0 (same as this repository — it's original generated content) |
| **Nature** | **Synthetic.** Not real building telemetry. |
| **Seed** | 42 (reproducible — rerun `pipelines/ingest.py` to regenerate identically) |
| **Size** | 12,960 hourly rows (~540 days), 68 labeled anomalies (0.52%) |

### Why synthetic, and why that's disclosed everywhere

This project runs in a sandboxed environment whose network access is restricted
to package registries (PyPI, npm, GitHub release assets) — it cannot reach
general dataset hosts such as UCI, Kaggle, or government open-data portals.
Rather than ship a fabricated "real" dataset or silently substitute a tiny
bundled CSV, `generate_synthetic.py` produces a seeded, reproducible,
*documented* synthetic series that follows published building-load-shape
properties:

- **Diurnal seasonality**: two-peak commercial/mixed-use load shape
- **Weekly seasonality**: reduced weekend baseline
- **Temperature-driven HVAC load**: convex around an 18–22°C comfort band
- **Occupancy-modulated load** during business hours
- **Annual growth trend** (simulates added equipment over time)
- **Heteroscedastic noise** (variance scales with load level)
- **Labeled anomalies**: spikes (equipment fault), drops (outage), stuck-sensor
  flatlines — each tagged with ground truth so anomaly-detection quality is
  *measured*, not asserted

Every place this dataset is used (README, dashboard, MODEL_CARD.md,
RESPONSIBLE_AI.md) says "synthetic" explicitly. Nothing in this repository
claims the numbers came from a real building.

### Swapping in a real dataset

The pipeline's expected schema is deliberately generic:

```
timestamp (datetime), load_kw (float), temperature_c (float),
occupancy_ratio (float), is_holiday (bool), day_of_week (int)
```

If you run this project with unrestricted network access, a natural real-world
substitute is the UCI Machine Learning Repository's **"Individual household
electric power consumption"** dataset (household-level, not building-level —
you'd drop the occupancy column or derive a proxy) or a utility's published
AMI/smart-meter dataset. Point `pipelines/ingest.py` at a loader that emits
the schema above and every downstream module (features, forecasting, anomaly
detection, quantum, RL, API, dashboard) works unmodified. Always re-verify the
license and citation requirements of whatever real dataset you substitute —
see the licensing checklist below.

## Licensing checklist for any dataset added to this project

1. Find the official source and record its URL.
2. Verify the license terms (redistribution, commercial use, attribution).
3. Record the dataset version/date.
4. Record required attribution/citation text.
5. If redistribution is NOT permitted, do not commit the raw file — commit a
   `data/raw/README.md` with a reproducible download script instead.
6. If redistribution IS permitted, the file may be committed under `data/raw/`.

No third-party dataset is currently bundled in this repository, so no
attribution obligations currently apply beyond this project's own Apache 2.0
license for the synthetic generator code itself.
