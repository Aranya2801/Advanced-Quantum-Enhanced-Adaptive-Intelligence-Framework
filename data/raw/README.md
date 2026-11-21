# data/raw/

This directory holds the generated synthetic dataset
(`building_energy_synthetic.parquet`) after running `pipelines/ingest.py`
(or `python -m aqiaf.data.generate_synthetic`). It is not committed to
version control by default — regenerate it locally; the generator is seeded
(seed=42) so the output is identical every time.

See `DATA_SOURCES.md` at the repository root for full provenance details and
instructions on substituting a real dataset.
