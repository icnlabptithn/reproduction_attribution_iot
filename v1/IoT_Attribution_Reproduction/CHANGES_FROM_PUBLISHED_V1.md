# Deviations from the published v1 package (CICIoT2023 input only)

Reason: the original `ciciot2023.parquet` (SHA-256 788b23fa…bafaf1d0, row positions fixed by
`protocol/sample_design_2023.csv.gz`) was not obtainable. Everything else (CICIoMT2024, models,
statistics, plans, checkpoints, seeds) is unchanged. All differences from the originally
distributed v1 package are listed below.

## What changed
1. **CICIoT2023 source.** Read from the official per-capture CSVs
   (`cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/`, `CSV/CSV/<attack>/<file>.pcap.csv`), the 149 included
   sources only. The 89 reserved sources were never downloaded or opened.
2. **Sampling.** `src/inputs.py::sample23` draws 3,000 finite rows per file with a per-file seed
   (`rng(seed, 'ciciot2023-csv', group_id)`), the same scheme used for CICIoMT2024, instead of the 447,000
   frozen parquet row positions. Record IDs are `CICIoT2023:<group_id>:<row-in-csv>`. The 447,000 sampled
   records therefore differ from those of the published experiment.
3. **Input verification.** `inventory` checks each file's data-row count against `protocol/sources_2023.csv`
   (not a SHA-256: the manifest only holds the parquet hash) and records each file's actual SHA-256 in
   `input_hashes.csv` / `LOCK.json`. A truncated final row (fewer fields than the header; occurs in
   `DoS-UDP_Flood7`) is not counted, which makes the count equal to the manifest.
4. **Column names.** `COLUMN_MAP23` maps official CSV columns to the normalized feature names. Compact features
   are matched by name. Three Full-profile features are matched by meaning and could not be verified against the
   original parquet: `Tot sum`→`total_sum`, `Number`→`packet_count`, `Variance`→`packet_size_variance`.
   (`Tot size` is unused.) They affect only the two Full-profile configurations.
5. **Config.** `paths.json` key `ciciot2023_archive` (file) became `ciciot2023_root` (directory).
6. **Removed** `protocol/sample_design_2023.csv.gz`; selftest updated; `SHA256SUMS.txt` regenerated.

Results of this run must be reported as a protocol deviation at the CICIoT2023 sampling/input step.
