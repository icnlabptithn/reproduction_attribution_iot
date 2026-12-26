# IoT Traffic Attribution — Research Reproduction
Reproduces **Contrastive Attribution Stability and Classification Reliability under IoT Traffic Scenario Shift**. One workflow, two datasets, three model families. No pretrained classifiers or previous result packages are required.

## 1. Input contract
- CICIoT2023 (**deviation, see CHANGES_FROM_PUBLISHED_V1.md**): the official per-capture CSV directory (149 included sources). The original `ciciot2023.parquet` was unavailable, so `sample23` draws a seeded sample of 3,000 records per file from the CSVs.
- CICIoMT2024: the official dataset directory that contains `WiFI_and_MQTT/attacks/CSV/train` and `test`. The manifest verifies all 72 original CSVs; 50 are used for the binary flooding task. Do not use Kaggle or merge profiling files.
- `protocol/` contains the immutable experiment design: 149+50 selected sources, 89 reserved sources excluded, the audit and paired file assignments, feature names and model/statistical parameters. No previous prediction, metric, or model is included.

## 2. Windows PowerShell
Unzip to a short path, e.g. `D:\research\IoT_Attribution`. Open PowerShell there. Use the same Python 3.12.9 environment as the paper, ideally the existing environment with the exact versions in requirements.txt.
```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
Copy-Item paths.example.json paths.json
notepad paths.json
& $py verify_package.py
& $py run.py selftest
& $py run.py prepare
```
If the original environment already exists, set `$py` to that environment's Python instead, and do not install over it. A new environment must resolve the pinned packages; no automatic downgrades or substitutions. Edit just three paths. Use forward slashes in JSON. Output must be outside the code and data directories.
Review `units/CP00_inventory/` (source inventory, SHA-256, role counts and plan). Then:
```powershell
& $py run.py freeze
& $py run.py run
& $py run.py status
```
The run automatically generates and packs the report. If interrupted, run exactly the same `run` command. If the result ZIP alone is missing but all checkpoints are valid, use `run.py pack`. Never delete LOCK.json or change the data, protocol, code or environment during a run.

## 3. Linux/macOS
Use Python 3.12, `python -m venv .venv`, `source .venv/bin/activate`, install requirements, copy paths.example.json to paths.json, edit paths, then execute the same commands with `python`. The environment is locked at freeze. Reproducing identical numerical values across OS/ML-library builds is not guaranteed.

## 4. Results
Send `paper_results.zip` and `PACK.json` after PASS. Keep the whole results directory including raw score records, exact-vector joins, paired decision records, DONE.json, logs and recovery history. The ZIP contains all aggregate CSVs, selected-row indices, figures, tables, code, frozen design, checkpoint manifests and logs; it intentionally omits bulky per-model score/decision files, which are SHA-256 indexed in record_artifacts.csv. Verify ZIP SHA-256 with PACK.json.
`paper/tables/` contains 5 CSV/LaTeX tables, generated.tex, text result ranges and structural checks. `paper/figures/` contains 5 PDF/PNG figures; `paper/figure_data/` their numerical inputs (the network schematic has no data).
See **guide/Huong_dan_Thuc_nghiem.tex** and its PDF for details. Use the new measured numbers in the manuscript; do not alter outcomes to match the previous report.
