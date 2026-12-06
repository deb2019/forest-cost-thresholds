# When does lowering the threshold help after cost weighting in random forests?

Research code for **Leaf size, validation loss and recovery of historical decisions**. The repository contains the experiments, mathematical checks, figures and split-level results for the accompanying manuscript.

[Worked examples](Walkthrough.ipynb) · [Results workbook](Forest_Final_Results.xlsx) · [Reproduction guide](docs/REPRODUCTION.md) · [Datasets](docs/DATASETS.md) · [Citation](CITATION.cff)

## Revised manuscript | 16 additional tasks
[Extension workbook](extension16/Forest_16_Task_Results.xlsx) · [Data inventory and instructions](extension16/README.md)

The original nine UCI tasks and the additional 16 processed tasks use separate protocols. The additional analysis found a reversal on 14 of 16 tasks. Validation selected the cheaper fixed rule in 87 of 96 comparisons. Independent threshold tuning on the weighted score improved mean loss on 12 tasks. See Sections 6.4 and 7.7.

Run `python extension16/check.py` after installing requirements to verify the new tables offline. Full extension refitting requires separately obtained processed files with matching hashes. The commands and Word table snapshot below apply to the original nine-task study only.

## What the experiments ask

Suppose a missed event costs 50 times as much as a false alarm. A forest is trained with a positive weight of 50. Should the decision threshold stay at 0.5 or move to 1/51?

Across nine public tasks, lowering the cutoff reduced mean loss at minimum leaf size one and increased it at twenty in the primary forests. Weighted bootstrap sampling broke this pattern on two of five additional comparisons. The preferred decision depends on outcomes among the newly alerted cases.

![The weighted mean feeds W and D. Removing terminal weights while preserving partitions and bootstrap counts gives the reference score for R.](mechanism.png)

| Policy | Score | Decision rule |
|---|---|---|
| W | Weighted forest | Alert at 0.5 |
| D | Same weighted forest | Alert at the nominal cost threshold |
| R | Fixed-partition unweighted recount | Alert at the nominal cost threshold |
| T | Separately fitted ordinary forest | Alert at the nominal cost threshold |
| G | Weighted forest | Tune a constant cutoff on validation |
| Tuned T | Ordinary forest | Tune a constant cutoff on validation |

In an exploratory five-task pilot, validation loss selected the cheaper of W and D in 48 of 50 configurations. This measures policy selection agreement. Tuning the weighted cutoff more freely gave lower mean loss on four of the five tasks. The configurations reuse observations. Most cost schedules are hypothetical.

## Quick start

Use Python 3.12. From the repository root, create an environment, install the dependencies and verify the supplied outputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check --offline
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Alternatively invoke `.\.venv\Scripts\python.exe` directly. The check needs no dataset downloads after installation. Each run writes to a fresh directory under `runs/` and preserves the archived files.

### Recover one decision without installing packages

```python
from verification.recover import recover

lower, upper, action = recover("0.4", 2, 4, 4, 4)
print(lower, upper, action)  # 1/7 1/4 unresolved
```

The inputs are the archived mean, tree count, lower and upper positive multipliers and miss cost. At the implied threshold of 0.2, both actions are compatible. The bounds refer to a fixed-partition recount under the continuous model.

![Compatible recount means for two equally averaged trees](interval.png)

### Refit all models

Use Linux or WSL with gzip support for Unix .Z files. A CPU is sufficient. Allow time for repeated forest fits. Use fewer workers if memory is limited.

```bash
python reproduce.py full --workers 2
```

This downloads nine UCI archives, verifies SHA-256 hashes, refits the models and checks the regenerated CSV results against the archived values. For offline fitting, place the nine numbered ZIP files in one directory and pass `--offline --cache /path/to/archives`.

## Evidence by manuscript section

| Material | Files |
|---|---|
| Equations and recovery rules | [Exact recovery](verification/recover.py), [rational checks](verification/verify.py), [symbolic and batch checks](theory_checks.py) |
| Sources and class counts | [Cohorts](verification/cohorts.csv), [source guide](docs/DATASETS.md) |
| Leaf-size reversal | [Initial comparisons](exploration/paired.csv), [additional decisions](verification/decision.csv) |
| Policy-selection pilot | [Per-configuration results](verification/diagnostics_pilot.csv), [task means](verification/task_means.csv) |
| Archived records and rounding | [Coverage](verification/coverage.csv), [tree counts](verification/phase.csv), [batch loss](verification/loss.csv) |
| Tables and figures | [Table snapshot](docs/table_snapshot.json), [172 numeric checks](verification/numeric_audit.csv), [figure script](figures.py) |

The default check uses a table extract from the final Word manuscript. Readers with the matching file may run `python reproduce.py check --offline --manuscript /path/to/Forest_Final.docx`. Selected prose values are explicit targets in the checking script. The manuscript and raw third-party archives are excluded from this repository.

## Citation and reuse

Use [CITATION.cff](CITATION.cff) for the software record. Identify the exact release or commit used and credit the original datasets separately. Third-party data remain subject to their respective access and reuse terms. See [NOTICE.md](NOTICE.md).

OpenAI ChatGPT with Codex assisted with study design, derivations, software, analysis, checks, visualisation and writing. Anthropic Claude assisted with literature and manuscript review and language editing.
