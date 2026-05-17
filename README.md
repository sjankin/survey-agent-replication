# Replication Code

Replication package for a pre-registered multi-agent LLM benchmarking study. Full pipeline from survey data collection through agent simulation and alignment analysis.

## Structure

```
analysis/       — statistical analysis scripts (human benchmark + alignment metrics)
agents/         — agent twin construction and LLM experiment pipeline
survey/         — survey frontend (HTML/JS) and Prolific setup scripts
survey/apps-script/ — Google Apps Script backend for response collection
preregistration/ — OSF preregistration submission script
```

## Requirements

```
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in API credentials before running.

## Data

Human benchmark data will be deposited in a public repository upon publication. Taiwan source microdata are governed by a data access licence and cannot be redistributed.

## Reproduction

1. `analysis/analyse_confirmatory.py` — human benchmark ATEs and HTEs
2. `analysis/analyse_alignment_conf.py` — M1–M4 alignment metrics
3. `analysis/analyse_study2.py` — Taiwan agent-simulated application
4. `analysis/analyse_robustness_*.py` — robustness checks and cross-model replication
