# Context- and Process-Aware Account Prioritization and Investigation for AML

Two accounts can receive transfers from the same number of senders. One regularly collects payments from familiar counterparties. The other receives a burst of payments from new senders and transfers money out soon afterward. Which account should an analyst review first, and which transactions support that decision?

This repository accompanies *An Object-Centric Framework for Anti-Money Laundering: Context- and Process-Aware Account Prioritization and Investigation*. We use behavioral context to describe how transactions relate to an account’s history. We reconstruct how accounts participate in successive transfers, then use those relationships both to rank accounts and to trace investigation findings back to individual transactions.

[Quick start](#quick-start) · [Reconstruction guide](docs/reproduction.md) · [Investigation protocol](docs/investigation.md) · [Statistical methods](docs/statistics.md)

## Framework

![Four phases of the AML framework from transaction records to account rankings and investigation reports](docs/framework.png)

| Phase | What the code does |
|---|---|
| 1. [Data preparation](phase_one/) | Records each transfer once and links the sender, receiver and documented account holders in OCEL 2.0. |
| 2. [Graph construction](phase_two/) | Identifies accounts that meet the structural criteria for fan-in or cycle analysis. |
| 3. [Account prioritization](prioritization/) | Combines graph features with behavioral context and process features to rank accounts under a fixed review budget. |
| 4. [Investigation](docs/investigation.md) | Links reconstructed relationships to transaction IDs and compares reports written with different levels of evidence. |

## What changed at a fixed review budget?

Within HI-Small candidate groups, adding behavioral context to graph features raised average precision (AP) from 0.3470 to 0.4445 for fan-in and from 0.6865 to 0.8296 for cycles. The overall evaluation asks a second question. When all active accounts compete for the same review budget, how many accounts involved in labeled laundering transactions reach the top of the ranking?

| AMLWorld dataset | Accounts reviewed | Graph AP | Full AP | Positives with graph features | Positives with full model | Gain |
|---|---:|---:|---:|---:|---:|---:|
| HI-Small | 19,810 | 0.4073 | 0.4218 | 3,213 | 3,279 | +66 |
| HI-Medium | 83,563 | 0.5014 | 0.5227 | 22,216 | 22,808 | +592 |
| LI-Small | 27,028 | 0.1275 | 0.1308 | 1,875 | 1,947 | +72 |

The full overall model adds two eligibility indicators, 21 context features and 112 process features to 860 graph features. On LI-Small, the graph model with eligibility indicators alone achieved the highest AP (0.1316). The full model retrieved the most positives at the stated budget.

These retrospective comparisons use [grouped cross-validation](docs/cross_validation.md) within each observed network. Transactions can connect accounts across folds. After excluding training accounts that shared direct transfers or recorded evidence with held-out accounts, the incremental AP change from adding process features was −0.0009 on HI-Small and +0.0119 on HI-Medium. See the [sensitivity analyses](docs/statistics.md).

## How did process evidence affect the reports?

An automated evaluator compared reports for the same selected HI-Small accounts. Condition C added detailed process evidence to the information in condition B, with the underlying transfers held fixed.

| Outcome | Condition B | Condition C |
|---|---:|---:|
| Fan-in reports with a material evidence error | 27/48 | 7/48 |
| Valid cycle evidence items retained | 135/176 | 166/176 |

The 176 items come from 28 cycle accounts. The fan-in cases were selected using an earlier ranking target. The [protocol](docs/investigation.md) documents case selection, the information already present in B and the [original instructions and schemas](protocol/).

## Quick start

Use Linux, Python 3.12 and a C++17 compiler with OpenMP support. From the repository root, run the following commands with Python assertions enabled. The checks need no AMLWorld records or API key. `workspace.py` creates a new directory and refuses to overwrite an existing one.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export AML_WORK="$PWD/run-checks"
python scripts/workspace.py
python tests/portable.py
python tests/smoke.py
python tests/variants.py
python scripts/tables.py
python tests/check_tables.py
~~~

Open `tables/` for Tables 1–5, Table A.1 and the LI-Small results. The table script reads stored AP and AUROC values, calculates precision and recall from counts, and aggregates anonymized paired assessments. The tests check these results against the manuscript. They train no models and make no API calls.

## Reconstruct HI-Small

Obtain [IBM AMLWorld](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). Place HI-Small_accounts.csv, HI-Small_Trans.csv and HI-Small_Patterns.txt in data/amlworld/ without reordering rows. Use a new workspace path for each dataset. The input check verifies the original file hashes. The optional records test checks a sample of 1,000 transfers.

~~~bash
export AML_DATA="$PWD/data/amlworld"
export AML_WORK="$PWD/run-hi-small"
python scripts/workspace.py
python scripts/check_inputs.py HI-Small
python tests/records.py
~~~

The next commands run the full computation. Read the [resource estimates and table guide](docs/reproduction.md) first. Only the fit stage trains models. The final command recomputes metrics from the new account predictions.

~~~bash
python scripts/stages.py HI-Small inputs --execute
python scripts/stages.py HI-Small executions --execute
python scripts/stages.py HI-Small verify --execute
python scripts/stages.py HI-Small fit --execute
python scripts/recompute_oof.py
~~~

## What has been verified?

The [feature definitions](docs/features.md) and [structural variant checks](docs/variants.md) describe how executions are compared within each focal account. The implementation requires no predefined set of fan-in structures.

The study checked saved-model predictions on fixed executions and separately reconstructed a sample of 87 accounts from raw transfers. Full reconstruction and retraining from raw records across all three datasets remain unverified. The release excludes raw data, weights, account-level predictions and private reports. External baselines and new report generation have [additional requirements](docs/reproduction.md).
