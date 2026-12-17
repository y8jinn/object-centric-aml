# Context- and Process-Aware Account Prioritization and Investigation for AML

Two accounts can receive transfers from the same number of senders. One regularly collects payments from familiar counterparties. The other receives a burst of payments from new senders and transfers money out soon afterward. Which account should an analyst review first, and which transactions support that decision?

This repository accompanies *An Object-Centric Framework for Anti-Money Laundering: Context- and Process-Aware Account Prioritization and Investigation*. We use behavioral context to describe how transactions relate to an account’s history. We reconstruct how accounts participate in successive transfers, then use those relationships both to rank accounts and to trace investigation findings back to individual transactions.

[Quick start](#quick-start) · [Ranking results](#account-prioritization) · [Investigation results](#investigation-reports) · [Reproduction guide](docs/reproduction.md)

## Where to start

| Goal | Start here |
|---|---|
| Check the paper’s tables without raw data or API calls | [Generate tables](scripts/tables.py) and [check the results](tests/check_tables.py) |
| Trace how accounts are ranked | [Pipeline stages](scripts/stages.py), [feature definitions](docs/features.md) and [grouped evaluation](docs/cross_validation.md) |
| See what the investigator received | [A/B/C protocol](docs/investigation.md) and [prompts and output schemas](protocol/) |

## Framework

![Four phases of the AML framework from transaction records to account rankings and investigation reports](docs/framework.png)

| Phase | What the code does |
|---|---|
| 1. [Data preparation](phase_one/) | Records each transfer once and links the sender, receiver and documented account holders in OCEL 2.0. |
| 2. [Graph construction](phase_two/) | Identifies accounts that meet the structural criteria for fan-in or cycle analysis. |
| 3. [Account prioritization](prioritization/) | Combines graph features with behavioral context and process features to rank accounts under a fixed review budget. |
| 4. [Investigation](docs/investigation.md) | Links reconstructed relationships to transaction IDs and compares reports written with different levels of evidence. |

### Account Prioritization

We evaluated the incremental contributions of behavioral context
and process features both within structural candidate groups and
across all active accounts.

**Typology-specific ranking (Average Precision)**

| Dataset | Typology | Graph | + Context | + Process |
|---|---|---:|---:|---:|
| HI-Small | Fan-in | 0.3470 | 0.4445 | **0.4551** |
| HI-Small | Cycle | 0.6865 | 0.8296 | **0.8387** |
| HI-Medium | Fan-in | 0.4960 | 0.6460 | **0.6731** |
| HI-Medium | Cycle | 0.7707 | 0.8058 | **0.8393** |

Behavioral context produced the largest observed AP gains within
both candidate groups. Adding process features further increased
AP across all four comparisons.

**Overall account ranking under a fixed review budget**

Across all active accounts, process features contributed the
largest increase in the number of laundering-involved accounts
identified within the top 5% on both HI-Small and HI-Medium.

| AMLWorld dataset | Accounts reviewed | Graph AP | Full AP | Positives with graph features | Positives with full model | Gain |
|---|---:|---:|---:|---:|---:|---:|
| HI-Small | 19,810 | 0.4073 | 0.4218 | 3,213 | 3,279 | +66 |
| HI-Medium | 83,563 | 0.5014 | 0.5227 | 22,216 | 22,808 | +592 |
| LI-Small | 27,028 | 0.1275 | 0.1308 | 1,875 | 1,947 | +72 |

The full overall model adds two eligibility indicators, 21 context features and 112 process features to 860 graph features. On LI-Small, the graph model with eligibility indicators alone achieved the highest AP (0.1316). The full model retrieved the most positives at the stated budget.

These retrospective comparisons use [grouped cross-validation](docs/cross_validation.md) within each observed network. Transactions can connect accounts across folds. After excluding training accounts that shared direct transfers or recorded evidence with held-out accounts, the incremental AP change from adding process features was −0.0009 on HI-Small and +0.0119 on HI-Medium. See the [sensitivity analyses](docs/statistics.md).

## Investigation reports

For each of 48 fan-in accounts and 28 cycle accounts selected from HI-Small, GPT-5.2 generated three reports from the same underlying transfers. GPT-6.1 Sol automatically assessed all 228 reports against the case records.

| Condition | Information available to the investigator |
|---|---|
| **A · Transaction records** | Transfers, documented ownership, the focal account and the observation scope. |
| **B · Behavioral context and baseline information** | Everything in A plus behavioral context. Fan-in reports also received a prior score, rank and seven measures of the inflow episode. Cycle reports received structural routes and normalized amounts. |
| **C · Detailed process evidence** | Everything in B plus reconstructed executions or paths, role transitions and links to the transfers supporting each finding. |

| Outcome | A | B | C |
|---|---:|---:|---:|
| Fan-in reports with a material evidence error ↓ | 35/48 | 27/48 | **7/48** |
| Valid cycle evidence items retained ↑ | 133/176 | 135/176 | **166/176** |

**Why compare B and C?** The two conditions used the same accounts, baseline information, instructions and report format within each typology. Adding detailed process evidence was associated with 20 fewer fan-in reports containing a material error and 31 more valid cycle evidence items retained. The A-to-B comparison includes several changes, including a change in the fan-in instructions.

<details>
<summary>All six investigation outcomes by typology (Table 5)</summary>

| Fan-in | A | B | C |
|---|---:|---:|---:|
| Reports with a material evidence error ↓ | 35/48 | 27/48 | 7/48 |
| Reports with unsupported suspicion ↓ | 23/48 | 12/48 | 4/48 |
| Reports with unjustified evidence exclusion ↓ | 1/48 | 4/48 | 0/48 |
| Valid evidence items retained ↑ | 60/64 | 58/64 | 64/64 |
| Adequate handling of counter-evidence ↑ | 19/48 | 25/48 | 42/48 |
| Adequate follow-up actions ↑ | 19/48 | 19/48 | 30/48 |

| Cycle | A | B | C |
|---|---:|---:|---:|
| Reports with a material evidence error ↓ | 7/28 | 7/28 | 5/27 |
| Reports with unsupported suspicion ↓ | 0/28 | 0/28 | 0/28 |
| Reports with unjustified evidence exclusion ↓ | 5/28 | 5/28 | 1/28 |
| Valid evidence items retained ↑ | 133/176 | 135/176 | 166/176 |
| Adequate handling of counter-evidence ↑ | 19/28 | 21/28 | 22/28 |
| Adequate follow-up actions ↑ | 28/28 | 25/28 | 28/28 |

Retention counts eligible evidence items. The other outcomes count assessable reports. One cycle report in C could not be assessed for material errors because a reviewer citation could not be verified.

</details>

The fan-in cases came from an earlier ranking experiment with a different target. These results describe the selected accounts. See [case selection and grading](docs/investigation.md) and [paired statistical analyses](docs/statistics.md).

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

<details>
<summary>Reconstruct HI-Small from raw data</summary>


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

</details>

## What has been verified?

The [feature definitions](docs/features.md) and [structural variant checks](docs/variants.md) describe how executions are compared within each focal account. The implementation requires no predefined set of fan-in structures.

The study checked saved-model predictions on fixed executions and separately reconstructed a sample of 87 accounts from raw transfers. Full reconstruction and retraining from raw records across all three datasets remain unverified. The release excludes raw data, weights, account-level predictions and private reports. External baselines and new report generation have [additional requirements](docs/reproduction.md).
