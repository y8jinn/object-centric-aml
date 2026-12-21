# Context- and Process-Aware Account Prioritization and Investigation for AML

Anti-money laundering (AML) teams can review only a fraction of active accounts. **Which accounts should analysts review first, and which transactions support their findings?**

Imagine two accounts that each receive payments from ten senders. The first collects regular payments from familiar counterparties. The second receives ten payments from new senders in an hour and transfers money out minutes later. Both show the same *fan-in* structure, but the timing and relationships differ.

**Behavioral context** captures how current activity compares with an account’s history. **Object-centric process analysis** reconstructs how accounts interact across successive transfers. We use both to rank accounts and to help analysts trace findings back to individual transactions.

[Framework](#framework) · [Ranking results](#account-prioritization) · [Investigation results](#process-aware-investigation) · [Quick start](#quick-start) · [Reproduction guide](docs/reproduction.md)

## Framework

![The four phases of the AML framework, from transaction records to account rankings and investigation reports](docs/framework.png)

| Phase | What the code does |
|---|---|
| 1. [Data preparation](phase1_data_preparation/) | Records each transfer once in OCEL 2.0, links it to the sending and receiving accounts, and links accounts to their documented owners. |
| 2. [Graph construction](phase2_graph_construction/) | Builds a directed transaction graph and identifies accounts that meet the structural criteria for fan-in or cycle analysis. |
| 3. [Account prioritization](phase3_account_prioritization/) | Combines graph, context and process features to rank accounts for review. |
| 4. [Process-aware investigation](phase4_investigation/) | Supplies transaction IDs and reconstructed relationships to a language model and evaluates the resulting reports against case records. |

For the second account in the example, the model can use the time between the last incoming payment and the next outgoing transfer as a ranking feature. An analyst can use the transaction IDs to verify that sequence in the ledger. Timing alone cannot establish that the same funds moved onward.

## Feature Design

The framework combines generic graph features with behavioral
context and object-centric process features. Each feature group
captures a different aspect of account activity.

| Feature group | Count | What it captures |
|---|---:|---|
| **Graph (G)** | 860 | Transaction patterns and graph statistics aggregated separately for incoming and outgoing transfers. |
| **Eligibility (I)** | 2 | Whether an account meets the structural criteria for fan-in or cycle analysis. |
| **Behavioral context (C)** | 21 | How observed activity relates to historical relationships, transaction timing and amounts. |
| **Process (P)** | 112 | How accounts interact across connected transfers, change roles and participate in recurring transaction structures. |

### Behavioral context and process features

| Typology | Behavioral context | Process features |
|---|---|---|
| **Fan-in** | **10 features** covering inflow concentration, sender novelty, relationship history and subsequent outflows. | **100 features** covering role transitions, shared transactions, ownership relationships, temporal and monetary relationships, and structural variants. |
| **Cycle** | **11 features** covering prior trading relationships, recent activity and amount similarity along structural routes. | **12 features** covering time-ordered paths, role transitions, counterparty and ownership relationships, amount comparability and recurring path structures. |

For example, behavioral context measures how quickly an account
sends money after receiving several transfers. Process analysis
identifies which senders had previously received funds, whether
multiple inflows share a subsequent outflow, and whether similar
transaction arrangements recur over time.

The full model uses 970 features for fan-in candidates,
883 for cycle candidates and 995 for overall account ranking.

See the [feature definitions and aggregation rules](docs/features.md),
[structural variant analysis](docs/variants.md) and
[complete model input columns](config/columns.json).

## Account Prioritization

We evaluated the models retrospectively on synthetic [IBM AMLWorld](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) data. For each dataset, we used [grouped cross-validation](docs/cross_validation.md) within its observed transaction network.

### Which accounts stand out within the same pattern?

A **fan-in** candidate receives transfers from at least three distinct other accounts. A **cycle** candidate belongs to a directed loop of three accounts. We measured average precision (AP) for identifying documented fan-in receivers and cycle participants within their respective candidate groups.

| Dataset | Candidate group | Graph | Graph + context | Graph + context + process |
|---|---|---:|---:|---:|
| HI-Small | Fan-in | 0.3470 | 0.4445 | **0.4551** |
| HI-Small | Cycle | 0.6865 | 0.8296 | **0.8387** |
| HI-Medium | Fan-in | 0.4960 | 0.6460 | **0.6731** |
| HI-Medium | Cycle | 0.7707 | 0.8058 | **0.8393** |

**Behavioral context produced the largest observed AP gain** in each candidate group. Adding process features raised AP further in all four comparisons.

### How many positives reach the review list?

We ranked all active accounts together and held the review budget fixed at the top *K* accounts (about 5% of each dataset). The table shows how many accounts on each review list sent or received a transfer labeled as laundering.

| Dataset | Reviewed (*K*) | G | G + I | G + I + C | G + I + C + P | Full vs. G |
|---|---:|---:|---:|---:|---:|---:|
| HI-Small | 19,810 | 3,213 | 3,220 | 3,216 | **3,279** | **+66** |
| HI-Medium | 83,563 | 22,216 | 22,311 | 22,430 | **22,808** | **+592** |
| LI-Small | 27,028 | 1,875 | 1,942 | 1,910 | **1,947** | **+72** |

**G** = 860 graph features · **I** = 2 indicators of fan-in and cycle eligibility · **C** = 21 behavioral context features · **P** = 112 process features. See the [feature definitions](docs/features.md).

Adding process features to G + I + C yielded **63 more positives on HI-Small** and **378 more on HI-Medium**, the largest incremental gains on both datasets. On LI-Small, G + I achieved the highest AP, while the full model retrieved the most positives at the review cutoff.

All models identify accounts by normalized bank ID and account number. The composite key distinguishes accounts across banks without adding bank ID as a predictor.

<details>
<summary>HI-Small external comparisons at K = 19,810</summary>

| Model | AP | AUROC | Precision (%) | Recall (%) | Positives |
|---|---:|---:|---:|---:|---:|
| GARG-AML | 0.0716 | 0.7022 | 5.95 | 19.84 | 1,179 |
| SAGAD | 0.3382 | 0.8873 | 15.32 | 51.05 | 3,034 |
| GraphSAGE | 0.3703 | 0.9031 | 16.35 | 54.50 | 3,239 |
| XGBoost (G) | 0.4073 | 0.8993 | 16.22 | 54.06 | 3,213 |
| XGBoost (G + I + C + P) | 0.4218 | 0.9051 | 16.55 | 55.17 | 3,279 |

GraphSAGE retrieved 26 more positives than GFP. The full model retrieved 40 more than GraphSAGE. See the [external metrics](reference/external_metrics.csv) for all three review budgets and the [reproduction guide](docs/reproduction.md#external-comparators) for the training procedure.

</details>

<details>
<summary>Overall average precision and sensitivity to shared transactions</summary>

| Dataset | G | G + I | G + I + C | G + I + C + P |
|---|---:|---:|---:|---:|
| HI-Small | 0.4073 | 0.4099 | 0.4109 | **0.4218** |
| HI-Medium | 0.5014 | 0.5036 | 0.5074 | **0.5227** |
| LI-Small | 0.1275 | **0.1316** | 0.1272 | 0.1308 |

Transfers can connect accounts across folds even under grouped cross-validation. We therefore repeated the comparison after excluding training accounts that transacted directly with held-out accounts or shared recorded process evidence with them.

| Change in AP from adding P to G + I + C | HI-Small | HI-Medium |
|---|---:|---:|
| Original evaluation | +0.0109 | +0.0153 |
| After excluding linked training accounts | −0.0009 | +0.0119 |

The gain on HI-Small was sensitive to this exclusion. The analysis also changed the composition of the training set. See the [sensitivity analyses and statistical methods](docs/statistics.md).

</details>

## Process-Aware Investigation

**Does showing how transfers are connected improve the quality of an investigation report?**

For each of 48 fan-in and 28 cycle accounts selected from HI-Small, GPT-5.2 generated three reports using the same underlying transfers. GPT-6.1 Sol assessed each of the 228 reports against the corresponding case records.

| Condition | Information supplied to the investigator |
|---|---|
| **A · Transaction records** | The focal account, transfers, documented ownership and observation scope. |
| **B · Behavioral context and baseline information** | A plus behavioral context. Fan-in inputs also included an earlier model’s score and rank, plus seven measures of the inflow episode. Cycle inputs included structural routes and normalized amounts. |
| **C · Detailed process evidence** | B plus reconstructed fan-in executions or cycle paths, changes in account roles and the transaction IDs supporting each relationship. |

| Outcome | A | B | C |
|---|---:|---:|---:|
| Fan-in reports with a material evidence error ↓ | 35/48 (72.9%) | 27/48 (56.3%) | **7/48 (14.6%)** |
| Valid cycle evidence items retained ↑ | 133/176 (75.6%) | 135/176 (76.7%) | **166/176 (94.3%)** |

Compared with B, the automated evaluator found material errors in **20 fewer fan-in reports** under C. Cycle reports retained **31 more valid evidence items**. We focus on B and C because they shared the same accounts, baseline information, instructions and report format within each typology. Moving from A to B also changed the fan-in instructions.

<details>
<summary>All six investigation outcomes by typology (Table 5) and paired comparisons</summary>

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

Retention counts eligible evidence items. All other outcomes count assessable reports. One cycle report in C could not be assessed for material errors because an evaluator citation could not be verified.

- **Fan-in.** Material errors occurred in B alone for 23 accounts and in C alone for 3 accounts (two-sided exact McNemar test, *p* < 0.001).
- **Cycle.** Retention rose by 17.61 percentage points from B to C (95% paired bootstrap interval, +10.75 to +25.68 percentage points). We resampled accounts with their evidence items together.

See the [paired statistical analyses](docs/statistics.md).

</details>

These results apply to the selected cases. The earlier models used for fan-in case selection predicted whether an account received a laundering-labeled transfer from another account. The fan-in ranking experiment above targets receivers in documented fan-in patterns. See the [case selection and evaluation protocol](docs/investigation.md) and [original prompts and output schemas](protocol/).

## Repository Structure

| Goal | Start here |
|---|---|
| Follow the four phases | [Data preparation](phase1_data_preparation/) → [Graph construction](phase2_graph_construction/) → [Prioritization](phase3_account_prioritization/) → [Investigation](phase4_investigation/) |
| Trace a ranking from inputs to predictions | [Pipeline stages](scripts/stages.py), [configuration](config/) and [feature definitions](docs/features.md) |
| Inspect what the investigator and evaluator received | [A/B/C protocol](docs/investigation.md), [prompts and schemas](protocol/) |
| Check the reported results | [Reference data](reference/), [table generator](scripts/tables.py) and [tests](tests/) |
| Examine the comparisons | [Baselines](baselines/), [sensitivity analyses](sensitivity/) and [statistical tests](statistics/) |
| Run the experiments | [Reproduction guide](docs/reproduction.md) and [scripts](scripts/) |

## Quick Start

### Generate and check the paper’s tables

Run these commands from the repository root with Python 3.12 and assertions enabled. This check requires no raw AMLWorld files, model training or API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3
python scripts/tables.py
python tests/check_tables.py
```

Open `tables/` for Tables 1–5, Table A.1 and the LI-Small results. The script reads stored AP and AUROC values, computes precision and recall from counts, and aggregates anonymized paired assessments. The [table checks](tests/check_tables.py) compare the results with the manuscript.

<details>
<summary>Run the pipeline checks on synthetic examples</summary>

Use Linux and a C++17 compiler with OpenMP support. Keep the virtual environment above active and install the full dependencies. Choose a new path for each workspace. The initialization script refuses to overwrite an existing directory.

```bash
python -m pip install -r requirements.txt
python -m pip check
export AML_WORK="$PWD/run-checks"
python scripts/workspace.py
python tests/portable.py
python tests/smoke.py
python tests/variants.py
python tests/rich_integrity.py
```

</details>

<details>
<summary>Reconstruct HI-Small from raw data and train the ranking models</summary>

Use Linux with a C++17 compiler and OpenMP support. In the active virtual environment, run `python -m pip install -r requirements.txt` if you skipped the pipeline checks. Read the [resource estimates](docs/reproduction.md#resource-planning-for-hi-small) before starting. Place `HI-Small_accounts.csv`, `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from [IBM AMLWorld](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) in `data/amlworld/` without reordering rows.

```bash
export AML_DATA="$PWD/data/amlworld"
export AML_WORK="$PWD/run-hi-small"
python scripts/workspace.py
python scripts/check_inputs.py HI-Small
python tests/records.py  # Optional check on 1,000 transfers
python scripts/stages.py HI-Small inputs --execute
python scripts/stages.py HI-Small executions --execute
python scripts/stages.py HI-Small verify --execute
```

Stop here to verify the model inputs without training. To fit the models and recompute metrics from the new out-of-fold predictions, run the following commands.

```bash
python scripts/stages.py HI-Small fit --execute
python scripts/recompute_oof.py
```

</details>

## Reproducibility and Scope

We verified that grouping fan-in executions independently within each account preserved saved-model predictions on fixed executions across all three datasets. We also reconstructed executions from raw transfers for 87 selected accounts. See the [structural variant checks](docs/variants.md).

Independent end-to-end reconstruction and retraining across all three datasets remain unverified. The release excludes raw records, model weights, account-level predictions and private reports. [External baselines](docs/reproduction.md#external-comparators) and [new investigation requests](docs/investigation.md#new-requests) require additional inputs.

This repository accompanies *An Object-Centric Framework for Anti-Money Laundering: Context- and Process-Aware Account Prioritization and Investigation*.
