# Reproduction guide

## Inspect published aggregates offline

Run the quick start from the repository root. The table writer uses reference/ranking.csv, reference/paired_counts.csv and config/columns.json. Ranking AP and AUROC are stored aggregates originally recomputed from private OOF predictions. Precision and recall are calculated here. The anonymized counts preserve within-case pairing and evidence denominators. This route does not independently recover rankings from raw data.

| Manuscript | Command | Local output |
|---|---|---|
| Table 1 | python scripts/tables.py | tables/table_1.csv |
| Table 2 | python scripts/tables.py | tables/table_2.csv |
| Table 3 | python scripts/tables.py | tables/table_3.csv |
| Table 4 | python scripts/tables.py | tables/table_4.csv |
| Table 5 | python scripts/tables.py | tables/table_5.csv and paired statistics on stdout |
| Table A.1 | python scripts/tables.py | tables/table_A1.csv |
| LI-Small | python scripts/tables.py | tables/li_small.csv |
| Appendix B | Inspect baselines and the commands below | Local comparator outputs |
| Appendix C | python tests/smoke.py after workspace initialization | Schema checks and protocol files |

Run `python tests/check_tables.py` to check population counts, model identities, all five ranking metrics at manuscript precision, all 36 investigation cells and the feature counts in Table A.1. The primary interval and sensitivity summaries are also in reference. New table runs replace only generated tables.

## Resource planning for HI-Small

Use an otherwise idle 12–16 CPU thread Linux machine, 64 GiB RAM or more (96 GiB preferred), and 60–100 GiB of free local SSD storage including temporary files. Allow 3–6 hours for planning. These are engineering allowances for one sequential run, without a wall-time guarantee. No GPU is required for the main rankings. The original job used different batching and recovery steps.

| Stage | Planning time | Basis |
|---|---|---|
| Projection, OCEL and graph | 10–35 min | Original event and graph directory about 3.9 GiB |
| Candidates, label matching and grouped splits | 5–25 min | Includes structural search and exact row matching |
| GFP and account aggregation | 10–30 min | Transaction stage 332 s, peak process RSS about 3.8 GiB |
| Both context blocks | 5–15 min | Fan-in context 241 s |
| Process features and checks | 75–180 min | Historical fan-in successful batch sum 3,892 s, sampled worker peak 9.5 GiB |
| Matrix assembly and verification | 5–20 min | Includes reading all 995 overall columns |
| Training, OOF and scoring | 15–35 min | Overall fold fits totaled 570 s and fan-in 76 s |

The GFP guard is 49,152 MiB. The rich SQL memory setting is 48 GB. Neither bounds total machine usage. One archived M3 fold reached about 14.6 GiB. Avoid concurrent runs. Reserve additional time and scratch space if execution limits are reached. A failed batch must be investigated before a new run. Do not combine partial directories or bypass the split and coverage guards.

## Which numbers are recomputed?

Tables 1–4 and the LI supplement use the cohort and ranking summaries in reference/ranking.csv. The script computes precision and recall from counts. Table 5 uses reference/paired_counts.csv and the archived resampling state. Table A.1 counts ordered manifest columns. tests/check_tables.py contains expected values for regression checks. No report is regraded by those commands.

After a fresh HI-Small fit, run python scripts/recompute_oof.py once to write AML_WORK/ranking/recomputed.csv. This separate evaluator checks the sorted account, label, group and fold digest and computes pooled average precision, AUROC, hits, precision and recall directly from each arm's oof.parquet. It covers the study arms of Tables 2 and 3. The fixed review budgets are 3,033, 28 and 19,810. Raw downloads do not supply external predictions or investigation judgments. For the transfer datasets consult the native evaluation outputs below.

## Reconstruct locally

Run from the repository root and assign a new, as yet nonexistent workspace path to each dataset. Linux symbolic links and a C++17 compiler are required. Keep assertions enabled. Set AML_DATA to the directory containing the three files for the selected dataset, with the names in docs/preprocessing.md. The initial input check uses SHA-256 and rejects changed source files. Do not point AML_WORK at a previous study directory. Omit --execute to preview commands.

~~~bash
export AML_DATA=/path/to/amlworld
export AML_WORK="$PWD/run-hi-small"
python scripts/workspace.py
python scripts/check_inputs.py HI-Small
python scripts/stages.py HI-Small inputs --execute
python scripts/stages.py HI-Small executions --execute
python scripts/stages.py HI-Small verify --execute
~~~

Stop here for a reconstruction without training. Only the next command trains the ten HI-Small arms.

~~~bash
python scripts/stages.py HI-Small fit --execute
~~~

The input phase projects raw rows, maps the OCEL and graph, computes GFP, determines eligibility and pattern labels, constructs groups and calculates context, cycle paths and the seven episode measures. HI-Small uses the original five-hop membership for the fan-in grouping. scripts/small.py reconstructs the Cycle and Overall splits using the shared component algorithm. Split fingerprints cover sorted account ID, group, fold and target. The four unknown fan-in centers remain eligible for the overall module.

The execution stage uses a deterministic account ordinal for scheduling. A compatibility filename contains the term oof_predictions. The ordinal and worker placeholder fold are discarded when joining the feature blocks. The actual folds come from the regenerated group assignments. Each fan-in account is classified independently using exact graph isomorphism. See [variant definitions and validation](variants.md). No historical execution examples are needed. Use a new workspace so previous batch identities and class names cannot be mixed with the current run. The rich SQL reads config/rich_columns.json. Batch hashes and a ledger check protect the witness inputs. Empty witness files use typed zero-row overlays.

The HI-Small verify stage checks the ordered 970, 883 and 995 column matrices against reference SHA-256 fingerprints over float32 values before fold-specific preprocessing, normalizing signed zero and NaNs. A discrepancy requires investigation. The fit stage uses the same matrices, checks groups and writes per-fold models, oof.parquet and metrics.json under AML_WORK/ranking/task/arm. The arms are G, G_A and G_A_P for candidates and M0 through M3 for overall. The model runner reads the population and K contract in config/ranking_tasks.json. Published scores are used only by the separate table route.

For HI-Medium and LI-Small, initialize a fresh AML_WORK for each, then run inputs and executions as above with its dataset name. These adapters have their own preparation checks. Run fit separately to train. HI-Medium includes both candidate tasks and overall. LI-Small reproduces only the reported overall comparison. The dataset validation directories contain 13_overall_models/OOF_AVAILABLE_ARMS.parquet and, for HI-Medium, 18_typology_models/{fanin,cycle}/OOF_SCORES.parquet. The compatibility files created from config/transfer_columns.json supply column definitions.

### Planning for the two transfer datasets

Use a separate shell or change AML_WORK to a new path for each run. The following example previews the stages. Add --execute to the stage commands only after reviewing the resource limits. The fit stage trains new models.

~~~bash
dataset=LI-Small  # or HI-Medium
export AML_WORK="$PWD/run-$dataset"
python scripts/workspace.py
python scripts/check_inputs.py "$dataset"
python scripts/stages.py "$dataset" inputs
python scripts/stages.py "$dataset" executions
python scripts/stages.py "$dataset" fit
~~~

For scheduling, provision roughly 4–10 hours, 96–128 GiB RAM and 100–150 GiB free SSD for LI-Small. For HI-Medium, plan for 24–72 hours or longer, 256–320 GiB RAM and at least 250 GiB free SSD. These are planning estimates based on ledger and execution counts, historical recovery limits and sample runs. They are not measured end-to-end requirements. Allow extra scratch space for database spills. Large HI-Medium batches can exceed these estimates. The ordinary runner does not automatically replay the historical compact-memory recovery. Stop on resource or completeness failures and keep partial results separate. Never replace a failed batch with zeros or a smaller population.

### HI-Medium Fan-in outbound aggregation

The standard `executions` stage calls `fanin_rich` and then the ledger check and
assembly stages. It needs no recovery manifests. The rich stage writes the joined
anchor and outbound transfers once to a temporary Parquet snapshot under
`$AML_WORK/scratch`. DuckDB routes each row by `hash(out_tx) % 32`. All anchors
referring to the same physical outbound transfer therefore stay together. Empty
partitions may have no file. The hash only routes rows.

The stage drops the ledger join view before validating the snapshot. It compares
each account and anchor's outbound IDs, including multiplicities, against the
execution witnesses. It checks direction, distinct endpoints and a delay of
1–1,440 minutes inclusive. The temporary anchor partitions used for these checks
are independent of the 32 outbound partitions. Missing or duplicate references,
invalid links and count mismatches stop the run. Only after validation does the
stage aggregate the same snapshot by account and physical outbound TX. It checks
the total reference count before computing account summaries. An outbound TX
shared by multiple anchors remains one outbound group. The account key stays
outside the 82 feature columns.

The HI-Medium rich stage uses four DuckDB threads, a 160 GB DuckDB memory limit
and a 32 GB limit for DuckDB spill files. Snapshot and validation Parquet files
use additional disk space outside the spill limit. Within the full-run SSD
budget above, keep at least 64 GiB free on the workspace volume before starting
this stage. This is a planning allowance, not a guaranteed peak. Run one large
stage at a time. A low-memory audit previously lost rows during a ledger join.
Do not bypass the witness comparison or treat missing rows as zeros. If the
stage stops, check free space, memory and source coverage before retrying in a
fresh workspace. Keep partial outputs separate.

Run `python tests/rich_integrity.py` for a synthetic check of single evaluation,
shared outbound IDs, partitioned versus unsplit aggregation and invalid inputs.

### Verification limits

The release was checked without training. The clean-environment raw test selects 1,000 September 2 rows and renumbers sample lines locally. Sample IDs are temporary. It checks projection, graph fields and Snap ML setup. The following larger checks were separate from the clean test. HI-Small checks reused the archived graph, transaction truth projection, GFP and fan-in context. Regenerated memberships, targets and folds matched for all three tasks. All 23 cycle additions and seven fan-in episode measures matched exactly. A 100-account fan-in test used a trimmed test roster and retained the SQL formulas. Five of 10,000 values differed before float32 conversion and all matched afterwards. The full matrix test used archived fan-in process values. Saved-model inference matched all overall and fan-in arms and the final Cycle arm. The original weights and intermediate fixtures are excluded. The [local variant replay](variants.md) additionally checks selected accounts across all three datasets. Full raw-to-model runs remain unverified. Large graphs may exhaust memory or time budgets. HI-Medium historically needed exceptional recurrence and memory recovery. Inspect failed batches and stop on any unresolved coverage check. Historical recovery tools can refer to specific interrupted jobs and are outside the normal route.

### External comparators

Use a new HI-Small workspace. Complete the HI-Small `inputs` stage above, including `scripts/small.py split`. No XGBoost fit or earlier predictions are required. The shared adapter reads the OVERALL rows of `08_splits/SPLITS.parquet`, verifies the ordered account, group, label and fold digest, and exports label-free graph inputs. Both endpoints use normalized bank ID and account number. The 5,078,345 transfers include the September 1 history and identify 515,088 accounts. All 396,218 evaluation accounts map to distinct nodes. Bank ID adds no predictor.

Use Linux and Python 3.10. Install [the external dependencies](../baselines/requirements.txt) from the repository root in a dedicated environment. Install the CUDA 12.6 build of PyTorch 2.7.0 and a compatible PyG sampling wheel for GraphSAGE. SAGAD used DGL 1.1.3 on CPU for preprocessing and CUDA for training. Separate environments may be used for the two GNNs. The study used H100 GPUs and capped each process at 8% of GPU memory. Smaller GPUs may run out of memory.

~~~bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r baselines/requirements.txt
python -m pip install --no-index pyg_lib==0.5.0+pt27cu126 -f https://data.pyg.org/whl/torch-2.7.0+cu126.html
~~~

From the repository root, run these commands in the external environment. Change the workspace path if configured elsewhere. The upstream repositories remain separate checkouts.

~~~bash
set -eu
cd "${AML_WORK:-work}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 DGLBACKEND=pytorch
g=outputs/amlworld_hi_overall_gargaml_comparison_v1
s=outputs/amlworld_hi_overall_graphsage_v1
a=outputs/amlworld_hi_overall_sagad_v1
git clone https://github.com/B-Deprez/GARG-AML "$g/official_gargaml"
git -C "$g/official_gargaml" checkout efbcb017f02cf6c9b31020294af314048bb2246a
git clone https://github.com/Cloudy1225/SAGAD "$a/official_sagad"
git -C "$a/official_sagad" checkout faddcbca117b475c8468e87a65c8428b616b694b
python outputs/prepare_inputs.py
for step in prepare features fit evaluate; do python "$g/run_comparison.py" "$step"; done
python "$s/run_graphsage.py" prepare
python "$s/run_graphsage.py" train-all --device cuda
python "$s/run_graphsage.py" evaluate
python "$a/prepare.py"
python "$a/verify_mrq.py"
for fold in 1 2 3 4 5; do python "$a/run_sagad.py" train --fold "$fold"; done
python "$a/run_sagad.py" evaluate
~~~

GARG-AML uses undirected Louvain filtering and full Boost. GraphSAGE builds a fresh undirected graph and 14 attributes. SAGAD uses these exact files and verifies its sampler on every node. Both GNNs regenerate the first split of a shuffled ten-fold stratified group split within each outer training set (seed 1997) and use the same validation accounts. A digest check rejects any change in membership. GARG-AML trains on all four outer training folds.

Each adapter writes METRICS.csv for K = 1,000, 3,033 and 19,810. GARG-AML saves ACCOUNT_SCORES_AND_FOLDS.parquet and the GNNs save OOF_SCORES.parquet. Sort by decreasing score and then ascending account key. Compare against [the published aggregates](../reference/external_metrics.csv). Precision and recall in this file are fractions. A fresh fit may vary with GPU kernels and the environment. Package checks do not constitute a new end-to-end training run.

### Sensitivity and investigation

Run inside work after recreating the corresponding local membership and feature stores. The following are entry points, not a substitute for the stored witness and split contracts.

~~~bash
p=outputs/amlworld_overall_purge_sensitivity_v1
python "$p/prepare_membership.py"
python "$p/train_evaluate.py"
t=outputs/amlworld_hi_small_time_purge_sensitivity_v1
python "$t/run.py" prepare
python "$t/run.py" run
m=outputs/amlworld_hi_small_purge_matched_size_audit_v1
python "$m/run.py" prepare
for seed in 20261212 20261213 20261214; do python "$m/run.py" train "$seed" || break; done
python "$m/evaluate.py"
b=outputs/amlworld_hi_medium_cycle_search_completion_ablation_v1
python "$b/run.py" prepare
python "$b/run.py" run
~~~

The HI-Medium restriction scripts prepare endpoint and witness membership before train.py with TIME_REDUCED, DIRECT_WITNESS_PURGE or TIME_REDUCED_PLUS_DIRECT_WITNESS_PURGE. Each comparison writes METRICS.csv after evaluation. See statistics.md for paired resampling and investigation.md for offline checks and the separate online option. The original blinded payloads, private crosswalks and executable restart journals are excluded. Reconstructing those artifacts is necessary before full online replication.

## Third-party materials

The data, external repository code, package binaries and weights are excluded. Obtain the data directly from the source linked in the README. Review the terms of the specific archives and pinned revisions. GARG-AML includes an MIT license in the pinned checkout. Redistribution rights for SAGAD and the underlying dataset have not been established here. Snap ML is installed separately as a dependency. This package makes no new licensing grant.

### Historical development modules outside the Phase 1–3 runner

Within the staged src directory, cycle_pattern_truth_audit.py and cycle_pattern_split_report.py recover matched participants and strong groups. cycle_documented_protocol.py precedes cycle_generalized_context.py and cycle_documented_population.py. The pattern-center construction uses freeze_fanin_documented_pattern_audit.py, fanin_pattern_center_contract.py and fanin_pattern_center_matching.py. The latter includes a historical score diagnostic. Use the pattern membership in typology_target_supervised_compare.py for supervised labels. For payload creation see select_rich_process_investigation_cases.py, prepare_rich_process_investigation.py, select_cycle12_four_strata.py and assemble_cycle12_four_strata.py. The A adapter lives under the staged phase4_vanilla_raw_baseline output directory. The modules preserve historical checks and must be run in isolation from original data products.

The compiled resampling kernel can be checked with:

~~~bash
g++ -O2 -std=c++17 -fopenmp statistics/hi_small_medium_context_sensitivity/bootstrap.cpp -o "$AML_WORK/bootstrap"
~~~

SQL is embedded in the Python stages and executed by DuckDB. No SQL server is required. Source transformations for transfer datasets use exact string anchors. Preserve formatting inside these kernels. Config files carrying earlier step or path conventions serve as field-name sources where documented. Consult the actual adapter for the final observation and grouping rules.


## Historical recovery tools

Use `scripts/stages.py` for the standard workflow. The HI-Medium workspace already contains the optimized recurrence worker. The archived `fast_recurrence_recovery.py prepare` command expects that file to be absent and will stop in a newly initialized workspace. Do not delete the supplied worker to force that command to run. The historical recovery and comparison scripts depend on intermediate state from specific runs. The stage previews check command construction only.
