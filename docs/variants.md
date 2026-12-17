# Account-local fan-in structural variants

## Execution and equivalence

Each eligible non-self incoming transfer anchors a local execution. Within the study window, include receipts of its sender in the preceding 1,440 minutes, other focal receipts within 1,440 minutes on either side, and focal dispatches in the following 1,440 minutes. Include equal-minute events without ordering them. Deduplicate physical transfers by ID.

The graph in phase3_account_prioritization/exact_ocpm_structure.py represents focal and other accounts, documented owners, transfer events, minutes and account-minute bundles. Directed edges preserve ownership, sender and receiver roles, membership and succession between selected minutes per account. The anchor event receives the same color as other events. Amounts, absolute timestamps and identity values are excluded from structural equivalence.

Both phase3_account_prioritization/ocpm_boundary_feasibility.py and phase3_account_prioritization/hi_medium_exact_recurrence_recovery.py start new representative buckets and a new transaction-set cache for each account. An identical transaction set can reuse its local assignment. Otherwise prepare filters candidate graphs. A match requires a checked bijection preserving node colors and typed directed edges. If every candidate is distinct, the first instance becomes a representative. An inconclusive comparison without a confirmed match leaves the execution unresolved. Local numbers have meaning only within the focal account.

The timer starts on entering the account loop, before fetching its transfer arrays. It includes account preparation and execution construction. The worker tests elapsed time after building the event set and updating overlap membership, before extracting transitions and comparing graphs. The event limit is 350 and elapsed time is checked against 30 seconds. This check does not interrupt an ongoing operation. Total account time can exceed 30 seconds. A direct verified bijection can resolve a pair before the backtracking limits of 2,500 nodes and 50,000 candidate checks apply.

The model uses within-account diversity and recurrence. Executions sharing a physical transaction are linked into overlap groups. Entropy uses the distribution of distinct group memberships per class. Complete-window comparisons require resolved executions in distinct groups and more than 48 hours of separation. A group pair contributes at most once. An undefined recurrence fraction remains missing. Cycle uses its own path signatures.

## Historical development sample


The reference set was built once on AMLWorld HI-Small. It predates the final pattern-center and overall evaluations. It was constructed after the original fan-in split and baseline plus context OOF scoring. It was never fitted separately inside each training fold.

1. Among 60,663 structural receivers, take the top floor(0.05 times fold size) by the earlier GFP plus context score within each validation fold. Resolve score ties by ascending bank-qualified account key. Use SHA-256 of seed, a vertical bar and the key to order candidates. The initial seed was amlworld-fanin-phase4-execution-v1-20261103. Exclude prior pilot accounts and groups and skip already selected groups. Take four per fold. None of the first 20 had the earlier positive label.
2. The supplement used the same queues and explicitly required a positive label under the earlier non-self incoming-transfer definition. Exclude previously selected accounts, holders and groups. Draw two per fold by the same hash rule with seed amlworld-phase4-development-supplement-v2-20261103. The archive records ten supplemental cases. This is label-informed case selection. The subsequent graph comparisons do not read labels, scores or performance metrics. The audit found no AP or review-yield objective in the class assignment procedure.
3. All 30 receivers occur in the later HI-Small candidate and overall evaluations. The final pattern-center target marks one positive among them. The overall direct-participation target marks ten. These development cases are distinct in purpose from the 48-case investigation study.

The historical workflow grouped 451 development executions into 157 anchor-neutral structures. It tried those representatives before account-local comparisons. The current release needs neither the development sample nor any previously learned classes.

## Exhaustive fixed-execution sensitivity check

| Dataset | Fan-in accounts | Anchors | Historical structures used | Matched anchors | Unresolved in both runs |
|---|---:|---:|---:|---:|---:|
| HI-Small | 60,663 | 1,293,733 | 155 | 171,069 | 9,820 |
| HI-Medium | 330,668 | 11,262,006 | 105 | 1,627,485 | 206,870 |
| LI-Small | 82,865 | 1,766,006 | 95 | 235,264 | 22,168 |

All 157 historical structures were removed together. Holding transaction membership fixed, every resolution status and within-account partition agreed up to class renaming. All unresolved executions exceeded the event limit. This audit did not reapply wall-clock censoring. It recomputed 13 affected columns and reassembled 87 unaffected columns. Two entropy columns differed by at most 4.45 × 10⁻¹⁶ on 64 HI-Medium accounts before conversion. Class membership counts agreed. All missingness masks and float32 inputs matched.

| Dataset | Task | Accounts | Pooled AP in both runs | Positives at budget in both runs |
|---|---|---:|---:|---:|
| HI-Small | Fan-in | 60,659 | 0.455101 | 29 of 3,033 |
| HI-Medium | Fan-in | 330,652 | 0.673139 | 265 of 16,533 |
| HI-Small | Overall | 396,218 | 0.421791 | 3,279 of 19,810 |
| HI-Medium | Overall | 1,671,263 | 0.522683 | 22,808 of 83,563 |
| LI-Small | Overall | 540,566 | 0.130822 | 1,947 of 27,028 |

Replaying the saved fold models produced identical scores, ranks and top sets. The private models and archived witnesses are excluded from this distribution. This evidence concerns the effect of the historical comparison order on fixed executions. It does not establish fold independence or guarantee identical resource behavior on new data.

## Bounded replay from transaction rows

A separate engineering audit projected raw transaction rows to bank-qualified endpoints, source row IDs and minute timestamps, joined documented holders and ran the distributed execution workers with their original time checks. The selection included the 30 development accounts, historical matches and nonmatches, partial coverage, large executions, high diversity and repeated structures. Targeted selection used archived diagnostics. Classification received only transaction and account information and scheduling metadata.

Run python tests/variants.py after workspace initialization for an independent synthetic test of both worker paths. It checks class resets, repeated and distinct structures, and the event limit. The sample audit does not establish complete raw-to-model reproduction.

### Targeted replay results

| Dataset | Accounts | Anchors | Accounts with a historical match | Previously over 30 seconds | Unresolved anchors in both runs |
|---|---:|---:|---:|---:|---:|
| HI-Medium | 19 | 14,644 | 9 | 2 | 13,691 |
| HI-Small | 47 | 3,130 | 34 | 2 | 1,748 |
| LI-Small | 21 | 3,472 | 8 | 2 | 2,492 |

The audit selected the original 30 development accounts, all accounts with archived total processing time above 30 seconds, and up to four extreme examples per criterion among other accounts. The criteria were anchor volume among nonmatches with a resolved execution, matched-anchor count, anchor volume among partially resolved cases, distinct structures and repeated group pairs. One HI-Medium entropy case was added. Overlapping cases were counted once per dataset.

The sample used a minimal scheduling roster and the original account master. The audit projected the ledger columns needed by the worker directly from CSV, preserving physical line IDs. It did not regenerate the entire OCEL or repeat candidate screening. HI-Medium used the compact recovery worker for the two historical slow cases. The other 17 HI-Medium accounts were checked on both the ordinary and recovery workers.

All 21,246 anchors agreed on selected, prior and outbound transaction lists, anchor times, overlap groups, resolution status and within-account structural equality. All 17 compared worker outputs agreed. An independent calculation of the 13 affected model inputs from the new witnesses matched the archived float32 values, including missingness. The two groups of checks overlap. These targeted tests did not fit models or rerun the full feature pipeline.
