# Feature definitions and aggregation

The ordered names in config/columns.json are the model interface. G_A and G_A_P denote the context and full candidate models. M0 to M3 denote overall G, G+I, G+I+C and G+I+C+P. The transfer manifest contains only column definitions for adapters.

| Task | G | With I | With C | With P |
|---|---:|---:|---:|---:|
| Fan-in | 860 | — | 870 | 970 |
| Cycle | 860 | — | 871 | 883 |
| Overall | 860 | 862 | 883 | 995 |

**External models.** All models use bank-qualified account keys. GraphSAGE and SAGAD share 14 transaction-derived attributes. GARG-AML uses ten graph features after Louvain filtering. The composite key adds no feature column. Each external implementation retains its own feature transformations.

**G.** gfp.py overrides the shared factory with AMLWorld minutes. The local scatter-gather window is 360 minutes and the other configured graph windows are 1,440 minutes. From 237 generated values and two raw input values, gfp_account_features.py excludes 24 rolling-moment columns. For each retained value, aggregate outgoing mean, outgoing maximum, incoming mean and incoming maximum. There are 215 × 4 columns. An absent direction is missing.

**Fan-in C.** In fanin_context.py, select_050 groups non-self inputs by minute and searches 6, 12 and 24 hours from each start. Maximize unique senders, transaction count and normalized amount, then minimize span, start and window width. Four measures use this episode. For the two follow-up measures an observed outgoing transfer within the next 720 minutes supplies presence and first delay. If none is observed and the window is complete, use 0 and 721. Otherwise both are missing. The end-anchored select_073 requires three senders and uses the first tied optimum without a further self-transfer filter. Six features summarize novelty, age, frequency and recency.

**Fan-in P.** e1_e3.py uses the start-selected incoming transfers. The first seven measures cover owner compression and repeated ownership, physical outbound deduplication and sharing at 1–120 minutes, and ordered or ambiguous relay evidence with a 1–720 minute prior leg and a 1–120 minute subsequent leg. Eleven further summaries cover execution observations, coverage and structure. The 82 rich features in build_ocpm_rich_features.py cover role transitions (24), object relationships (9), timing (34), currency and amount (5) and structural variants (10). The detailed reconstruction uses eligible incoming events across the target period and local 24-hour windows. See ocpm_boundary_feasibility.py and exact_ocpm_structure.py for the object, event, comparison and coverage rules. Selected transitions need not be consecutive in the complete ledger.

**Cycle C.** For each directed pair take its first target minute. The maximum of these minutes anchors the structure. Take the latest observed minute per pair at or before this anchor. Use the median relative amount at that minute. The graph stores `log1p(received amount / first-day currency-specific median received amount)`. The builder reverses this transformation with expm1 before aggregation. The adjacent difference uses log1p of the representative relative amounts. Prior counts use times strictly before anchor minus 1,440 minutes. Equality falls in the recent window. See cycle_generalized_context.py for the route-to-account aggregations. The cy5 prefix and the old protocol's step field are inherited names. The final context uses three links and minutes.

**Cycle P.** multihop_temporal_cycles.cpp searches strictly ordered 2–7 transfer paths with a focal account, with a visit budget of 2,000,000 and path cap of 10,000 per root. The secondary enumeration in cycle_execution_evidence.py has distinct edge and path limits of 2,000,000 and 20,000. Equal minutes do not establish precedence. The selected twelve names in cycle_role_object_variant.py cover search completion, distinct role pairs and delays, comparable amounts and currency, counterparties and owner counts, and path repetition. A variant is a tuple of length, focal position and the first-occurrence coding of owner equivalence. It describes a cycle path. Search limits can leave lower bounds or undefined comparisons.

**Missing values.** Fan-in and overall trees receive native missing values. In overall ranking I distinguishes an inapplicable module from an eligible module with missing observations. For cycle candidate models only, replace nonfinite G with zero and impute additional columns with training-fold medians, using zero for an entirely missing training column. These are modeling choices, never evidence of an observed event.

## Fan-in denominators

FI_T04 divides the selected episode's distinct sender count by the number of distinct non-self senders over the account's full target-period inflow history. FI_A01 divides selected native receipts by target-period native receipts over the same non-self scope. Mixed receiving currencies or a nonpositive total make the latter undefined. The owner compression measure is one minus the number of documented owners divided by distinct sending accounts. The shared outbound fraction uses distinct physical outflows in the eligible union as its denominator. An empty complete follow-up yields count zero and no defined fraction. The three relay fractions use episode anchors as their denominator.

## Fan-in account and transaction integrity

The intermediate `EXTRA_FEATURES_82.parquet` stores `account_id` followed by the 82 columns in
[`rich_columns.json`](../config/rich_columns.json). The account identifier is a join key.
The assembler checks the roster against each block, rejects missing, repeated or unexpected
accounts, and selects the 7 episode measures, 11 summaries and 82 execution features in
model order. Regenerate legacy unkeyed blocks from their witnesses in a fresh workspace.
Sorting an unkeyed file cannot establish the identity of an individual row.

For each anchor, the validator compares the sorted list of physical outbound transaction
IDs in the execution witness with the list obtained after ledger and ownership joins.
The focal account must receive the anchor and send the outbound transfer 1–1,440 minutes
later. Both transfers must be non-self. A shared outbound transfer may occur once for each
of several anchors. Partitions bound temporary storage per comparison and preserve all
transaction IDs. Allow scratch space for both sets of keys and DuckDB spill files.

Run `python tests/rich_integrity.py` for offline checks of shuffled rows, invalid keys,
shared outbound transfers, empty lists and corrupted relationships.
