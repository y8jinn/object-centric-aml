# Validation protocol

## Fan-in groups and targets

For HI-Small, [candidate generation](../phase2_graph_construction/phase3_candidates.py) enumerates simple directed five-hop cycles only in strongly connected components of 5–12 accounts. The [grouping script](../phase2_graph_construction/phase3_group_splits.py) links candidate accounts through documented ownership and joint participation in these registered routes, then takes the transitive closure. This search has a limited scope. The cycle ranking task uses its own three-hop eligibility rule.

The original stratification used a positive label for receipt of a non-self transfer labeled as laundering. The [final fan-in split](../scripts/small.py) keeps those group and fold assignments, excludes four candidates with indeterminate pattern labels and uses the documented fan-in receiver as the positive target for training and evaluation (31 of 60,659 accounts). HI-Medium fan-in groups use documented ownership alone.

## Cycle and overall groups

The cycle strong groups join structural route participants, common owners and direct transfers between candidate accounts. Candidate comparisons use five folds for fan-in and four for cycle. For HI-Small overall, merge owner groups with the saved fan-in and cycle groups. The transfer adapters merge ownership and cycle groups. Overall evaluation uses five folds. LI-Small contributes only overall results. Apply the original assignments for each population. Do not replace a missing partition with a random split.

XGBoost uses 200 histogram trees, depth 6, learning rate 0.1, full row and column sampling, and training-fold negatives divided by positives as the positive weight. The training seed is 20260807 plus the fold number. The published task is retrospective within one observed network. Shared transactions, shared witnesses and the use of earlier history create dependence that group splits alone cannot eliminate.
