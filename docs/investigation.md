# Investigation and automated assessment

Cases are stratified by movement across a ranking boundary. For fan-in the four strata contain 12 cases each. The original selection scores were trained on the non-self incoming-transfer target with 1,865 positives. The later receiver-pattern task with 31 positives has a different target. Cycle selection uses the 28-account boundary on the 565 candidates. The four counts are 2 process-only, 2 context-only, 12 shared and 12 near the boundary outside both rankings. These 28 cases span 25 groups.

| Condition | Fan-in | Cycle |
|---|---|---|
| A | Focal account, claims, recorded owners, scope and transfers | Focal account, recorded ownership, scope and physical transfers |
| B | Adds prior score and rank, behavioral context and seven episode measures with witnesses | Adds eleven context features, structural route sources and normalized amounts |
| C | Adds detailed process features and execution, role, coverage and repetition witnesses | Adds twelve process features with transaction, path, role and variant evidence |

The primary comparison is B to C. Fan-in A changes the prior-score instruction. The B to A difference includes multiple information changes. Variant definitions were not equally visible in all conditions. Ledger observations support temporal associations and do not establish movement of the same funds. Common ownership need not imply common control.

The six PROMPT files, EXACT_QUESTIONS.json and EXACT_OUTPUT_SCHEMAS.json in protocol specify the original investigation. Fan-in uses six verdicts drawn from supported, contradicted and not established. Cycle uses observations and interpretive limits. The later cycle claim experiment is excluded. The reviewer files contain the instructions and schemas for each typology. Do not send the other condition, label, model identity or previous grades as evaluation context.

Generation used gpt-5.2-2025-12-11, medium reasoning, 8,192 output tokens. Each of the 228 reports received one primary automated assessment by gpt-6.1-sol, high reasoning, 16,384 output tokens. No dated evaluator snapshot was exposed. Results reflect automated review. Exact text and model availability may change.

## Outcomes

Count material errors (M1 or M2), unsupported suspicion (YES) and unjustified exclusion (YES) per assessable report. Count only PASS for adequate handling of counter-evidence and adequate follow-up. A partial grade does not count as a pass. For retention, count RETAINED among eligible RETAINED and OMITTED evidence items. Do not turn unavailable judgments into passes. One cycle C review had an unverifiable reviewer citation for materiality, leaving 27 assessable reports for that outcome. All other judgments retain their own denominators.

## New requests

Use the original case-specific payloads and independent reference records locally. The supplied protocol files alone are insufficient to reconstruct the original cases. The preparation and validation modules under investigation document the required fields. The following commands check an existing complete private wire object offline.

~~~bash
python scripts/request.py generation fanin_B private/generation.json
python scripts/request.py evaluation cycle private/review.json
~~~

Only an explicit --send-paid-request can submit a request. The client reads OPENAI_API_KEY from the environment, records a digest before submission and never retries automatically. A directory left after an interrupted request requires reconciliation. The client does not set a spending cap or implement batch scheduling. Keep private payloads outside version control. Check the Oracle, redaction, request scope and schema yourself before any submission.
