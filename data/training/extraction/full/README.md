# Our full extraction dataset

Status: accepted and frozen, version 1.0. Anaëlle Pollart confirms complete collective coverage of the three initial review files by herself and Grégoire, and personally confirms reading and approval of all 133 revised rows. We preserve collective contributions separately from her final sign-off. There are no pending review decisions. Step 4 is complete; fine-tuning has not started.

## Files and counts

| File | Dialogues | Targets |
| --- | ---: | ---: |
| train.jsonl | 1,420 | 2,000 |
| validation.jsonl | 166 | 240 |
| test_human.jsonl | 38 | 40 |
| test_synthetic.jsonl | 182 | 260 |
| test.jsonl | 220 | 300 |

Training preserves 68 existing targets and validation preserves 13. The approved intent quotas are recorded in quality_report.json and the dataset plan. We keep all turns and descendants within their family partition. Some longer received human conversations contribute only an independently evaluable first turn; remaining messages stay test-only in the intake for robustness review.

## Generation and provenance

Python samples catalogue values and structured targets. Two explicitly authorised Codex agents without conversation history wrote separate French wording banks for training and validation. Their inputs excluded the other partitions. generation_contexts.json records boundaries and their limits. The scripts and train_generation.json and validation_generation.json record seeds, sources and checks. The exact Codex model is unknown.

Training contains 280 wording roots and validation 126. These are parameterised banks, not thousands of independently written messages. Changed names or numbers do not create independent root families. Batch acceptance is recorded in dataset_manifest.json and review/decisions.jsonl. Per-row metadata preserves whether an individual example was previously read; we do not claim that every generated row was individually reviewed.

Anaëlle supplied the synthetic test from a separate ChatGPT conversation, reporting GPT-6.2 and no access to the other partitions. We keep the original receipt in ../incoming/test_synthetic_received.jsonl. test_corrections.jsonl records test-only corrections of unavailable leagues, absent players and unsupported scopes. The mistaken Nuno Santos identity was removed; its two-turn case was explicitly revised around catalogue player Kyle Walker. Original Santos wording remains archived. Canonical labels are used for recognised aliases without changing identity. No test wording was supplied to the training or validation agents.

## Checks and limitations

We validate all 2,540 targets with strict Pydantic and replay state changes. We check catalogue labels and references, justified null deletions, family separation, duplicate contexts and cross-partition lexical similarity. Generators also check primary-position compatibility of roles and PlayStyles. The corrected validation seed uses Ligue 1.

There are no automatic blocking errors or cross-partition lexical pairs at ratio 92 or above. The report records 2,359 directly applicable catalogue/state checks and 181 expected clarification outcomes. Ambiguous short names are not resolved to invented players. An empty shortlist differs from an invalid catalogue label.

Training covers 12 positions, 22 league labels and 82 clubs, ages 17–40 and budgets from 450,000 to 148 million euros. About 55.45% of training and 60.42% of validation targets belong to conversations with several turns. These are corpus statistics, not model results. Repeated short messages occur in different contexts; 2,000 targets are not 2,000 unique utterances. Parameterised wording can still be repetitive and needs human assessment.

Our catalogue contains 804 players. We retain primary Position, EA FC Team and market_value_ref_eur conventions. EA FC ratings are scouting assessments and market values are dated estimates. Missing market values stay missing. Tactical roles are context only, without an implemented ranking benefit.

## Human review and reproduction

We draw 200 synthetic training targets, 48 synthetic validation targets and 55 synthetic test targets, rounded up per intent. We add complex and flagged cases and retain earlier real approvals. The compact review tables currently require 206 training, 51 validation and 76 synthetic-test reviews, 333 in total. Their only columns are ID, necessary context, coach request and annotated criteria.

We recorded 436 real, versioned final decisions in review/decisions.jsonl under Anaëlle Pollart. The 303 unchanged contexts retain their confirmed collective review basis; the 133 revised rows have fresh final approval. Batch acceptance does not mean that every generated row was read individually.

These commands document construction and checks in our project venv. The generators now deliberately stop while the frozen manifest is present; a future revision needs an explicitly versioned process preserving version 1.0. The checker verifies the frozen data without rewriting it:

```powershell
.\venv\Scripts\python.exe -X utf8 -m src.data.generate_extraction_train
.\venv\Scripts\python.exe -X utf8 -m src.data.generate_extraction_validation
.\venv\Scripts\python.exe -X utf8 -m src.data.check_extraction_dataset
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

The checker verifies test.jsonl against its two subsets without rewriting dataset files, checks frozen hashes, records package versions and updates review reports. It rejects stale review decisions. All 53 final unit tests pass. No local GPU dependencies were installed. Test examples and labels stay outside training generation and tuning. We will report human and synthetic test results separately. Fine-tuning requires a later explicit agreement.

## Targeted human-feedback corrections

The final targeted review was recorded in review/modified_examples.md: 117 modified examples and 16 unchanged turns with changed preceding context, 133 rows. The corrections cover 104 training turns across 33 families, five validation turns across three families, and eight synthetic-test turns across eight families. Budget loss was fixed in 12 related reference clarifications. Replacement wording now distinguishes adding an absent criterion from changing an existing one. Pending budget questions are explicitly resolved or cancelled. Intentional age contradictions and independent foot requirements remain.

The test log remains separate. It records preference removal, valid Thuram clarification and explicit tactical context without new attributes or comparison preferences. Canonical catalogue labels and the requested PlayStyles were checked. Cross-position comparisons and unusual preferences remain valid extraction tasks with limited scouting realism. Some routing suffixes remain because removing them would create duplicate requests or require substantial new wording.

Original generated files are preserved under review/history/. Partition-specific correction overlays are applied by the generators, so reproduction does not discard the fixes. Tests verify replay and idempotence; the corpus was not massively regenerated. All 51 tests pass, quotas and partition checks pass.

review/human_feedback_summary.json records the received report without attributing individual rows to an invented reviewer. review/approval_scope.json proves 303 previously requested contexts unchanged and identifies changed contexts. The user subsequently confirmed the complete earlier scope and personally approved the revised rows. All 436 required versioned decisions are now approved, with no pending corrections.

## Frozen version 1.0

The manifest pins SHA-256 hashes for train.jsonl, validation.jsonl, test.jsonl, test_human.jsonl and test_synthetic.jsonl, plus the review ledger, schema, catalogue and system prompt references. No dataset row was regenerated or altered during final approval. The checker refuses changed frozen files rather than repairing them silently. Original receipts and pre-correction snapshots remain available.

The full corpus is accepted through batch review. A source row may retain pending individual-review metadata when it was not itself in the inspected sample; this does not override the accepted batch manifest or falsely claim individual approval. Future full-corpus loading must use the accepted manifest rather than the pilot reader's per-row approval filter. Model training still requires its separate explicit agreement.
