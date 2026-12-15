# Our full extraction dataset candidates

Status: prepared and automatically checked, awaiting human review. We have not completed step 4 or started fine-tuning. ChatGPT pre-review helped identify corrections; it does not count as completed human acceptance.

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

Training contains 280 wording roots and validation 126. These are parameterised banks, not thousands of independently written messages. Changed names or numbers do not create independent root families. New rows remain pending review; inherited approved seed targets retain their real review history.

Anaëlle supplied the synthetic test from a separate ChatGPT conversation, reporting GPT-6.2 and no access to the other partitions. We keep the original receipt in ../incoming/test_synthetic_received.jsonl. test_corrections.jsonl records test-only corrections of unavailable leagues, absent players and unsupported scopes. The mistaken Nuno Santos identity was removed; its two-turn case was explicitly revised around catalogue player Kyle Walker. Original Santos wording remains archived. Canonical labels are used for recognised aliases without changing identity. No test wording was supplied to the training or validation agents.

## Checks and limitations

We validate all 2,540 targets with strict Pydantic and replay state changes. We check catalogue labels and references, justified null deletions, family separation, duplicate contexts and cross-partition lexical similarity. Generators also check primary-position compatibility of roles and PlayStyles. The corrected validation seed uses Ligue 1.

There are no automatic blocking errors or cross-partition lexical pairs at ratio 92 or above. The report records 2,359 directly applicable catalogue/state checks and 181 expected clarification outcomes. Ambiguous short names are not resolved to invented players. An empty shortlist differs from an invalid catalogue label.

Training covers 12 positions, 22 league labels and 82 clubs, ages 17–40 and budgets from 450,000 to 148 million euros. About 55.45% of training and 60.42% of validation targets belong to conversations with several turns. These are corpus statistics, not model results. Repeated short messages occur in different contexts; 2,000 targets are not 2,000 unique utterances. Parameterised wording can still be repetitive and needs human assessment.

Our catalogue contains 804 players. We retain primary Position, EA FC Team and market_value_ref_eur conventions. EA FC ratings are scouting assessments and market values are dated estimates. Missing market values stay missing. Tactical roles are context only, without an implemented ranking benefit.

## Human review and reproduction

We draw 200 synthetic training targets, 48 synthetic validation targets and 55 synthetic test targets, rounded up per intent. We add complex and flagged cases and retain earlier real approvals. The compact review tables currently require 206 training, 51 validation and 76 synthetic-test reviews, 333 in total. Their only columns are ID, necessary context, coach request and annotated criteria.

We record real decisions using review/README.md. Meaning errors require source-family corrections and wider review. The status remains awaiting_human_review until current-version decisions and corrections are complete. Batch acceptance does not mean that every generated row was read individually.

We reproduce candidates and checks with our project venv:

```powershell
.\venv\Scripts\python.exe -X utf8 -m src.data.generate_extraction_train
.\venv\Scripts\python.exe -X utf8 -m src.data.generate_extraction_validation
.\venv\Scripts\python.exe -X utf8 -m src.data.check_extraction_dataset
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

The checker rebuilds test.jsonl from its two subsets, records checksums and package versions, and creates the review tables. It rejects stale review decisions. The 47 unit tests pass. No local GPU dependencies were installed. Test examples and labels stay outside training generation and tuning. We will report human and synthetic test results separately. Fine-tuning requires a later explicit agreement.
