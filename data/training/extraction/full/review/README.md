# Our human review checkpoint

The initial review files were fully covered collectively by Anaëlle Pollart and Grégoire. Anaëlle Pollart has personally approved all 133 revised rows. All required decisions are recorded against their current dataset hashes. We review `train_review.md`, `validation_review.md` and `test_synthetic_review.md` before accepting the dataset.

The compact tables show only the ID, necessary context, coach message and proposed criteria. Selection reasons remain in required_reviews.json. We check that the JSON has the intended meaning, includes expressed supported criteria, invents no criteria, preserves omitted fields and removes only explicitly deleted criteria. We also check that the wording sounds natural. A structurally valid annotation may still be wrong.

Our reproducible sample uses seed 42. We draw 10% of synthetic training targets, 20% of synthetic validation targets and 20% of synthetic test targets, rounded up separately for each intent. This gives 200, 48 and 55 sample targets. We add every complex or flagged target not already individually approved. A simple request for a missing second comparison player is covered by sampling; an ambiguous or unknown named player, a contradiction, an unsupported criterion or a failed active-search lookup also requires review. Previously approved seed targets keep their real review history.

We report corrections by section ID. A meaning error blocks its batch and requires correction plus wider review of the affected root family. We do not approve unreviewed examples individually. Batch acceptance records the inspected sample and all resolved flags; it does not claim that every generated row was read.

After the actual review, we record one JSON object per decision in `decisions.jsonl`, with these fields:

```json
{"id":"the section ID","decision":"approved","reviewed_by":"Anaëlle","date":"YYYY-MM-DD","dataset_sha256":"the partition checksum in quality_report.json","note":"optional observation"}
```

The other reviewer is Grégoire. A correction uses `needs_correction` instead of `approved`. This example is documentation, not a completed review. No decisions file is created automatically. The reviewer may also report the completed scope and corrections in the project conversation; we then save those real decisions with the current checksums.

We rerun `venv\Scripts\python.exe -X utf8 -m src.data.check_extraction_dataset` after recording decisions. It rejects stale dataset versions, unknown IDs and missing reviewers. The status can become `accepted` only when automatic checks pass, every required decision is present and no correction remains pending. Model training still requires its separate authorisation.

We do not send the test review, its messages or labels to the training wording generator. Test-only problems are reviewed as evaluation cases, not used to tune the model prompt or hyperparameters.

## Collected feedback and revised version

We received a collective human feedback summary from Anaëlle and Grégoire. We do not know the individual assignments or the exhaustive approved ID set. The targeted table is modified_examples.md, with 133 modified or context-affected rows. approval_scope.json proves which earlier contexts are unchanged. The earlier scope and revised rows are now explicitly confirmed. The ledger records final approval under Anaëlle Pollart, with the original collective basis kept separately. Patch files and archived originals preserve the changes separately for each partition.

Final status: accepted, 436 versioned decisions approved, zero pending decisions. The dataset is frozen in dataset_manifest.json.
