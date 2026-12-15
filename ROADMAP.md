# ScoutBot roadmap updates

This file records additions to our V2 roadmap. We keep the original PDF in our local references and record the reasons for changes in `PROJECT_CONTEXT.md`.

## Current experiment

We completed our first QLoRA run with 50 training pairs and three validation targets. Training, adapter saving and reloading passed our technical checks. We observed no improvement on the three validation targets. We keep the evidence in `results/pilot_20261215_173640/`. `notebooks/01_pilote_qlora.ipynb` remains our technical trial notebook. Its review for simple English explanations and a structure consistent with our coursework is still planned.

## Full extraction dataset

Anaëlle approved our strategy and intent counts. Our [dataset plan](data/training/extraction/FULL_DATASET_PLAN.md) keeps 2,000 training targets, 240 validation targets and 300 primary test targets. Our [received-data review](data/training/extraction/incoming/README.md) proposes 40 core test candidates from 65 received messages. Human provenance and independence are confirmed; the 40-target human selection is now finalised with Stamina for Giroud, and 260 synthetic targets will complete the test with the updated intent counts in that review. We report human and synthetic performance separately. We count annotated turns, not conversations, and include the existing pilot data.

1. We collect 18 additional reviewed dialogues prepared with ChatGPT assistance: 12 training dialogues and six validation dialogues. We retain the actual wording and annotation provenance.
2. We reserve test families, collect 40 human test targets, about 20 per member, and generate the 260 synthetic test targets with separate roots and prompts. We freeze both test subsets before model selection and never use them for training generation or tuning.
3. We implement a simple Python scenario generator and corpus checks, then prepare a small batch for human review. We keep our existing pilot unchanged.
4. We combine catalogue-based scenarios with varied AI wording in reviewed batches. We record prompts, model identity, generation settings and human decisions.
5. We apply automatic checks to every target, dialogue update, family assignment and duplicate check. We review stratified samples of synthetic data and every complex or flagged case. We accept batches only after their checks and required reviews pass, record the actual review scope and publish the remaining limitations.

Step 4 status: candidate construction and automatic checks complete, human review pending. We have 2,000 training targets, 240 validation targets and 300 test targets, with the approved intent quotas. Separate authorised agents generated training and validation from isolated contexts; the synthetic test was supplied independently. We corrected the generators after assisted pre-review and kept all test corrections inside that partition. All 47 tests pass. The compact review tables contain 333 pending decisions. We cannot mark this step complete or begin step 5 until the real review and any resulting corrections are recorded. Grégoire can resume directly from full/review/ and quality_report.json.

## Final code review and submission folder

Status is planned. We complete this step at the end of development, before submitting our code by 4 January 2027 at 23:59. We reserve time for this review alongside the code preparation scheduled on 3 January in V2.

- We review our notebooks against the structure of our practical assignments. We explain our methods, choices and observed results in simple English, using `we` and `our`.
- We review functions, checks and imports for clarity. We keep the tests and controls that support correct results and reproducibility.
- We prepare a submission folder with the code, notebooks, permitted data, tests and instructions needed to run the project. We check the setup and run the relevant tests from that folder.
- We leave temporary files, unused diagnostic scripts and assistant working files outside the submission folder. We remove assistant instructions, unused imports, redundant code and unnecessary comments from the submitted files.
- We keep `AGENTS.md` and `PROJECT_CONTEXT.md` separately for project coordination and leave them outside the submission folder.
- We check that both of us can explain, modify and run the submitted code. We describe the AI assistance we used and keep the required sources, licences and attributions.
- We record the files included and the checks we actually completed. We ask for explicit approval before permanently deleting project files or changing Git history.

This step will be complete when our submission folder runs with the documented setup, its required tests pass and both of us have reviewed its contents and explanations.
