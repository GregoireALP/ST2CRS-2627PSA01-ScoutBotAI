# ScoutBot roadmap updates

This file records additions to our V2 roadmap. We keep the original PDF in our local references and record the reasons for changes in `PROJECT_CONTEXT.md`.

## Current experiment

We completed our first QLoRA run with 50 training pairs and three validation targets. Training, adapter saving and reloading passed our technical checks. We observed no improvement on the three validation targets. We keep the evidence in `results/pilot_20261215_173640/`. `notebooks/01_pilote_qlora.ipynb` remains our technical trial notebook. Its review for simple English explanations and a structure consistent with our coursework is still planned.

## Full extraction dataset

Our [project README](README.md) groups the dataset protocol, provenance, source layout and first pilot results. Step 4 is complete, accepted and frozen at version 1.0: 2,000 training targets, 240 validation targets and 300 test targets, including 40 human and 260 synthetic. The initial review was collective; Anaëlle Pollart personally confirmed the final version. The manifest, decisions, correction patches and three replay snapshots remain available.

We have simplified the repository after completing this step. Obsolete review tables and redundant intermediate reports are removed. We keep one final quality report and the evidence needed to reproduce and verify the data. Our final submission review remains planned below.

## Step 5 and first end-to-end chatbot

Status on 17 December 2026: in progress. Our final training notebook `notebooks/02_qlora_extraction.ipynb` loads the frozen corpus, compares the base and fine-tuned models on the 300 test targets and saves the adapter. The training run on Colab is running; we will record the real scores once it is finished.

While the model trains, we built the parts that do not depend on it. `src/recommender.py` filters and ranks players with position percentiles, finds similar players with cosine similarity and compares two players. `src/dialogue.py` runs one dialogue turn: criteria extraction, validation, refinement, search and an answer written from a template with figures from our database. The extractor is a parameter, so we can plug in the fine-tuned model without changing the loop.

Next steps, in order: plug the local model into the dialogue loop, build the Streamlit interface, build and evaluate the tactical RAG, add position archetypes (GMM), evaluate the recommendations and dialogue scenarios, then prepare the submission.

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
