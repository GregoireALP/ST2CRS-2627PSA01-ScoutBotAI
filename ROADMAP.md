# ScoutBot roadmap updates

This file records additions to our V2 roadmap. We keep the original PDF in our local references and record the reasons for changes in `PROJECT_CONTEXT.md`.

## Current experiment

We are preparing the first QLoRA run with 50 training pairs and three validation targets. `notebooks/01_pilote_qlora.ipynb` is our technical trial notebook. We will review its English explanations and simplify its presentation after we have checked the training run, saved the adapter and reloaded it. We keep the running Colab experiment stable until that check is complete.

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
