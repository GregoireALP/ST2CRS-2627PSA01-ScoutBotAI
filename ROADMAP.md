# ScoutBot roadmap updates

This file records additions to our V2 roadmap. We keep the original PDF in our local references and record the reasons for changes in `PROJECT_CONTEXT.md`.

## Current experiment

We completed our first QLoRA run with 50 training pairs and three validation targets. Training, adapter saving and reloading passed our technical checks. We observed no improvement on the three validation targets. We keep the evidence in `results/pilot_20261215_173640/`. Anaelle archived the technical trial notebook and its executed copy locally; the four later notebooks remain in the repository with their useful outputs. We grouped later extraction reports into `results/extraction_v2.json` and `results/extraction_hybrid.json`.

## Full extraction dataset

Our [project README](README.md) groups the dataset protocol, provenance, source layout and first pilot results. Step 4 is complete, accepted and frozen at version 1.0: 2,000 training targets, 240 validation targets and 300 test targets, including 40 human and 260 synthetic. The initial review was collective; Anaëlle Pollart personally confirmed the final version. The manifest, decisions, correction patches and three replay snapshots remain available.

We have simplified the repository after completing this step. Obsolete review tables and redundant intermediate reports are removed. We keep one final quality report and the evidence needed to reproduce and verify the data. Our final submission review remains planned below.

## Step 5 and first end-to-end chatbot

Status on 18 December 2026 is in progress. Our final training notebook `notebooks/02_qlora_extraction.ipynb` loads the frozen corpus, compares the base and fine-tuned models on the 300 test targets and saves the adapter. The Colab quota was reached, and Grégoire plans to resume training on his local PC. We will record the real scores once the training is finished.

While the model trains, we built the parts that do not depend on it. `src/recommender.py` filters and ranks players with position percentiles, finds similar players with cosine similarity and compares two players. `src/dialogue.py` runs one dialogue turn: criteria extraction, validation, refinement, search and an answer written from a template with figures from our database. The extractor is a parameter, so we can plug in the fine-tuned model without changing the loop.

On 19 December, Anaëlle reported that the two Colab T4 training epochs finished in 2 h 08, with training loss 0.0311 and validation losses 0.1183 and 0.0814. The post-training evaluation failed on a float/BF16 mismatch, and the Colab session expired before the adapter was saved. We corrected native GPU precision selection and mixed-precision generation, added a two-prompt validation generation check before training and an immediate adapter backup with the available results. A new CUDA run is required. The extraction corpus, hyperparameters, evaluation metrics and prompts are preserved.

The corrected notebook completed the second run on Colab T4. The PEFT adapter was saved, reloaded and verified. On the 300 frozen test targets, valid JSON improved from 14.7% to 73.3%, intent accuracy from 12.7% to 71.0%, exact match from 5.7% to 33.3%, and item F1 from 12.7% to 58.6%. Recommendation exact match remains 2/75 and clarification recall 1/15. We saved the full report in `results/scoutbot_extraction_20261219_171459/resultats.json` and the adapter locally under `models/`. The training and extraction evaluation are complete; the integration and dialogue-level checks remain planned.

We reopened step 5 for targeted optimization because V1 recommendation exact match and clarification recall are insufficient. We preserve the first adapter and introduce a separate proposed 200-example supplement covering all 40 EA FC attributes and clarification cases, with varied coach requests. We add 40 distinct validation questions, one per attribute, alongside the 240 historical validation targets. The new optimization notebook compares inference configurations on both validation sets, conditionally runs one continuation of QLoRA with two presentations of each supplemental training example, freezes the selected configuration and evaluates it on the historical test. Anaelle approved the additional examples and completed the Colab experiment. The continued adapter improves historical validation exact match to 83.8% and complementary attribute accuracy to 82.5%, but the predetermined non-regression rule selects V1 due to two out-of-scope errors. We separately evaluated the candidate on the 300 historical test targets without further training. Its schema validity improves to 99%, intent accuracy to 76.7% and exact match to 36.3%, but criterion F1 is 58.1% and recommendation exact match remains 2/75. At this point we deferred adapter selection until the hybrid evaluation below. Step 11 will include new independent coach requests, especially recommendation, criteria semantics, clarification and mixed everyday interactions.

We now preserve the continued V2 candidate and evaluate hybrid extraction without further training. The diagnostic found that the original repair frequently replaced correct intentions with empty refinements. Our hybrid module combines one LLM generation with explicit evidence for criteria, catalogue resolution and clarification. The reviewed 100-question development and 50-question held-out sets are frozen. Local retrospective results show 82.6% criterion F1 and 26.7% exact recommendation extraction, with weaker downstream strict filter compliance than the original V2 pipeline. We completed the new Colab evaluation using `notebooks/05_hybrid_extraction.ipynb`: hybrid achieved 90% exact match, 97.9% criterion F1, 26/30 exact recommendations and 150/150 returned players satisfying the reviewed strict filters. Anaelle approved the results and selected the continued V2 hybrid extractor. **Step 5 is complete.** The final adapter, fast tokenizer and configuration are in `artifacts/extraction_v2/`; `src/extraction_model.py` verifies them and loads the final callback. Historical backups and full Qwen weights stay local. We plan no additional training or extraction optimization. Step 11 will still evaluate the complete conversation and human relevance of the recommended players.

## Step 7 - Player archetypes (GMM)

We fitted GMMs on all 804 players in six primary position families. BIC, convergence and minimum component size support eight profiles, with two each for central midfielders and wide attackers and a general profile for each of the other four groups. We store the full probabilities by `player_id`, with a PCA visualization and an exploration notebook. The ranking and JSON contract are unchanged. Our targeted optimization retains five position families and improves the stability of the wide profiles using tactical rating contrasts. The full comparison is recorded in notebook 03. Integration into tactical explanations and qualitative evaluation remain future work.

Our updated allocation on 18 December is Anaëlle for archetypes (step 7), RAG (step 8) and Streamlit (step 10), and Grégoire for final training, integration (step 9) and evaluation (step 11). The original V2 numbers its archetypes task as 9. We use the updated numbering for our current work. After completing the remaining modules, we prepare the submission.

## Step 8 - Tactical knowledge base

We prepared 30 French tactical cards and 38 coach questions (30 answerable, three ambiguous, five outside the corpus). The cards, search vocabulary and annotations are AI-assisted proposals awaiting human review. After publishing the first RAG in `9015f6c`, we optimized the retrieval using metadata and football synonyms, word TF-IDF and a multilingual cross-encoder on the three hybrid candidates. Our provisional Recall@3 improved from 58.3% to 78.3%, and top-1 relevance from 33.3% to 56.7%. Four of five out-of-corpus questions are rejected, but ambiguous questions still need clarification at integration. The 38 questions are our development set. The independent human evaluation remains planned for step 11.

We evaluated the frozen V2 at `29fcc07` on 20 separately prepared questions (16 answerable, two ambiguous, two outside the corpus). The provisional independent Recall@3 and Top-1 are both 62.5%; one of two out-of-corpus questions is rejected and neither ambiguous question is rejected. The indicative 80% Recall@3 target was not met. We preserved both sets and results, with no parameter changes. The implementation is technically tested; its qualitative validation and any further optimization decision remain open. The integrated dialogue and an evaluation with human-validated questions and annotations remain planned.

Our final shortlist comparison on the 38 development questions tested 3, 5 and 8 candidates plus equal-weight score fusion on 5 candidates. The original three-candidate V2 retains the best Recall@3 (78.3%), Top-1 (56.7%, tied with the pure cross-encoder variants) and lowest warm retrieval latency (0.32 s). The wider variants reduce Recall@3 to 71.7%, 68.3%, and 75.0% respectively. We retain V2 and document the independent score of 62.5% as a limitation. The 20-question test is now exposed for further development. Any future change to retrieval requires a new independent test. Technical development of the RAG can close after this comparison, pending the human review and the integration evaluation.

## Step 9 - Integration and everyday conversation

We will load the verified final V2 hybrid callback from `src/extraction_model.py` with the optional inference requirements in `requirements-llm.txt`, then connect it and our tactical retrieval function to the dialogue loop. We will verify actual inference on the integration machine, use the original tactical question or the coach's recruitment context, cite retrieved sources and keep player figures from the catalogue. The GMM profile probabilities can enrich explanations for returned player IDs while preserving their ranking. We will handle unresolved tactical roles and player homonyms through the original text, retrieval and catalogue clarification.

For generic tactical requests, we will use the active context and ask for the position, formation, phase of play or intended style if necessary. We will distinguish questions about current results or competition rules from the tactical knowledge covered by our cards. A low retrieval score or unsupported passage should lead to clarification or a coverage statement. Similarity and cross-encoder scores are uncalibrated ranking signals.

We will also handle greetings (bonjour, salut, bonsoir), thanks, farewells, requests about ScoutBot's capabilities, and natural follow-up messages that preserve the active search. We can use simple rules and regular expressions inspired by TP1. A greeting combined with a recruitment request must still reach the extraction and recommendation flow. Fine-tuning solely for these interactions is unnecessary.

## Step 11 - Evaluation

We will evaluate the integrated dialogue, including standalone greetings, thanks, farewells, capability questions, greetings combined with recruitment or tactical requests, and follow-up messages that preserve or refine the active search. We will also assess the relevance of recommendations, archetypes, and tactical citations.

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
