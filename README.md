# ScoutBot

We are Anaëlle Pollart and Grégoire, two Master 2 Data & AI students at EFREI. We are building a football recruitment assistant for our Chatbots & Recommender Systems project.

Our intended flow is coach request → structured criteria → player search and tactical explanation. We have completed the player database, the Pydantic contract, a first technical QLoRA trial, the frozen extraction dataset, the recommendation engine, a first dialogue loop with template answers and our GMM player archetypes. The final extraction fine-tuning and its evaluation are complete; we have implemented and evaluated the local tactical retrieval module, and the connection of the local generative model and interface remain planned. We work by relay, without permanent ownership of modules.

### Final extraction training results

We completed the final QLoRA run on a Tesla T4 with FP16, 2,000 training targets, 240 validation targets and two epochs. The training took about 27 minutes, with average training loss 0.0308 and validation losses 0.0865 and 0.0844. We verified the saved adapter and the 300 frozen test targets against the original data.

| Metric | Base Qwen | Fine-tuned Qwen |
| --- | ---: | ---: |
| Valid JSON | 14.7% | 73.3% |
| Intent accuracy | 12.7% | 71.0% |
| Exact match | 5.7% | 33.3% |
| Item precision | 49.3% | 75.3% |
| Item recall | 7.3% | 48.0% |
| Item F1 | 12.7% | 58.6% |

On the 40 human test targets, exact match increased from 0% to 42.5%, and item F1 from 1.9% to 45.3%. We still have limitations in recommendation (2/75 exact match) and clarification (1/15 expected clarification recovered). The dialogue should validate the generated criteria and ask the coach for clarification when necessary. We will assess the integrated system separately.

Our complete results are in `results/scoutbot_extraction_20261219_171459/resultats.json`. The saved adapter and executed notebook are stored locally in the ignored `models/scoutbot_extraction_20261219_171459/` directory. The base model is Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The archive contains 18,464,768 trainable LoRA parameters and the tokenizer.

## Setup and checks

We use Python 3.11.9 and our existing project venv. Our local requirements cover data preparation, validation, player archetypes and tactical retrieval. GPU training dependencies belong to Colab, not the local environment.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -B -X utf8 -m src.data.check_extraction_dataset
.\venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
```

We install requirements only when needed. The checker verifies the frozen data, schema, catalogue references, dialogue updates, partitions and real review decisions. It updates one summary report. It does not recreate old review tables or write per-turn diagnostic reports.

## Tactical retrieval

We use a small French knowledge base for tactical advice and recruitment explanations. The 30 cards in `data/tactical/cards.tsv` cover roles, formations, defensive and attacking principles, and transitions. Each document includes a stable ID, category, position, role, system, source URL and review status. We consulted the linked Coaches' Voice and FIFA Training Centre materials on 19 December 2026 and wrote short French summaries with AI assistance. The scouting qualities in the cards are qualitative interpretations. The linked publications remain with their original publishers. The original source documents are not distributed. All cards and question annotations initially have the status `proposed_ai`; human-approved rows use `approved_human` after review.

Our selected embedding model is [multilingual-E5-small](https://huggingface.co/intfloat/multilingual-e5-small), a 12-layer multilingual model with 384-dimensional vectors, a 512-token limit, and approximately 471 MB of safetensors weights (MIT licence). We use its recommended `query: ` and `passage: ` prefixes, including for French. It is trained for question-to-passage matching, runs on CPU and has the same approximate weight size as our first model, [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). One short card is one passage, with its title included. We check the token limit before indexing. We normalize vectors and use [ChromaDB](https://cookbook.chromadb.dev/core/collections/) with cosine distance. Similarity is one minus distance.

Our optimized index combines the title, category, role, position labels, formation and a separate vocabulary of football synonyms in `data/tactical/search_terms.tsv` with the original card text. We propose these search terms with AI assistance, and keep the original sourced passage for the answer. We revised T16 using the FIFA Training Centre analysis of [the role of the number nine](https://www.fifatrainingcentre.com/en/fwc2022/technical-and-tactical-analysis/the-role-of-the-number-9--more-goals-yet-fewer-attempts.php), especially the timing and direction of runs behind the defensive line.

We combine 65% min-max-scaled dense similarity and 35% word TF-IDF cosine similarity (word unigrams and bigrams, accent normalization, scaled by the highest lexical score for that query). We retrieve all 30 candidates from ChromaDB, select the three highest combined scores, then reorder these candidates using [a multilingual MiniLM cross-encoder](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1). It jointly reads the question and enriched passage and produces an uncalibrated ranking logit. It has approximately 471 MB of additional weights, supports French and runs on CPU with our existing Sentence Transformers dependency. Its revision is pinned in the code. We return only shortlisted passages with dense cosine similarity of at least 0.80. We keep the original dense similarity, hybrid ranking score and cross-encoder logit as separate values.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -X utf8 -m src.tactical_rag "Comment utiliser un faux neuf ?"
.\venv\Scripts\python.exe -X utf8 -m src.evaluate_tactical_rag
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

The first run downloads the two public models. The revisions are pinned in the code and the weights and generated ChromaDB index are stored under the ignored `models/` directory. After downloading, we can set `HF_HUB_OFFLINE=1` to run entirely offline. The corpus and searchable vocabulary fingerprint determines which collection we reuse. Our retrieval function `retrieve(query, top_k=3)` returns ranked passages with source metadata and the three scores, or an empty list when no shortlisted candidate meets the threshold. During integration, the dialogue can use the original tactical question or the recruitment context to retrieve passages and cite their links. Ambiguous questions may still require clarification.

We prepared 38 coach queries in `data/tactical/questions.tsv`. The expected IDs were set before running the embedding model. We report the mean fraction of relevant cards recovered in the first three results (Recall@3), the fraction of correct first results, the effect of the similarity threshold, and the number of ambiguous and out-of-scope queries rejected. We compared three runs on the same questions and cards. Results are provisional and this is our development evaluation, because we selected the method and threshold using these queries.

| Method | Recall@3 | Top-1 relevance | Out-of-scope rejected | Ambiguous rejected |
| --- | ---: | ---: | ---: | ---: |
| MiniLM cosine, threshold 0.35 | 38.3% | 30.0% | 3/5 | 1/3 |
| E5 cosine, threshold 0.75 | 51.7% | 23.3% | 0/5 | 0/3 |
| E5 + TF-IDF, threshold 0.80 | 58.3% | 33.3% | 4/5 | 0/3 |

The initial version at commit `9015f6c` is our fixed reference. We optimized on the same development questions, preserving their IDs and annotations. The additional results are:

| Method | Recall@3 | Top-1 relevance | Out-of-scope rejected | Ambiguous rejected |
| --- | ---: | ---: | ---: | ---: |
| Enriched E5 cosine | 68.3% | 43.3% | 4/5 | 0/3 |
| Enriched E5 + character TF-IDF (25%) | 71.7% | 46.7% | 4/5 | 0/3 |
| Enriched E5 + word TF-IDF (35%) | 78.3% | 46.7% | 4/5 | 0/3 |
| Enriched E5 + word TF-IDF + cross-encoder top 3 | **78.3%** | **56.7%** | **4/5** | **0/3** |

Our final threshold leaves Recall@3 at 78.3%. We recover all expected passages for 23 of 30 queries and one of two for Q19. The optimized approach retrieves the covering centre-back, the regista and the false nine (Q03, Q09, Q14), which were missed by the first version. Q05 and Q07 lose previously retrieved targets, and Q11, Q22, Q23 and Q27 remain misses. For Q19, the 3-5-2 card is retrieved but the wing-back card is absent. We retain the annotations while the binôme reviews them.

We correctly reject weather, cooking, recent match results and club budget questions, while the Champions League tie-break question is still accepted. None of the three ambiguous questions is rejected. We observed that raising the similarity threshold to 0.82 rejects one ambiguous question, but lowers Recall@3 to 75% and rejects one answerable question. A cross-encoder score threshold also rejects too many answerable questions. These scores are uncalibrated. At step 9, we will consider the active search context, ask about the position, formation, phase of play or tactical objective when the coach's question is underspecified, and decline requests for competition regulations or current results that our corpus does not cover. When retrieval returns no suitable passage, we will ask for clarification or state the coverage limit. For example, a generic request for the best formation should lead to a question about the coach's playing style and available players. We will test these cases with the integrated dialogue. The annotations, cards and search vocabulary require human review, followed by new independent questions before we can report a validated performance estimate.

The full ranked IDs, scores, accepted IDs and comparison summaries are saved in `results/tactical_retrieval_v2.json`. The published reference `results/tactical_retrieval.json` and the initial model baselines `results/tactical_minilm.json` and `results/tactical_e5_dense.json` are preserved. The evaluation command reproduces the four optimized variants; the historical `--minilm` and `--dense` options print evaluations on the current corpus without overwriting the original results. With CPU threads limited to four, mean time per question after the first was approximately 0.09 s without the reranker and 0.46 s with it. Full reranking of all 30 cards was slower and reduced recall, so we apply it to the shortlist only. The local run used Sentence Transformers 5.7.0, ChromaDB 1.5.9, PyTorch 2.16.0, Transformers 5.27.1, Hugging Face Hub 2.8.0, NumPy 2.4.6 and scikit-learn 1.9.1. Full generation with the local Qwen model is scheduled for step 9.

### Independent test of the frozen RAG V2

We received 20 additional questions from Anaëlle, prepared separately with AI assistance after the V2 optimization. They are stored in `data/tactical/test_questions.tsv`, with 16 answerable, two ambiguous and two out-of-corpus questions. Before running retrieval we checked the annotations. Anaëlle chose to include both T05 and T12 as relevant for H02, because both an advancing full-back and a wide winger can provide width when the attackers occupy the centre. We froze the test annotations and recorded their SHA-256 before evaluation. All 20 annotations and 30 cards retain their provisional status. We did not change the RAG algorithm, model revisions, corpus, search vocabulary, threshold or development questions from commit `29fcc07`.

| Metric | Development (38 questions) | Independent test (20 questions) |
| --- | ---: | ---: |
| Answerable questions | 30 | 16 |
| Recall@3 (raw and filtered) | 78.3% | 62.5% |
| Top-1 relevance (raw and filtered) | 56.7% | 62.5% |
| Out-of-corpus rejected | 4/5 | 1/2 |
| Ambiguous rejected | 0/3 | 0/2 |
| Mean retrieval after first question (CPU, 4 threads) | 0.46 s | 0.46 s |

We recovered the expected passage for ten of the sixteen answerable questions. In every successful case it was the first result. H02 has two expected passages and neither was retrieved. The macro Recall@3 is 62.5%; ten of seventeen expected passages were recovered in total. The threshold removed none of the relevant shortlisted passages. The first retrieval took 5.39 s, including the initial cross-encoder load; E5 and the index were loaded before timing. Mean retrieval time across all 20 questions was 0.70 s.

| Question | Expected | Accepted passages | Error analysis |
| --- | --- | --- | --- |
| H01 | T03 | T15, T02, T06 | Retrieval miss. The task is centre-back cover behind a teammate who steps out. T02 describes build-up and the other cards address different roles. |
| H02 | T05, T12 | T29, T19, T21 | Retrieval miss for both annotated roles. Switching play (T29) is a useful possible tactic, while the requested role can be supported by either T05 or T12. |
| H04 | T07 | T19, T30, T14 | Retrieval miss. The 3-5-2 card gives partial formation context, but T07 explains the wing-back's attacking and defensive responsibilities. |
| H08 | T12 | T02, T01, T15 | Retrieval miss. None of the returned cards describes an isolated, wide dribbling winger. |
| H13 | T22 | T26, T15, T18 | Retrieval miss. The system confuses winning the ball high with other defensive and attacking actions. |
| H15 | T27 | T29, T25, T26 | Retrieval miss. Switching play can support an attack, whereas counter-pressing and retreat concern the defensive transition. T27 covers the requested attacking transition. |
| H17 | Ambiguous | T21, T14 | The request does not specify the tactical objective. These results cannot resolve the need for clarification. |
| H18 | Ambiguous | T06, T09, T01 | The player's position and team context are missing. A clarification is needed. |
| H19 | Out of corpus | T14, T01 | Coverage limitation and false acceptance: VAR rules are absent from our tactical cards. |
| H20 | Out of corpus | None | Correct abstention: current competition results are outside our corpus. |

The six answerable failures concern roles or principles already present in the corpus. The relevant cards were absent from the three shortlisted candidates, so the cross-encoder could not recover them. Our indicative target of approximately 80% Recall@3 was not reached on the new set. Top-1 relevance is slightly higher and latency remains comparable, but the sample is small and the annotations remain provisional. We freeze these test results. As a possible next experiment, we could rerank a moderately larger candidate pool before returning three results, using development questions and a distinct future test. Our previous development simulation of larger pools did not improve recall, so the correction requires evidence before adoption. The integrated dialogue must handle vague requests and questions about unavailable knowledge.

We reproduce the frozen test with the existing venv and the downloaded model weights:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\venv\Scripts\python.exe -X utf8 -m src.evaluate_tactical_rag --test
```

The detailed results and annotation fingerprint are available in `results/tactical_test_v2.json`. The development and earlier result files remain separate. Any future optimization motivated by these observations requires new independent questions for an unbiased final evaluation.

### Final shortlist comparison

We tested whether a larger candidate pool could recover the missing relevant cards without changing our corpus, embeddings, lexical score, cross-encoder or cosine threshold. All comparisons use the same 38 development questions and return at most three passages. The 20 questions from our first independent V2 test are now exposed. We inspected their initial hybrid ranks for error diagnosis and did not use them to select a configuration. Their original test results are preserved.

| Candidate pool | Final ranking | Recall@3 | Top-1 relevance | Out of corpus rejected | Ambiguous rejected | Mean warm CPU time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **3** | Cross-encoder (V2) | **78.3%** | **56.7%** | 4/5 | 0/3 | **0.32 s** |
| 5 | Cross-encoder | 71.7% | 56.7% | 4/5 | 0/3 | 0.56 s |
| 8 | Cross-encoder | 68.3% | 56.7% | 4/5 | 0/3 | 0.97 s |
| 5 | Equal-weight hybrid and cross-encoder fusion | 75.0% | 53.3% | 4/5 | 0/3 | 0.62 s |

Recall and Top-1 are identical before and after the threshold for each variant. We combined the two scores in the last trial by min-max scaling each within the five-candidate pool, then averaging them. This corresponds to a simple response to the observed reranking losses.

| Configuration | Eliminated by hybrid shortlist | Eliminated by reranking | Eliminated by threshold | Expected IDs returned |
| --- | ---: | ---: | ---: | ---: |
| 3 candidates | 7 | 0 | 0 | 25 |
| 5 candidates | 3 | 6 | 0 | 23 |
| 8 candidates | 2 | 8 | 0 | 22 |
| 5 candidates, score fusion | 3 | 5 | 0 | 24 |

These are counts of the 32 expected IDs, with multiple relevant cards possible for one query. Recall@3 is calculated as the mean per-question recall. The expected cards missed by the V2 development shortlist occur at hybrid ranks 4 (Q07), 5 (Q05, Q11, Q22), 7 (the second relevant card for Q19), 25 (Q27), and 26 (Q23). No expected card occupies ranks 9 or 10, so we did not run a ten-candidate variant. A prior development simulation of larger pools also showed no improvement. On the exposed 20-question set, seven expected cards were lost at hybrid ranks 4, 5, 6, 10, 24 or 26; none of the relevant shortlisted cards was removed by the threshold.

We retain the V2 three-candidate configuration. A wider pool brings additional relevant cards into the cross-encoder but also promotes competing passages. On development, none of the wider configurations recovers a new expected card in the final three compared with V2. They lower recall and increase latency. We consider the technical development of retrieval complete with these documented limitations. The historical independent Recall@3 remains 62.5%, below our indicative 80% target. Human review and dialogue-level clarification, scope handling and end-to-end evaluation are still required. If the retrieval configuration changes in the future, a new independent test is necessary.

Reproduce the shortlist comparison after downloading the models:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
.\venv\Scripts\python.exe -X utf8 -m src.evaluate_tactical_rag --shortlist
```

`results/tactical_shortlist_comparison.json` contains per-question scores, ranks, error stages, comparison timings and diagnosis of the exposed historical test. The V1, V2 development and first independent V2 test results remain in their original files.

## Project files

```text
ScoutBot/
  README.md
  AGENTS.md, PROJECT_CONTEXT.md, ROADMAP.md
  requirements.txt
  src/
    criteria_schema.py
    extraction_pilot.py
    extraction_training.py       frozen corpus loading and extraction scores
    recommender.py               filters, percentile ranking, similarity and comparison
    dialogue.py                  one dialogue turn from coach message to answer
    archetypes.py                GMM profiles by primary position group
    tactical_rag.py              local tactical card indexing and retrieval
    evaluate_tactical_rag.py     retrieval evaluation
    data/
      join_players.py
      generate_extraction_train.py
      generate_extraction_validation.py
      extraction_review_corrections.py
      check_extraction_dataset.py
  data/
    tactical/                    French tactical cards, search vocabulary and annotated coach questions
    raw/                         original CSV sources
    manual/                      confirmed identity matches
    processed/                   player catalogue and unresolved join cases
    training/extraction/
      seeds_extraction.jsonl, train_synthetic.jsonl, pilot_validation.jsonl
      incoming/                  source dialogues needed for provenance and reproduction
      full/                      frozen datasets, manifest and summary reports
        review/                  decisions, corrections and their original snapshots
  notebooks/01_pilote_qlora.ipynb
  notebooks/02_qlora_extraction.ipynb   final QLoRA training and test evaluation (Colab)
  notebooks/03_player_archetypes.ipynb  GMM exploration, selection, interpretation and PCA
  data/processed/archetypes.parquet     profile probabilities by player ID
  results/archetypes_pca.png            PCA of the six position groups
  results/pilot_20261215_173640/resultats.json
  models/                        local adapters, ignored by Git
  tests/                         schema, corpus, training, recommender and dialogue tests
```

The venv, local course references and tool-managed runtime files stay outside our source-code submission. We keep the coordination files during development and prepare the final submission folder at the planned end-of-project review.

## Player data and contract

We join EA SPORTS FC 25 scouting attributes with the local Transfermarkt data. The processed catalogue contains 804 matched players and 68 columns, covering 804 of the 806 selected players. Insigne and Laba remain in to_review.csv. The four raw CSV files and confirmed manual matches are retained for reproduction. Detailed source dates and join decisions remain in PROJECT_CONTEXT.md.

We use primary Position, EA FC Team and market_value_ref_eur, the last valuation available by 27 September 2024. The newer market value is supplementary dated information. Missing values stay missing. EA FC ratings are scouting assessments, not measured match statistics, and market values are estimates rather than guaranteed transfer prices.

Our five-field contract in src/criteria_schema.py is authoritative:

| Field | Meaning |
| --- | --- |
| intent | recommend, similar, compare, refine, tactical_advice or out_of_scope |
| filters | Strict supported conditions such as position, age, budget, foot, club and league |
| preferences | Attributes, preferred foot, PlayStyles and tactical context |
| players | Spoken player references, later resolved to catalogue player_id values |
| clarify | A missing or ambiguous supported field |

Pydantic v2 rejects wrong types and unknown fields. During refinement, an omitted field is retained, a value replaces it and explicit null removes it. We check contradictions after merging. Unknown or ambiguous names need clarification; we never choose an identity arbitrarily. Tactical roles are context only, without an implemented ranking benefit. The recommender and dialogue loop are implemented. Integration of the GMM into tactical explanations is planned.

## Player archetypes

We fit Gaussian Mixture Models independently on six primary position families in `players.parquet`. We standardize position-specific EA FC ratings relative to OVR within five groups. For wide attackers, we standardize three contrasts between crossing and finishing, defensive support and finishing, and pace and dribbling. This targeted optimization improved the stability of the two wide profiles during repeated subsampling. We compare one to five Gaussian components with tied, diagonal and full covariance structures using BIC, convergence and a minimum of ten assigned players per component. The eight retained profiles include two central midfield profiles and two wide attacker profiles. The other four position families each have a general profile. The wide group includes 93 attack-oriented players and 44 defensive-support players. The [notebook](notebooks/03_player_archetypes.ipynb) explains our choices and observed results, and our [PCA figure](results/archetypes_pca.png) shows the assignments.

To regenerate the probability table and figure from the catalogue, run the following command at the repository root with the project venv.

```powershell
.\venv\Scripts\python.exe -B -X utf8 -m src.archetypes
```

We store one row per player and possible component in `data/processed/archetypes.parquet`, with `player_id`, `position_group`, `cluster` (within the group), `archetype`, `probability` and `is_primary`. We can retrieve the distribution directly from a recommendation result using its `player_id`. The published reference configuration remains reproducible with `fit_groups(players, use_wide_contrasts=False)`.

```python
from src.archetypes import load_archetypes, get_archetypes

profiles = load_archetypes()
player_id = recommended.iloc[0]["player_id"]
player_profiles = get_archetypes(player_id, profiles)
```

The `recommended` table is the result of `recommend_players`. We interpret the probabilities as posterior membership within the fitted model. A probability of one in a single-component group reflects the model structure. The profiles are descriptive, based on scouting assessments, and do not establish tactical roles or player quality. Future integration can use the labels and probability distribution for explanations. If the catalogue or features change, we review the retained components and their names before regenerating the output.

## Frozen extraction dataset v1.0

We count annotated coach turns rather than conversations. Each JSONL line contains a complete dialogue with id, family_id, split, source and turns. Each turn stores the original or explicitly corrected coach wording and its target JSON. Only the current target is supervised; previous targets and supplied clarification replies form the context. We preserve omitted fields and explicit nulls. The pilot checks loss masking on the JSON completion and end token.

| Intent | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| recommend | 600 | 60 | 75 |
| similar | 350 | 40 | 50 |
| compare | 300 | 40 | 50 |
| refine | 450 | 60 | 65 |
| tactical_advice | 150 | 20 | 30 |
| out_of_scope | 150 | 20 | 30 |
| Total | 2,000 | 240 | 300 |

The test contains 40 human and 260 synthetic targets. We keep test_human.jsonl and test_synthetic.jsonl separately and also retain test.jsonl. We report the two scores separately and do not use test examples for training generation or tuning. Families and their paraphrases stay in one partition.

The five datasets and their hashes are pinned by full/dataset_manifest.json. The final approver is Anaëlle Pollart. The initial review was collectively completed by Anaëlle and Grégoire. We reviewed stratified samples of 10% of synthetic train and 20% of synthetic validation and test, plus complex and corrected cases. The final 133 revised rows were personally approved by Anaëlle. The 436 versioned decisions are in full/review/decisions.jsonl, whose checksum is also pinned. We do not claim that all 2,540 rows were individually read. Batch acceptance is recorded in the manifest even when inherited per-row metadata still says pending individual review.

The generator scripts refuse to overwrite this frozen version. A future revision needs an explicitly agreed new version preserving v1.0. The checker verifies data without regenerating it. We retain three original snapshots under review/history because the correction tests replay the recorded patches against them. Old rendered review tables and redundant intermediate reports are no longer needed: decisions, corrections, snapshots and final reports preserve the evidence.

## Generation, provenance and limits

Training preserves 68 existing targets and validation preserves 13. The original source dialogues in incoming/ and the pilot files are still used by the generators and tests. The two generation JSON reports record the seeds, source hashes and method. Corrections are applied from separate partition-specific patch files.

We used two explicitly authorised Codex contexts without conversation history: one could read only training examples, the other only validation examples, plus the shared schema and catalogue. Neither received test examples. Their files were separated by instructions in a shared workspace, not by an OS sandbox. The exact Codex model identity is unknown. The agents wrote separate French wording banks, with 280 training and 126 validation roots, combined by seeded Python sampling. These are parameterised formulations, not thousands of independent free-form human requests.

Anaëlle supplied additional ChatGPT dialogues and synthetic test requests from separate conversations, reporting GPT-6.2. That model identity is user-reported. The human test requests were written by Anaëlle and Grégoire without AI wording assistance or reuse of training variants. Annotation and pre-review assistance are declared separately. The original intake attachment checksum is de263652bd7a3bd119be4e51bc4c0e81b6b481ad8936ff4be796e8a0e15e6bc2. The supplied synthetic test wording is preserved in incoming/test_synthetic_received.jsonl; its explicit revisions are logged in full/test_corrections.jsonl. Collective and final review evidence, including unchanged-context checks, is grouped in review/human_feedback_summary.json.

We preserve realistic catalogue values without guaranteeing a nonempty shortlist. We retained valid cross-position comparisons and unusual preferences as extraction tasks. Repeated short messages and parameterised wording remain limits. About 55.45% of training and 60.42% of validation targets belong to multi-turn dialogues. A lexical duplicate threshold cannot prove semantic independence. We have not measured final model quality yet.

## First QLoRA trial

Our technical notebook is notebooks/01_pilote_qlora.ipynb. The real exported results are in results/pilot_20261215_173640/resultats.json. We used Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, NF4 4-bit quantization with FP16 computation, LoRA rank 8 and alpha 16 on q_proj/v_proj. The Colab run used a Tesla T4, 50 training pairs, three validation targets, one epoch, batch size 1, gradient accumulation 4 and learning rate 0.0001.

The run completed 13 optimizer steps in 45.3939 seconds. Average training loss was 0.812792; final validation loss was 1.374118. All 112 adapter tensors changed during training and matched exactly after saving and reloading. The saved adapter contains 1,089,536 parameters. We verified completion-only loss masking on every pair. The displayed last training loss, 1.188500, differs from the epoch average. Validation token accuracy, 0.701154, measures predictions with the correct preceding tokens and is not complete extraction accuracy.

| Metric on three validation targets | Before | After | Reloaded |
| --- | ---: | ---: | ---: |
| Schema-valid response | 1/3 | 1/3 | 1/3 |
| Correct intent with valid schema | 1/3 | 1/3 | 1/3 |
| Exact target JSON | 0/3 | 0/3 | 0/3 |

All responses remained identical. We validated the technical training/save/reload chain, with no demonstrated extraction improvement. This small validation covers only recommend/refine and uses annotated previous turns. Colab versions and predictions are preserved in resultats.json. The notebook code matched commit 7934f5f93472bd63e9b292a61605a649e13956f1. Our original executed notebook and adapter archive remain outside Git with Anaëlle. Their SHA-256 values are c8b7122876c3d9b2a558720b82c40a67dddb6feebcdeefbcf5d5b174d684e293 and 9a6e9d0855aa8aca773ae7928e9aa0b276d273e9ce04b1602da41512245c7b75 respectively. We do not publish model weights in this repository.

## Handoff

Step 4 is complete. Step 5 is in progress: our final training notebook is ready and its Colab run has started; we will record the real scores when it ends. The recommendation engine and the dialogue loop are implemented and tested with handwritten criteria. The pilot remains a technical trial; its explanatory Markdown needs the planned simple-English review before final submission. The detailed status, the decisions to confirm and the next steps are kept in PROJECT_CONTEXT.md, section 14.

We keep the official guidelines and course notebooks locally as references. The academic AI-generation protocol was confirmed by Anaëlle. We document assistance openly and keep provenance rather than claiming exclusive manual authorship.
