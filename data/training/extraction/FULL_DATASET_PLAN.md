# Full extraction dataset proposal

Status: step 4 accepted and dataset frozen at version 1.0. We have 2,000 training targets, 240 validation targets and 300 test targets, including 40 human and 260 synthetic targets. Anaëlle Pollart confirms the complete collective initial review and personally approves the revised version. The manifest and versioned decisions are in full/. No fine-tuning has started.

## Scope and counts

We train our model to extract the coach's request into the existing five-field contract. We keep `intent`, `filters`, `preferences`, `players` and `clarify`. Player references remain names with an optional club in the target JSON; our catalogue code resolves them to `player_id` later. We do not add fields to the contract for dataset generation.

We count one annotated turn as one target. A conversation may provide several targets, all in the same family and split. These are approved volume objectives, including the 50 approved training targets and three pilot validation targets already available. Incoming candidate records do not become approved data until their required checks and human decisions pass.

| Intent | Training | Validation | Independent test |
| --- | ---: | ---: | ---: |
| recommend | 600 | 60 | 75 |
| similar | 350 | 40 | 50 |
| compare | 300 | 40 | 50 |
| refine | 450 | 60 | 65 |
| tactical_advice | 150 | 20 | 30 |
| out_of_scope | 150 | 20 | 30 |
| Total | 2,000 | 240 | 300 |

We give more space to recruitment and refinement because they combine the most fields. Every split covers all six intents. We treat these counts as planning targets and report the final counts. We never split a conversation to fill a quota. Initial turns needed by refinements count towards their own intents too.

Our existing corpus has six training families, two validation families and no final test. We need 1,950 additional training targets, 237 additional validation targets and all 300 test targets if we keep every existing target. We keep the pilot files and their results unchanged.

## Families before generation

We assign the root scenario to one split before writing variants. A family includes its original request, paraphrases, changes of names or numbers derived from it, and all later dialogue turns. Changing a player, budget or age does not create an independent family. We record parent links so that shared ancestry cannot cross splits.

We monitor family counts and keep the original goals of 80 training families and 40 validation families as diversity indicators, rather than asking the binôme to write that many roots manually. Generated roots can provide new situations. We investigate any training family exceeding 30 targets and adjust its sampling before release. Our test has separate human and synthetic roots. We do not impose the earlier minimum of 100 test families. A family represents a distinct situation and dialogue goal, rather than a position or an intent alone. Different families may use the same players or criteria.

We retain the pilot validation families in validation. We have already inspected their outputs, so they cannot become final-test material. We reserve the test families and their descendants from the start.

## Hybrid generation

We include the existing dialogues and request 18 additional reviewed dialogues prepared with ChatGPT assistance: 12 for training and six for validation, detailed below. We preserve their actual assisted or synthetic origin. These are shared contributions that either member may supply. We no longer require 8–10 original training dialogues from each member. We also create new scenario specifications with simple Python loops, conditions and pandas sampling. We use a fixed seed, record the catalogue checksum and use only values supported by the schema and catalogue.

Each specification records the intent, expressed constraints, preferences, dialogue actions and expected JSON. Python selects realistic club/league pairs and known player references without inventing facts. We use `Team`, the primary `Position`, `Preferred foot` and `market_value_ref_eur`. A missing market value stays missing. Some valid requests deliberately have no matching candidates; they still have a valid extraction target.

We ask the generative model to write natural French coach messages from these specifications. It may change wording, word order and tone, but must preserve the expressed meaning. It must not invent a preferred foot, age, club or budget. We request several genuinely different formulations per scenario, rather than thousands of substitutions in a few fixed sentences. We record the actual model and version when generation happens; we do not claim a model identity in advance.

Anaëlle authorised full automatic preparation without repeated small approval stages. We prepared the full candidate batches, corrected the source generators after assisted pre-review and now collect one consolidated stratified human review with all flagged cases. Counts refer to accepted targets, so rejected drafts do not fill the quota. Batch acceptance requires complete automatic checks, review of the selected sample and resolution of every flagged case. We do not require individual human review of every synthetic target.

Python can reproduce scenario sampling and checks. Generated wording is not guaranteed to be identical on rerun. We therefore retain the actual prompts, model identity, settings, raw responses and accepted texts. We do not need a new paid service or dependency to approve this plan. The generation tool and its availability will be recorded before use.

## Coverage beyond paraphrases

We track these dimensions across families and splits instead of relying on the overall intent counts alone:

- All 12 primary positions, goalkeepers included, and both feet. We check position coverage on recruitment turns, where a position makes sense.
- Young, middle and older ages from the catalogue; minimum-only, maximum-only and interval requests; equal bounds; explicit budget units and decimal millions. Our extraction schema accepts positive ages and non-negative integer euro budgets. We do not mistake the catalogue age range of 17–40 for a schema limit.
- Low, medium and high budgets, missing budgets, and valid filters with no candidates. We use realistic examples without guaranteeing that an estimated market value is a transfer price.
- Major and smaller leagues, several clubs per league where available, common and less frequent player references. We avoid repeatedly using only PSG, Rodri and Vitinha.
- Strict foot requirements versus preferred foot, attribute preferences, play styles and their `+` variants, tactical roles as context only. We avoid implying that tactical roles already affect ranking.
- Short messages, full sentences, different word orders, polite and direct requests, common football terms and small realistic spelling variations. We only use aliases our current resolution code supports, or annotate a clarification.
- Roughly 55–65% of targets inside conversations with two to four turns. We cover replacements, explicit null deletions, omitted fields, new searches, off-topic interruptions, incomplete comparisons and clarification follow-ups.

We use contrastive examples within the same family: “at least” versus “at most”, a hard requirement versus a preference, and a removed budget versus a budget never mentioned. Their similar wording must not cross splits. These cases address our pilot errors directly.

Every target includes an intent and contains only the JSON object. No Markdown fences, commentary or invented field values are part of the target. Optional missing criteria do not automatically require clarification. Ambiguity and contradictions use the existing clarification rules. We do not teach invalid JSON as an answer to an invalid request.

## Test subsets and human contributions

We keep 300 test targets, with 40 genuinely human targets and 260 synthetic targets. We report their scores separately, including each denominator. We may also show an overall score, but it does not replace the two separate results. Forty human targets provide a limited estimate, especially per intent.

| Intent | Provisional core human candidates | Conditional synthetic complement | Total test |
| --- | ---: | ---: | ---: |
| recommend | 13 | 62 | 75 |
| similar | 4 | 46 | 50 |
| compare | 4 | 46 | 50 |
| refine | 2 | 63 | 65 |
| tactical_advice | 12 | 18 | 30 |
| out_of_scope | 5 | 25 | 30 |
| Total | 40 | 260 | 300 |

We originally requested about 20 human targets per member. Anaëlle has now supplied 65 messages, so we first assess those rather than asking for another set. We propose 40 core targets, 19 robustness cases, four turns requiring missing context, one ambiguous intent and one near-duplicate. The core-selection principle and genuine independent human authorship are confirmed. The human selection is now finalised and the table gives the required synthetic complement. We group dependent turns into full conversations; a first turn can be scored separately when later turns lack real context. All original messages stay reserved for test, including records not yet eligible for the primary 300-target evaluation.

We write these 40 requests ourselves, without asking ChatGPT or another model to draft or paraphrase them. We use new situations outside existing families and reserve them before reading generated corpus variants. Assisted annotation and automated validation are allowed and recorded. A generated request remains synthetic even after human review. We review all 40 human annotations, preferably with the other member checking them.

For the 260 synthetic test targets, we create reserved scenario roots and a separate wording prompt in a separate generation session that receives no training or validation seed texts, templates, generated examples or final test human requests. The session gets only the contract, permitted catalogue values and its own test specifications. We vary the scenario construction and wording instructions, including free descriptions of coaching situations rather than the training prompt's direct criterion-to-request rewriting. We record prompts and actual generator identity. A different seed, temperature or session alone does not establish independence; we also check family ancestry and wording overlap. Reusing the same underlying generator remains a limitation that we report.

We freeze both test subsets with checksums after annotation and checks, before model selection. We never use their requests, labels or model failures to generate training variants, select checkpoints or tune prompts. Only training and validation can guide tuning. We check leakage offline without sending test text to the training generator. When a family overlaps, we exclude training descendants. Corrections to genuine test annotation errors require a dated reason and a new dataset version.

## Additional seed dialogues we need now

We requested 18 new dialogues, with 28 coach turns in total. The 12 training dialogues are received with 18 proposed annotations in `incoming/train_extra_candidates.jsonl`, pending human review. The six validation dialogues are now received in `incoming/validation_candidates.jsonl`; the replacements have been checked, with seven targets compatible and three targets blocked by the absent Ligue 2. These are root scenarios, not paraphrases of the existing eight manual dialogues. The counts below are specific to this collection step, not the final intent quotas. We count initial recruitment turns within refinement dialogues too.

| ID | Split | Expected turn intents | Scenario coverage |
| --- | --- | --- | --- |
| train-extra-01 | train | recommend | Goalkeeper, budget and goalkeeper preferences |
| train-extra-02 | train | recommend | Full-back, strict foot versus an attribute preference |
| train-extra-03 | train | recommend | Midfielder, minimum and maximum age, league |
| train-extra-04 | train | recommend | Winger or striker, low budget, optional criteria omitted |
| train-extra-05 | train | similar | A known player other than the pilot references, with a club |
| train-extra-06 | train | similar → similar | Ambiguous or unknown reference, visible clarification, then a resolvable reference |
| train-extra-07 | train | compare | Two distinct known players |
| train-extra-08 | train | compare → compare | One player, request for the second, then a complete comparison |
| train-extra-09 | train | recommend → refine → refine | Replace one criterion, then explicitly remove another; preserve omitted fields |
| train-extra-10 | train | recommend → refine → refine | Contradictory age update, clarification, then an explicit correction |
| train-extra-11 | train | tactical_advice | A purely tactical question without a recruitment request |
| train-extra-12 | train | out_of_scope | A clear unrelated request |
| val-extra-01 | validation | recommend | A new club/league and a preference in a different recruitment situation |
| val-extra-02 | validation | similar → similar | Missing reference, clarification, then a known player |
| val-extra-03 | validation | compare → compare | A different incomplete comparison and its completion |
| val-extra-04 | validation | recommend → refine → refine | A new search, criterion replacement, then explicit deletion |
| val-extra-05 | validation | tactical_advice | A different tactical situation |
| val-extra-06 | validation | out_of_scope | A different unrelated subject |

We expect 18 training targets and 10 validation targets from these dialogues. We retain all 50 existing training targets and three validation targets, subject to unchanged checks. After acceptance, this would give 68 training and 13 validation targets, leaving 1,932 and 227 to create. We do not count incoming examples until they have actually been received and checked.

We accept plain text grouped by dialogue, so the binôme does not need to prepare JSONL manually. Each dialogue includes ID, intended split, origin of the wording, known ChatGPT model name if available, generation date, reviewer and review scope. Each turn contains the exact coach text, optional proposed target JSON and a visible assistant clarification if needed for the next turn. The assistant clarification is context, not another target. We annotate missing targets with assistance and validate them locally. Unknown provenance fields remain unknown rather than being invented. Human approval of wording alone does not imply approval of an annotation not yet supplied.

We receive training and validation dialogues as separate batches and keep validation roots out of training wording prompts. The 40 human test targets are supplied separately and never used as seeds. A short set of generation prompts or an exported ChatGPT prompt is enough to document assisted provenance; private unrelated chat content is not needed.

## Format, files and provenance

We keep the existing JSONL dialogue format and store the complete corpus in a separate `full/` directory under `data/training/extraction/`. Proposed files are `train.jsonl`, `validation.jsonl`, `test_human.jsonl`, `test_synthetic.jsonl`, `scenarios.jsonl`, `generation_records.jsonl` and a small coverage report. They do not exist yet. The pilot reader deliberately rejects test rows and requires manual parents for synthetic variants; we leave it unchanged and implement separate full-corpus checks after approval.

We retain the existing source and review fields. A synthetic dialogue records its root scenario, parent, actual wording generator, date and generation record ID. The generation record stores the prompt and settings, links to raw output, and catalogue and schema versions. A Python-generated scenario is identified as generated, never labelled as a manual example to satisfy the pilot reader. Human-authored roots and generated roots have distinct provenance, while family ancestry follows both.

Generated targets start as pending. We store automatic check results separately from human review, including whether the target was individually reviewed, selected in a batch sample or not individually reviewed. We retain the batch ID, sample IDs, real reviewer, decision, date and corrections. A batch can be accepted without falsely claiming that every row was human-reviewed. We never set the existing per-row human approval flag automatically because Pydantic or a batch sample passed. The full-corpus export will use an explicit batch-acceptance rule and block pending samples or unresolved flags. The future full-corpus validator will explicitly support the new root provenance without changing the model-facing contract or falsely claiming that the current pilot reader already supports it.

## Quality checks and release

We apply these checks before accepting data:

1. We parse every JSONL row and validate every target with strict Pydantic. We reject unknown fields, wrong types and unsupported values. We preserve omitted fields and explicit nulls through serialization.
2. We resolve catalogue labels and player references, keeping expected ambiguity as a clarification. We check homonyms, unknown players, duplicate references and compatible club/league labels.
3. We replay each conversation with the current update rules. We check contradictions after merging, a refinement without active search, preserved state after an off-topic turn and incomplete comparisons. For a claimed contradiction, we also test the proposed change independently of its `clarify` annotation, as we did for the pilot age example. We verify that each clarification has a real cause rather than accepting it because the field is present. We preserve the last valid search when clarification is needed. We do not silently relax strict filters.
4. We verify unique IDs, family ancestry, partition separation and identical normalized dialogue prefixes. We flag similar wording across splits with the existing RapidFuzz package and review suspicious cases. Shared words alone do not prove leakage, and a similarity threshold cannot guarantee independence.
5. We report intent counts, families, turn lengths, positions, age and budget ranges, leagues, references, preferences, clarifications and deletions. We also inspect repeated phrasing after masking names and numbers, so parameter substitutions cannot hide repetitive templates.
6. We review a reproducible stratified sample of 10% of synthetic training targets, 20% of synthetic validation targets and 20% of synthetic test targets, rounded up per intent and batch when needed. We cover intents, single and multi-turn contexts, fields and wording types across batches. We also review every complex or flagged case, including ambiguous references and contradictions, and all 40 human test targets. We check meaning and naturalness as well as schema validity. If a reviewed target has a meaning error, we hold its batch, correct or regenerate the affected scenario group and expand review to that group. We release it only after the new checks and review pass. We report how many rows were individually reviewed and which batches were accepted through sampling. Sampling cannot guarantee that all unreviewed wording is semantically correct.
7. We run focused regression tests for the full-corpus checks and the existing unit suite. We then export targets from accepted batches or individually approved human records only, save data and generation checksums, and publish actual counts and unresolved limitations.

The Ligue 1 replacement is applied. Our next checkpoint is the real consolidated human review of the prepared corpus. The final Giroud preference is Stamina, val-extra-02 has confirmed independent origin, and the 40 human test targets are saved separately. The 260 synthetic test targets are now received and annotated; corrections are documented in full/test_corrections.jsonl. Human test provenance and independence are already confirmed. We retain the exact 65 test messages and proposed labels in `incoming/test_candidates.jsonl`. No final human test count is claimed before confirmation. The generation scripts and complete checker are implemented. The compact review tables contain 206 training, 51 validation and 76 synthetic-test targets, including the required samples and extra flagged cases. We apply automatic checks to 100% of rows. A validated full dataset requires completed human contributions, resolved flags and accepted samples; fine-tuning is a separate later decision.
