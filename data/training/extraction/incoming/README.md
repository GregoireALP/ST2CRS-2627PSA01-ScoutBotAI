# Received dialogues and proposed annotations

Current status: the Ligue 1 correction is applied, all seed dialogues are incorporated into the full candidates, and the synthetic test receipt and its revisions are recorded. The current datasets and compact review tables are documented in ../full/README.md. Earlier intake decisions below are retained for traceability. The new review is not complete.

We received 12 additional training dialogues and three series of test requests from Anaëlle on 15 December 2026. We keep this intake separate from the approved pilot and future full-corpus exports. We have not approved or generated a complete dataset.

## Files and status

| File | Content |
| --- | --- |
| `train_extra_candidates.jsonl` | 12 ChatGPT-origin dialogues, 18 proposed targets, pending human review |
| `test_candidates.jsonl` | 54 reserved test dialogues, 65 original coach messages and proposed assessments |
| `source_manifest.json` | Receipt counts and checksum of the supplied source |
| `audit.json` | Automatic checks, provisional counts, duplication flags and unchanged pilot checksums |

We preserve the coach messages, including their spelling and punctuation. Each turn stores a checksum of its original message. Source and assessment fields describe the dataset record; they are outside the five-field model target. We record GPT-6.2 as the training generator reported by Anaëlle, without claiming independent verification. Anaëlle confirms that she and Grégoire wrote the test series. We record their joint reported authorship without attributing individual messages to either member. Anaëlle also confirms no AI wording assistance and no reuse of training examples or their variants. We record this declaration separately from the AI-assisted annotations.

The intake records preserve their receipt status; the selected human test is now finalised separately in `../full/test_human.jsonl`. Training and validation candidates remain outside the approved corpus pending their release checks. A `target` of null at the turn-record level means that we cannot yet propose a complete target for that turn. It is not a JSON answer taught to the model. This differs from an explicit null inside a refinement filter, which removes a criterion.

## Training annotation choices to confirm

All 18 proposed training targets pass strict Pydantic and dialogue checks. Fifteen turns pass the catalogue checks directly and three correctly require clarification.

| Dialogue | Main annotation decision |
| --- | --- |
| train-extra-01 | GK, budget at most 17,999,999 euros, GK Reflexes and GK Positioning |
| train-extra-02 | LB, strict Left foot, Stamina and Standing Tackle preferences |
| train-extra-03 | CM, Bundesliga, ages 27 through 32; no invented numeric experience threshold |
| train-extra-04 | LW, 4,000,000 euros, Acceleration as the proposed meaning of explosive |
| train-extra-05 | Federico Valverde at Real Madrid, budget at most 44,999,999 euros |
| train-extra-06 | Mendes needs a clarification; the follow-up resolves Nuno Mendes at Paris SG |
| train-extra-07 | Rodrygo and Rafael Leão resolve to distinct players |
| train-extra-08 | Joshua Kimmich is retained when Nicolò Barella completes the comparison |
| train-extra-09 | Ball Control and Dribbling for technical quality; update only the budget, then remove max_age |
| train-extra-10 | The 29–34 search conflicts with max_age 26; clarify min_age, then remove min_age and explicitly set max_age 26 |
| train-extra-11 | tactical_advice only; the original question remains available as text |
| train-extra-12 | out_of_scope only |

Our integer-euro schema expresses a strict “less than 18 million” as 17,999,999, and similarly for 45 million. This preserves the open bound rather than silently making it inclusive. Anaëlle accepted the strict bounds, Acceleration for explosive quality, Ball Control and Dribbling for technical quality, and the Mendes clarification. Other semantic choices and the complete proposed annotations still await approval before inclusion.

Only Nuno Mendes contains Mendes in our current catalogue. The first turn gives an incomplete name that the exact resolver does not recognise; it is not evidence of several catalogue homonyms. All six fully named training players resolve locally; Mendes alone is the unresolved short reference. We also independently tested the age contradiction after removing its `clarify` field. It raises a validation error, preserves the last valid search, and the explicit correction produces max_age 26 without min_age.

## Test assessment

We counted 25 messages in series 1, 20 in series 2 and 20 in series 3. We preserve six multi-turn conversations and their ordering. The complete intake contains 54 conversations and 65 messages.

| Proposed category | Turns | Current use |
| --- | ---: | --- |
| Core extraction candidate | 40 | Potential primary test target, pending meaning and human-origin review |
| Robustness | 19 | A supported projection or an unresolved target with unsupported requirements documented |
| Context required | 4 | Needs genuine missing intermediate information before full evaluation |
| Ambiguous intent | 1 | Needs human adjudication |
| Near-duplicate | 1 | Original wording retained, proposed exclusion from the primary count |

Human authorship and independence are confirmed by Anaëlle for all 65 raw messages, and she accepts the principle of the 40-target core selection. Anaëlle has now confirmed Stamina for Giroud. The 40 selected targets are saved in `../full/test_human.jsonl` with their checksum recorded in audit.json. We propose reserving the other 25 messages for review or robustness analysis without counting them automatically towards the 300 scored primary targets. They remain test-only and cannot become training seeds. If decisions change eligibility, we recompute the complement rather than forcing the counts.

| Intent | Provisional core candidates | Synthetic complement if all are accepted | Final quota |
| --- | ---: | ---: | ---: |
| recommend | 13 | 62 | 75 |
| similar | 4 | 46 | 50 |
| compare | 4 | 46 | 50 |
| refine | 2 | 63 | 65 |
| tactical_advice | 12 | 18 | 30 |
| out_of_scope | 5 | 25 | 30 |
| Total | 40 | 260 | 300 |

The human selection is now finalised at 40 targets. The required synthetic complement is 260 targets with the counts above. We do not assume that all 65 messages are usable independent human targets and subtract 65 automatically.

### Cases requiring a decision

- `test-s1-08` could ask for a new left-side defender or tactical advice. Anaëlle requests retaining both interpretations. We record both possible intents outside the model target and leave the target unresolved; no single-intent exact-match target is forced.
- `test-s1-20:2` and `:3` refer to ranked recommendations and then ask an underspecified follow-up. Those recommendations are not supplied. We do not invent players or responses. Its first recruitment turn remains independently annotatable.
- `test-s3-04:2` and `:3` follow an unresolved generic midfield request. The source supplies no clarification that establishes the position or a valid active search. We retain supported projections but do not claim that the current state rules can replay them. Its first turn can be evaluated as a clarification request.
- `test-s3-13:2` excludes the five major leagues. The schema only has one positive league filter. We leave the target unresolved and retain the request as robustness material; we do not invent a list or another field.
- `test-s3-11` names Ederson. Ederson at Manchester City and Éderson at Bergamo Calcio normalise to the same name. The current resolver does not use position to select between them. The proposed JSON preserves Ederson without inventing a club; catalogue validation asks for a player clarification.
- `test-s1-04` uses Gabriel Magalhães, whose catalogue label is Gabriel. The proposed comparison uses William Saliba and Gabriel. Tactical comparison context remains in the original message, as with other player comparisons; we do not create comparison-axis fields.
- `test-s3-17` asks for a very young, inexpensive Haaland-like player. The target is valid even though the catalogue has zero players satisfying its age and budget limits. We do not relax these filters.

Robustness annotations explicitly list missing support for historical league experience, loans, free transfers, contract expiry, height, resale or growth potential, continent selection, approximate preferred ages, relative prices or ages and leadership. We never convert these into invented numeric thresholds or current-league filters. A supported projection is not a faithful full encoding of those requests. We exclude these turns from the primary exact-JSON score while their evaluation policy is pending. Measured match statistics are also distinct from EA FC scouting ratings.

### Duplication and independence

We found no identical normalised messages within the test or against the published pilot. With RapidFuzz ratio at least 75, the only flagged internal pair is the two lasagne requests for six people (`test-s1-07:1` and `test-s3-20:1`, ratio 91.94). We propose counting it once and linking the records to one family, while retaining both original messages. The duplicate link remains a review proposal.

No cross-pilot lexical pair passes this threshold. This does not prove independence. We also flag related right-back, Vitinha and target-forward scenarios for human provenance and family review. Test wording was visible during this intake audit, so it must not be used as wording-generation context for future training. Future training generation needs a fresh context containing only authorised training roots, the contract and catalogue specifications. We do not feed this intake, its review examples or test texts to that generator. We have changed no training prompt, hyperparameter, architecture or approved training data in response to these tests.

## Checks and next checkpoint

We ran `venv\Scripts\python.exe -X utf8 -m unittest discover -s tests`. All 37 tests passed, including seven new intake checks. These cover the 18 training proposals, 61 proposed test JSON objects, four deliberately unresolved test targets, catalogue outcomes, dialogue replay, the independent age-contradiction check, preserved text checksums, test-reader exclusion and unchanged pilot files. Structural checks do not establish that the wording and annotation have the same meaning.

We need only a supported league choice for val-extra-04 to finish this validation seed collection. Human provenance, Giroud and the independent origin of val-extra-02 are resolved. We have fixed the 260 synthetic-test quota, to be generated in a separate context without the human examples.

Our coherent stopping point is this checked, pending intake. We have not generated the full corpus, changed the pilot or started training. The JSON annotations and this review were prepared with AI assistance, which is recorded separately from the reported source of each coach message.

## Final annotation decisions

Anaëlle approved the remaining attribute mappings and confirmed Stamina for the Giroud request. This supersedes both provisional Acceleration and PAC interpretations, while preserving the original coach text. The 40 primary human targets are finalised as 38 conversations in `../full/test_human.jsonl`. Ambiguous and unsupported raw requests remain reserved for robustness. No prompt or hyperparameter is changed from these decisions.

## Earlier validation replacement checkpoint

The blocked league discussed below has since been replaced by Ligue 1 on explicit user approval; see the full corpus report for current status.

We received the four replacement dialogues and archived the initial six-dialogue receipt unchanged in `validation_candidates_initial.jsonl`. The current `validation_candidates.jsonl` contains six dialogues and ten structurally valid proposed targets.

| Dialogue | Current annotation and check |
| --- | --- |
| val-extra-01 | recommend, FC Barcelona, LALIGA EA SPORTS, Ball Control and Dribbling, clarify filters.position; supplied clarification retained; club and league exist |
| val-extra-02 | similar with clarify players, then Vitinha at Paris SG; independent generation without training examples confirmed by Anaëlle; catalogue and dialogue pass |
| val-extra-03 | compare Saliba alone, then Saliba and Koundé; catalogue and dialogue pass |
| val-extra-04 | recommend CB, Ligue 2, max_age 23, budget 3,000,000 euros, Left foot; refine max_age 26; refine foot null; valid structure but blocked because Ligue 2 is absent |
| val-extra-05 | tactical_advice about defensive corners; compatible |
| val-extra-06 | out_of_scope about a houseplant; compatible |

Five dialogues with seven targets pass the catalogue and dialogue checks. We leave all three val-extra-04 targets outside validation exports: the first search fails league resolution, so later refinements cannot operate on a validated active search. This differs from a supported league returning no candidates. We propose changing only the league to an available championship, for example Ligue 1, while retaining age, budget, position, foot and dialogue actions. We do not change the received wording without that decision.

We found no shared family ID, identical prefix or lexical pair with RapidFuzz ratio at least 75 against the existing training, validation and reserved test records. This does not prove semantic independence, but the declared separate creation of val-extra-02 without training examples supports keeping its family in validation. A player appearing in both partitions is allowed when the scenarios have independent ancestry.

All 40 tests pass, including original-text preservation, the final human-test checksum, Stamina, the replacement annotations and the expected rejection of Ligue 2. Once the league is corrected, we can continue the approved automatic preparation and sampled review without another general strategy-approval stage. We still require a separate agreement before fine-tuning.
