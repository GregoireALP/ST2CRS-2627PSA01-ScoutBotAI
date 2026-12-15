# ScoutBot — Project Context

Ce fichier constitue la mémoire commune du projet ScoutBot.

Il doit être consulté avant chaque tâche et mis à jour après chaque développement, conformément aux règles définies dans `AGENTS.md`.

## 1. Projet et contraintes académiques

ScoutBot est le projet d'Anaëlle Pollart et Grégoire pour le module Chatbots & Recommender Systems de l'EFREI. Le rendu est fixé au **4 janvier 2027 à 23 h 59**. Le PDF officiel de Soumaya Sabry exige un vrai dialogue, un sujet propre au groupe, une contribution personnelle et une innovation au-delà de ce qui a été explicitement traité en cours. Les concepts externes utilisés doivent être référencés. L'IA peut aider à apprendre et améliorer le travail. Le plagiat, dont la réalisation du projet par l'IA à la place du binôme, vaut 0 au module. Un projet sans contribution ou innovation reçoit 6/20.

Le rendu comprend le code commenté, les slides en PPT ou PDF et un rapport de 4 à 6 pages qui explique le système, sa réalisation, ses résultats et l'emplacement des fonctionnalités dans le code. Le rapport comprend une section **Future Work** réaliste sur un mois. La soutenance dure 10 minutes, avec une démo en direct obligatoire, puis 5 minutes de questions. Le PDF officiel donne 70 % de la note finale au projet, avec 35 points de pourcentage pour l'oral évalué par la professeure, 15 par les pairs et 20 pour le rapport. Chaque étudiant évalue au moins cinq autres groupes.

## 2. Périmètre et innovations prévues

ScoutBot doit comprendre la demande d'un coach, demander une précision si nécessaire, recommander ou comparer des joueurs, permettre un affinage multi-tours et expliquer ses choix avec des attributs de la base et des sources tactiques. Le périmètre initial couvre les joueurs masculins d'EA FC 25 avec `OVR >= 78`. Les innovations envisagées sont l'extraction spécialisée de critères par QLoRA, la recommandation multicritère expliquée avec percentiles par poste et archétypes, et un RAG tactique avec corpus sourcé et recherche évaluée. La similarité de joueurs repose sur leurs attributs. Le filtrage collaboratif reste une option qui dépend de signaux d'interaction exploitables.

## 3. Architecture prévue

Message du coach → critères JSON ou relance → validation Pydantic → filtres et classement sur `players.parquet` → passages tactiques issus de ChromaDB → réponse avec chiffres et sources → interface Streamlit et radars. Un premier bout-en-bout avec réponse par gabarit est prévu le 20 décembre, suivi du RAG et de la mémoire multi-tours. Le LLM final tournera localement, sans API externe d'IA générative. Les chiffres proviendront des données structurées.

## 4. Fichiers et arborescence

| Emplacement | Rôle observé |
| --- | --- |
| `AGENTS.md`, `PROJECT_CONTEXT.md` | Règles communes et mémoire du projet |
| `TASK_jointure.md`, `src/data/join_players.py` | Spécification initiale et implémentation de la jointure |
| `src/criteria_schema.py`, `tests/test_criteria_schema.py` | Contrat de critères Pydantic, contrôles du catalogue, fonctions d’affinage et tests unitaires |
| `data/training/extraction/README.md`, `data/training/extraction/seeds_extraction.jsonl` | Protocole d’annotation et premiers dialogues écrits par Anaëlle |
| `data/manual/manual_matches.csv` | Quatre correspondances validées, par nom et club EA FC puis identifiant Transfermarkt |
| `data/raw/` | Quatre CSV sources versionnés |
| `data/processed/players.parquet`, `data/processed/to_review.csv` | Export joint et liste de cas à examiner, versionnés |
| `.python-version`, `requirements.txt` | Python 3.11.9 et dépendances de la jointure |
| `references/`, `venv/` | Références pédagogiques et environnement d'Anaëlle, ignorés par Git |

## 5. Données et jointure

| CSV | Lignes hors en-tête | Colonnes | Champs principaux |
| --- | ---: | ---: | --- |
| `male_players.csv` | 16 161 | 58 | `Name`, `OVR`, `Position`, `Age`, `Team`, `Height`, `Nation`, `Preferred foot`, attributs techniques |
| `players.csv` | 50 149 | 26 | `player_id`, `name`, `date_of_birth`, `last_season`, `current_club_id`, `foot`, `market_value_in_eur` |
| `player_valuations.csv` | 656 301 | 6 | `player_id`, `date`, `market_value_in_eur`, club à la date de valorisation |
| `clubs.csv` | 796 | 17 | `club_id`, `name`, `domestic_competition_id` |

Le fichier EA FC provient du jeu de données publié par nyagami sur Kaggle. Les trois autres proviennent de `transfermarkt-datasets` (dcaribou), dont le dépôt affiche CC0 1.0. Les notes EA FC sont des évaluations de scouting utilisées dans un jeu vidéo. Les valeurs marchandes sont des estimations. La date de référence du code est le 27 septembre 2024. Les dates relevées dans `player_valuations.csv` vont du 20 janvier 2000 au 12 juin 2026. La date de récupération exacte, la licence du CSV EA FC et les conditions applicables à la redistribution des snapshots restent à confirmer. [Source EA FC 25](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats) · [Source Transfermarkt](https://github.com/dcaribou/transfermarkt-datasets)

Le code normalise les noms, conserve les joueurs Transfermarkt récemment actifs (`last_season >= 2023`) avec date de naissance et compare des candidats à ± 1 an d'âge à la date de référence. Il essaie un nom exact, puis une similarité RapidFuzz avec bonus de taille, club et nationalité. Il prévoit des corrections manuelles par CSV et renvoie les collisions vers la revue selon la priorité des corrections manuelles. `merge_asof` sélectionne la dernière valeur connue au plus tard à la date de référence. La colonne `market_value_latest_eur` provient du snapshot plus récent.

Le Parquet final vérifié le 15 décembre comporte **804 lignes et 68 colonnes**. Il conserve 56 champs EA FC, dont l’identifiant indirect `url`, `Name`, `Team`, `Position`, `Alternative positions`, `Age`, `OVR`, `Preferred foot` et les notes détaillées. Il ajoute `match_status` et `match_score` puis 10 champs de la jointure Transfermarkt (`player_id`, `date_of_birth`, `foot`, `height_in_cm`, `sub_position`, `contract_expiration_date`, `current_club_name`, `market_value_ref_eur`, `market_value_latest_eur`, `domestic_competition_id`). `to_review.csv` comporte 2 lignes et 20 colonnes. Les deux sorties couvrent ensemble les 806 couples EA FC `Name` / `Team` retenus.

## 6. Modèles et entraînement prévus

La V2 privilégie Qwen2.5-1.5B-Instruct pour le test QLoRA sur Colab T4, avec Llama 3.2 3B-Instruct en alternative. QLoRA prévoit une base quantifiée en 4 bits et l'entraînement d'adaptateurs de faible rang. Le corpus d'extraction part de 5 à 10 exemples écrits par membre et vise environ 2 000 exemples d'entraînement et 300 de test. Documenter la génération, valider le JSON, relire des échantillons, séparer les variantes d'un même exemple entre partitions et conserver un test indépendant. Le corpus tactique vise une trentaine de fiches sourcées et relues, indexées par embeddings multilingues et métadonnées. GMM par poste et PCA/UMAP sont prévus pour les archétypes. Le fine-tuning de la rédaction reste optionnel selon le calendrier.

### Préparation du corpus d’extraction

Le [guide du dataset](data/training/extraction/README.md) fixe le format de travail. Le fichier `seeds_extraction.jsonl` contient un dialogue par ligne en UTF-8. Chaque tour contient la demande `user`, la cible `target` conforme à `CriteriaRequest` et, si nécessaire, la relance à garder dans le contexte `reply`. `family_id` unit un scénario et ses variantes. `split` est attribué au niveau de la famille avant génération ou découpage par tour. `source` documente l’auteur du texte, l’assistance à l’annotation et la validation humaine. Les cibles en attente restent exclues d’un futur export d’entraînement.

Pour l’essai QLoRA, la proposition est de dériver un couple `prompt` / `completion` par tour. La complétion contient le JSON actuel. L’historique, les relances déjà affichées et la demande actuelle forment le contexte d’entrée. Le TP3 masque les jetons du contexte pour calculer la perte sur la réponse. Le TP4 sert de référence pour le transfert depuis un modèle préentraîné et l’évaluation sur des données séparées. La projection TRL et le gabarit Qwen restent à mettre en œuvre et à vérifier dans le notebook. [Format TRL](https://huggingface.co/docs/trl/dataset_formats) · [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

Les variantes synthétiques seront proposées uniquement à partir de familles d’entraînement après confirmation du protocole académique. Un jeu de test indépendant sera réservé à l’évaluation, avec des formulations rédigées sans accès aux exemples de génération. Le guide précise les métadonnées, les contrôles de doublons et les vérifications humaines. La V2 rapporte que la procédure de génération est autorisée. Garder la trace de la confirmation du sujet, du fine-tuning proposé et du détail des usages d’IA autorisés et à déclarer.

## 7. Contrats d'interface

Le contrat de recrutement est validé par Anaëlle et implémenté dans `src/criteria_schema.py`. Il couvre les intentions, les critères exprimés ou absents, les demandes de précision et les modifications lors d’un affinage. La V2 prévoit `recommend(criteria)` et `retrieve(query)`. Le Parquet porte les attributs EA FC, `player_id`, `match_status`, `match_score` et les champs Transfermarkt. `market_value_ref_eur` est la valeur de référence du futur filtre de budget, avec une date limite de valorisation au 27 septembre 2024. `Team` est le club de référence EA FC 25. `market_value_latest_eur` complète la fiche avec la dernière valeur connue du snapshot Transfermarkt local. Les valeurs manquantes restent manquantes.

### Proposition du 15 décembre 2026, validée par Anaëlle

Le LLM extrait un objet JSON à partir du message du coach. Le dialogue valide sa structure, résout les noms de joueurs et applique les modifications à l’état de recherche. Le moteur reçoit les filtres et préférences résolus, avec les `player_id` obtenus de la base pour une comparaison ou une recherche de similarité. La chaîne de validation et l’état de session restent à implémenter après accord sur le contrat.

| Champ JSON | Type et présence | Utilité et valeurs autorisées |
| --- | --- | --- |
| `intent` | Chaîne obligatoire | `recommend` pour démarrer une recherche, `similar` pour chercher des profils proches, `compare` pour comparer deux joueurs, `refine` pour modifier la recherche active, `out_of_scope` pour une demande étrangère au recrutement ou à la tactique. `tactical_advice` est proposé pour diriger une demande purement tactique vers le futur module concerné à partir du message original. |
| `filters` | Objet facultatif | Contraintes strictes combinées par ET. Autorisé avec `recommend`, `similar` et `refine`. |
| `preferences` | Objet facultatif | Critères de classement. Autorisé avec `recommend`, `similar` et `refine`. |
| `players` | Liste facultative contenant un ou deux objets | Une référence pour `similar`, deux joueurs différents pour `compare`. Une liste partielle reste acceptable au stade de l’extraction pour permettre une relance. Avec `refine`, un seul objet peut remplacer la référence d’une recherche de similarité. `players: null` est proposé pour retirer cette référence et reprendre une recommandation avec les autres critères conservés. |
| `players[].name` | Chaîne non vide, obligatoire dans chaque objet | Nom ou alias prononcé par le coach. Le dialogue doit le résoudre dans `Name` avant d’utiliser `player_id`. Le LLM ne fournit pas d’identifiant numérique. |
| `players[].club` | Chaîne facultative | Indice pour lever une ambiguïté. Résolu dans `Team` ou dans une liste d’alias vérifiés. Ce champ ne filtre pas les joueurs recommandés. |
| `clarify` | Chaîne facultative à valeurs fermées | Champ explicitement demandé mais indéterminé, par exemple `filters.max_age` pour « plus jeune ». Valeurs possibles proposées. Un des chemins `filters.*` ou `preferences.*` listés ci-dessous, ou `players`. Une relance déterminable depuis l’intention, comme le deuxième joueur manquant d’une comparaison, peut être calculée sans ce champ. |

| Champ dans `filters` ou `preferences` | Type et présence | Source et règle proposée |
| --- | --- | --- |
| `filters.position` | Chaîne facultative | Poste principal `Position`. Codes `GK`, `CB`, `LB`, `RB`, `CDM`, `CM`, `CAM`, `LM`, `RM`, `LW`, `RW`, `ST`. La V1 utilise le poste principal pour rester cohérente avec l’analyse par poste. `Alternative positions` confirme les mêmes codes hors `GK` et 324 valeurs sont manquantes. |
| `filters.min_age`, `filters.max_age` | Entiers stricts positifs, facultatifs, en années | Bornes inclusives sur `Age`. Le snapshot va de 17 à 40 ans. Une borne hors de cette plage peut produire un résultat vide. Les deux bornes renseignées doivent être ordonnées. |
| `filters.max_budget_eur` | Entier strict facultatif, supérieur ou égal à zéro, en euros | Plafond inclusif sur `market_value_ref_eur`. Normaliser les montants explicites comme « 30 M€ » à l’extraction. Quand un plafond est actif, la proposition est d’exclure une valeur inconnue du résultat strict, car le respect du plafond ne peut pas être vérifié. Une valeur inconnue n’intervient pas en l’absence de plafond. Une demande de joueur libre ne correspond pas à un budget de zéro. |
| `filters.foot` | Chaîne facultative | Pied obligatoire, `Left` ou `Right`, comparé à `Preferred foot`. La même source EA FC sert pour toutes les lignes. Le champ Transfermarkt `foot` reste informatif et inclut `both`, dont on ne peut pas déduire une préférence EA FC. |
| `filters.league`, `filters.club` | Chaînes non vides, facultatives | Libellés canoniques tirés respectivement de `League` et `Team`. Normalisation d’alias avant le filtre, par exemple « Ligue 1 » → `Ligue 1 McDonald's` ou « PSG » → `Paris SG`. La forme canonique se vérifie dans le catalogue local. |
| `preferences.foot` | Chaîne facultative | Pied souhaité, `Left` ou `Right`, pour une demande comme « de préférence gaucher ». Peut influencer le classement. `filters.foot` exprime le même critère quand le coach l’impose. |
| `preferences.attributes` | Liste facultative de chaînes distinctes | Noms canoniques des 40 notes EA FC listées ci-dessous. « Rapide » peut se traduire par `PAC`, « bon en passes courtes » par `Short Passing`. Les valeurs utilisées pour classer proviendront du Parquet. |
| `preferences.play_styles` | Liste facultative de chaînes distinctes | Étiquettes EA FC présentes dans `play style`, séparées dans le CSV source par des virgules. Le catalogue contient 66 variantes pour 34 styles. Une demande sans `+` cible le style de base ou sa variante `+`. Un `+` explicite cible la variante améliorée si elle existe dans le catalogue. Une donnée absente ne permet pas de confirmer le style. |
| `preferences.tactical_role` | Chaîne non vide facultative | Rôle recherché, par exemple `sentinelle`. Conserver cette information pour le dialogue. Son effet sur le classement dépendra d’un mapping ou d’archétypes validés. Elle n’est pas appliquée comme filtre sur `sub_position`, qui contient des positions Transfermarkt. |

Tous les champs de `filters` et `preferences` peuvent être omis. Dans un tour `refine`, une valeur `null` fournie explicitement réinitialise le champ correspondant. Une liste fournie remplace la préférence précédente. Un champ omis préserve sa valeur. Le champ désigné par `clarify` reste omis tant que le coach ne l’a pas précisé. Une nouvelle recherche `recommend` ou `similar` initialise les critères à partir du nouveau message. Un affinement nécessite une recherche active. Le dialogue garde une demande incomplète comme brouillon pour intégrer une réponse courte à la relance, par exemple un seul nom pour compléter une comparaison. Une modification invalide préserve le dernier état valide. Une demande de comparaison ou hors sujet conserve l’état de la recherche. Les mises à jour utilisent les valeurs effectivement mentionnées, conformément à l’approche du TP3 pour le contexte multi-tours.

**Catalogues lus dans `players.parquet`**

- 804 lignes et 68 colonnes. `Age`, `Position`, `Preferred foot`, `Name`, `Team`, `League` et `player_id` sont renseignés sur tout l’export. `Preferred foot` contient 574 `Right` et 230 `Left`. Transfermarkt indique `both` pour 21 joueurs et diverge sur le pied de Rui Silva. Les cinq notes `GK ...` sont renseignées pour les 87 gardiens et manquantes pour les 717 joueurs de champ. Kaku est le seul joueur sans valorisation de référence. Deux lignes ont pour nom `Rodri`, l’une à Manchester City et l’autre au Real Betis. Une recherche portant sur « Rodri » seul appelle donc une relance.
- `League` contient 23 libellés, dont des compétitions. `1A Pro League`, `Bundesliga`, `CSL`, `Eredivisie`, `Hellas Liga`, `LALIGA EA SPORTS`, `Libertadores`, `Liga Hrvatska`, `Liga Portugal`, `Ligue 1 McDonald's`, `MLS`, `Magyar Liga`, `Premier League`, `Primera División`, `ROSHN Saudi League`, `Scottish Prem`, `Serie A Enilive`, `Serie BKT`, `Sudamericana`, `Trendyol Süper Lig`, `Ukrayina Liha`, `United Emirates League`, `Česká Liga`. `Team` contient 132 libellés. Les 132 couples observés `Team` / `League` permettent de vérifier une combinaison club et championnat sans recopier la liste des clubs dans le contrat. Les étiquettes EA FC sont distinctes des 24 codes de `domestic_competition_id` appartenant au snapshot Transfermarkt.
- Notes utilisables pour `attributes`. `PAC`, `SHO`, `PAS`, `DRI`, `DEF`, `PHY`, `Acceleration`, `Sprint Speed`, `Positioning`, `Finishing`, `Shot Power`, `Long Shots`, `Volleys`, `Penalties`, `Vision`, `Crossing`, `Free Kick Accuracy`, `Short Passing`, `Long Passing`, `Curve`, `Dribbling`, `Agility`, `Balance`, `Reactions`, `Ball Control`, `Composure`, `Interceptions`, `Heading Accuracy`, `Def Awareness`, `Standing Tackle`, `Sliding Tackle`, `Jumping`, `Stamina`, `Strength`, `Aggression`, `GK Diving`, `GK Handling`, `GK Kicking`, `GK Positioning`, `GK Reflexes`.
- Styles de base pour `play_styles`. `1v1 Close Down`, `Acrobatic`, `Aerial`, `Anticipate`, `Block`, `Bruiser`, `Chip Shot`, `Cross Claimer`, `Dead Ball`, `Deflector`, `Far Reach`, `Far Throw`, `Finesse Shot`, `First Touch`, `Flair`, `Footwork`, `Incisive Pass`, `Intercept`, `Jockey`, `Long Ball Pass`, `Long Throw`, `Pinged Pass`, `Power Header`, `Power Shot`, `Press Proven`, `Quick Step`, `Rapid`, `Relentless`, `Slide Tackle`, `Technical`, `Tiki Taka`, `Trickster`, `Trivela`, `Whipped Pass`. Une des 32 variantes `+` réellement observées peut aussi être demandée. `Cross Claimer+` et `Flair+` sont absents du catalogue local.

**Exemples proposés**

« Un latéral droit de 25 ans maximum et à 30 M€ maximum, rapide et de préférence gaucher. »

```json
{"intent":"recommend","filters":{"position":"RB","max_age":25,"max_budget_eur":30000000},"preferences":{"attributes":["PAC"],"foot":"Left"}}
```

Les trois filtres stricts donnent cinq candidats dans le snapshot contrôlé. Tous ont le pied droit renseigné. La préférence pour le pied gauche ne rend donc aucun des cinq inéligible.

« Passe à 22 ans maximum et enlève la limite de budget. » Le poste, le pied souhaité et la vitesse restent en mémoire.

```json
{"intent":"refine","filters":{"max_age":22,"max_budget_eur":null}}
```

« Un joueur comme Rodri de Manchester City, avec un budget de 40 M€ maximum. »

```json
{"intent":"similar","players":[{"name":"Rodri","club":"Manchester City"}],"filters":{"max_budget_eur":40000000}}
```

« Compare Declan Rice et Rodri de Manchester City. » Si le coach ne donne que Rice, le dialogue demande le second nom avant de comparer.

```json
{"intent":"compare","players":[{"name":"Declan Rice"},{"name":"Rodri","club":"Manchester City"}]}
```

« Un milieu défensif en sentinelle, bon en passes longues, avec le PlayStyle Intercept. »

```json
{"intent":"recommend","filters":{"position":"CDM"},"preferences":{"tactical_role":"sentinelle","attributes":["Long Passing"],"play_styles":["Intercept"]}}
```

« Plus jeune. » Si aucun âge cible ne peut être déduit de manière univoque, demander l’âge maximal et conserver l’état précédent.

```json
{"intent":"refine","clarify":"filters.max_age"}
```

« Quel temps fera-t-il à Paris ? »

```json
{"intent":"out_of_scope"}
```

### Validation et tests prévus lors de la proposition

1. **Structure.** Déclarer les types et valeurs fermées dans des modèles Pydantic v2. `model_validate_json` lit le texte et vérifie la structure. Le mode strict et `extra="forbid"` refusent notamment un âge en texte, un booléen à la place du budget ou une clé inconnue. Un validateur de modèle vérifie les bornes, les champs autorisés par intention et le nombre maximal de joueurs. Les contraintes entre champs sont aussi à tester en Python, y compris si le JSON Schema généré les décrit seulement en partie. [Modèles Pydantic](https://pydantic.dev/docs/validation/latest/concepts/models/) · [Mode strict](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/) · [Validateurs](https://pydantic.dev/docs/validation/latest/concepts/validators/)
2. **Application au catalogue et à l’état.** Normaliser et résoudre clubs, championnats et joueurs dans la base. Demander une précision pour un alias inconnu, une référence ambiguë, deux noms résolus au même `player_id`, un couple club/championnat absent, un attribut spécifique gardien associé à un poste de champ ou deux pieds opposés demandés comme contrainte et préférence. Revalider `min_age <= max_age` sur les critères cumulés avant de mettre à jour l’état. `model_dump(exclude_unset=True)` conserve les valeurs `null` explicites en ignorant les clés non fournies. Le dialogue peut donc supprimer ou conserver le critère sans le deviner. [Sérialisation Pydantic](https://pydantic.dev/docs/validation/latest/concepts/serialization/)
3. **Relances.** Un budget ou un pied omis ne bloque pas une recherche exploitable. Une recommandation entièrement indéterminée appelle une question sur le besoin du coach. Une référence absente pour `similar`, un deuxième joueur absent pour `compare` ou un `refine` sans recherche active exigent une précision. Une demande valide qui donne zéro candidat est un résultat à expliquer au coach. Il peut ensuite décider quel critère assouplir. Le traitement d’un cas invalide ne modifie pas l’état précédent.
4. **Scénarios à couvrir.** Recommandation avec seul le poste, filtrage strict sans budget et avec plafond exact, pied préféré qui conserve les profils de l’autre pied, correction d’âge avec et sans contradiction après fusion, suppression `null` et champ omis, chaîne numérique et budget négatif, champ ou code de poste inconnu, club de Ligue 1 associé à un autre championnat, alias `Rodri` ambigu puis précisé, comparaison à un joueur puis deux joueurs distincts, équipe inconnue, doublon d’attribut, style existant avec `+` et variante `+` absente, notes de gardien avec poste de champ, aucun résultat valide, Kaku sans prix, et demande hors sujet sans perte d’état.

### Interface Python mise en œuvre le 15 décembre 2026

- `CriteriaRequest.model_validate_json(texte)` construit un objet à cinq champs. `StrictModel` centralise `strict=True` et `extra="forbid"` pour la requête, `Filters`, `Preferences` et `PlayerReference`. Les annotations `Literal`, `PositiveInt`, `NonNegativeInt` et `Annotated[..., Field(...)]` définissent les valeurs possibles, les bornes et les tailles de liste. Des validateurs de champ contrôlent les doublons. Des validateurs de modèle contrôlent les combinaisons par intention, les bornes, le pied et les attributs spécifiques aux gardiens. `CriteriaRequest.model_json_schema()` produit le schéma statique. [Documentation Pydantic v2](https://pydantic.dev/docs/validation/latest/concepts/validators/)
- `load_catalogue()` lit les cinq colonnes nécessaires à la résolution (`player_id`, `Name`, `Team`, `League`, `play style`). `validate_catalogue(requete, catalogue)` retourne la requête canonique et les identifiants résolus dans l’ordre demandé. Le module réutilise la normalisation de texte de la jointure. Il applique les alias énumérés dans le code, la désambiguïsation par `Team` et les contrôles du couple club/championnat et des PlayStyles. Une demande incomplète ou une référence incertaine remonte `ClarificationNeeded`, avec le champ à préciser. Les erreurs structurelles lèvent `ValidationError`. Une demande structurée et cohérente peut être acceptée même si elle ne donnera aucun résultat au futur moteur.
- `update_search(recherche_active, tour)` retourne un nouvel état candidat pour les nouveaux tours de recherche et les affinages. La fusion s’effectue champ par champ à partir de `model_dump(exclude_unset=True)`. Une liste fournie remplace la liste précédente, `null` supprime le champ et un champ omis reste inchangé. Le résultat est revalidé avant d’être retourné. Le futur dialogue doit vérifier le catalogue sur cet état avant de le retenir. `refine` sans état actif exige une clarification. Une comparaison, une question tactique ou un tour hors sujet conserve l’état de recherche. Une comparaison partielle peut rester en brouillon et être complétée par `add_comparison_player`. `tactical_query(requete, texte_original)` restitue le texte exact pour `tactical_advice`. Ces fonctions travaillent sur les données reçues, sans conserver d’état de session.
- Les listes fournies sont non vides. Les attributs répétés sont refusés. Un style et sa variante `+` sont traités comme une préférence répétée, ainsi que deux écritures du même style qui diffèrent par la casse. Le catalogue accepte un style de base si seul son `+` existe. Un `+` demandé explicitement doit exister. `matches_play_style` reconnaît les deux formes pour un style de base, et uniquement la variante exacte pour un `+` explicite. `tactical_role` reste un élément de contexte tant que son mapping n’est pas implémenté. Le choix des candidats, le filtrage sur les prix et le classement restent du ressort du futur moteur.

## 8. Avancement et répartition

Au début de l’implémentation du 15 décembre 2026, `main`, `origin/main` et GitHub pointent sur `5e2e38f`, qui publie la finalisation par Anaëlle de la jointure réalisée par Grégoire dans `1a94eea`. La base finale et le contrat sont validés par Anaëlle. Le contrat et ses fonctions de validation locales se trouvent en section 7. Le dialogue complet, l’extraction, le moteur de recommandation, le RAG, les archétypes et l’interface restent à faire.

Au début de la préparation du corpus, le contrat et les tests sont publiés à `376c04b`. Les premiers dialogues manuels ont été rédigés par Anaëlle, leur annotation est proposée avec assistance et contrôlée contre le schéma et le catalogue. Le corpus est en cours de rédaction et de revue. Les variantes synthétiques, le test indépendant et l’essai QLoRA restent à préparer.

La jointure automatique a été reproduite en mémoire et contrôlée le 15 décembre. Elle couvre 800 joueurs sur 806 (99,26 %). Après les quatre corrections validées par Anaëlle, la base couvre 804 joueurs (99,75 %) sans doublon d’identifiant. Les identifiants manuels sont contrôlés, les conventions de budget et de club sont validées, et Insigne et Laba restent dans `to_review.csv`.

Anaëlle a validé l'initialisation le 14 décembre 2026. Le 15 décembre, elle a confirmé que les deux membres reprennent successivement le travail et interviennent sur tous les modules selon leurs disponibilités. L'organisation n'attribue aucun module à un membre de façon permanente. La confirmation académique du sujet et du protocole IA reste à consigner.

## 9. Journal des modifications

### 14 décembre 2026 — Initialisation

- création du repository GitHub
- préparation des règles communes dans `AGENTS.md`
- création de `PROJECT_CONTEXT.md`

### 14 décembre 2026 à 13 h 18 — Anaëlle — Références locales

- `main`, `origin/main` et le dernier commit consulté sur GitHub correspondent à `85ddd60`. La version distante de ce fichier a été relue. `git pull --ff-only origin main` a rencontré un refus d'écriture sur `.git/FETCH_HEAD` dans l'environnement de travail. La comparaison avec GitHub a permis de confirmer que la copie locale disposait déjà du dernier commit connu.
- Copie des 17 fichiers fournis dans `references/`. Les empreintes SHA-256 concordent toutes avec les originaux. Une règle `/references/` a été ajoutée à `.gitignore` avec des exclusions pour les variantes de `.env`, les clés, les certificats privés et les fichiers temporaires. `git check-ignore -v` confirme l'exclusion des 17 fichiers, de `venv/` et de `.venv/`. `git ls-files -ci --exclude-standard` ne retourne aucun chemin déjà suivi correspondant aux règles.

### 14 décembre 2026 à 13 h 23 — Anaëlle — Analyse et environnement local

- Lecture des quatre pages de consignes officielles, des cinq pages de la V2, des trois supports de cours et des six sujets de TP. Analyse statique des cinq notebooks fournis et de la structure, du code et des annotations Rasa dans l'archive du TP2. Aucun notebook ni code d'archive n'a été exécuté. Les écarts documentaires figurent en section 10 et les notions transférables en section 15.
- Aucun `venv` ou `.venv` n'était présent et `py -0p` n'indiquait que Python 3.12. Le premier accès direct à NuGet a échoué depuis l'environnement restreint. Le téléchargement de la distribution CPython 3.11.9 sur NuGet a ensuite réussi. L'interpréteur portable a été placé dans `venv/.python` et utilisé avec `-m venv` pour créer `venv/`. `sys.executable`, `sys.prefix`, `sys.base_prefix`, la version et `python -m pip --version` ont confirmé le fonctionnement du venv et de pip 24.0. Les seules distributions détectées sont celles fournies à la création du venv (`pip`, `setuptools`).
- Vérification avec le Python du venv par lecture CSV, analyse AST du module et contrôle de la signature et de la taille du pied de fichier Parquet. Les six lignes de revue comprennent trois `review` et trois `not_found`. Le contrôle ciblé de formats usuels de secrets dans les sources suivies ne renvoie aucune correspondance. Les vérifications de Git et les détails de reproductibilité figurent ci-dessous.
- Aucune fonctionnalité développée pendant ce cadrage. La jointure existante et ses sorties restent disponibles pour la piste A. Les deux fichiers à intégrer ultérieurement sont `.gitignore` et `PROJECT_CONTEXT.md`. État de sauvegarde au 14 décembre 2026, local uniquement, sur la base de `85ddd60`.

### 14 décembre 2026 à 13 h 32 — Anaëlle — Validation de l’initialisation et publication manuelle

- Anaëlle a validé l’initialisation et confirmé qu’elle sélectionnera et publiera elle-même ses changements. `AGENTS.md` fixe désormais les actions permises à son assistant et le compte rendu attendu à la fin de chaque tâche. La décision porte sur les sessions d’Anaëlle. Les modalités propres à Grégoire restent à sa discrétion dans le respect des règles communes.
- Vérification de l’état Git. `HEAD`, `origin/main` et le dernier commit consulté sur GitHub correspondent à `85ddd60`. Les versions distantes d’`AGENTS.md` et de ce journal correspondent à leur base locale. L’index est vide de changements préparés. `.gitignore`, `AGENTS.md` et `PROJECT_CONTEXT.md` constituent les changements locaux à examiner pour la publication.
- Contrôles locaux. Les 17 références concordent encore avec les originaux par SHA-256. `git check-ignore` confirme l’exclusion de ces fichiers, de `venv/`, de `.venv/` et des exemples testés de fichiers de secrets, de caches et de fichiers temporaires. Aucun chemin déjà suivi ne correspond aux exclusions, et aucun fichier non suivi n’est visible hors exclusions. La recherche de noms sensibles et de motifs usuels de secrets dans les fichiers suivis n’a révélé aucun secret apparent. Un motif large de clé API a détecté un identifiant public de club, retrouvé tel quel dans l’URL publique de la même ligne. Le Python du venv est bien en version 3.11.9 et `pip check` ne signale aucun conflit parmi les packages installés.
- Diagnostic de `.git/FETCH_HEAD`. Le fichier est lisible, son attribut Windows lecture seule est désactivé et le compte qui exécute les commandes diffère du propriétaire. L’ouverture d’un accès en écriture au fichier existant, sans création ni écriture de contenu, est refusée (`UnauthorizedAccessException`, `0x80070005`). L’empreinte SHA-256 est restée identique. L’environnement de cette session autorise la lecture de `.git`. Ce test confirme le blocage dans cette session. Il ne permet pas de déduire les droits d’Anaëlle depuis son propre terminal. Aucun changement de droits ni de configuration n’a été effectué.

### 15 décembre 2026 à 13 h 12 — Anaëlle — Reprise du projet et travail par relais

- Anaëlle confirme l’organisation par relais documentée en section 10 et dans `AGENTS.md`. La dernière version publiée, `6515297`, contient l’initialisation. La jointure de Grégoire (`1a94eea`) et les exports sont identiques à ceux de la version examinée le 14 décembre. Les empreintes Git des deux documents locaux correspondent aux versions de `main` lues sur GitHub.
- La tâche reprise est l’audit de la jointure. Le contrôle réutilise la lecture des dimensions, des types et des jointures pandas du TP5. Les consignes académiques et les étapes 0 et 1 de la V2 ont été relues. La validation de la base doit précéder le contrat d’interface, conformément à l’ordre fixé par Anaëlle pour la reprise.

### 15 décembre 2026 à 13 h 20 — Anaëlle — Audit et reproduction de la jointure

- Vérification de l’interpréteur Python 3.11.9, puis installation des seules dépendances déclarées par `requirements.txt` dans `venv/`. Le résolveur n’a pas trouvé de distributions lors du premier accès depuis la session restreinte. L’installation depuis l’index public PyPI a abouti dans le venv. `pip check` passe. Les versions utilisées figurent en section 13.
- Audit avec `pandas.read_parquet` et `pyarrow.parquet.read_metadata`, vérification d’exhaustivité des clés `Name` / `Team`, recherche de doublons et fusion de contrôle avec les CSV bruts. Le recalcul indépendant des valorisations filtre par `date <= 2024-09-27`, trie par date et retient la dernière ligne par `player_id`. Le contrôle compare les âges, familles de postes, pieds, club et dates de valorisation. Les résultats détaillés, l’échantillon `fuzzy` de 20 lignes avec graine 42 et les propositions pour les six cas ouverts figurent en section 11.
- Rejeu en mémoire des fonctions `load_raw`, `prepare_fc`, `prepare_tm`, `candidate_pool`, `match_all`, `apply_manual`, `flag_duplicates`, `build_output` et `build_review`. `pandas.testing.assert_frame_equal` avec `check_dtype=False` confirme l’égalité de toutes les lignes et colonnes des deux sorties. Les empreintes SHA-256 des quatre CSV et des deux exports sont identiques avant et après le rejeu. Aucun `manual_matches.csv` n’existe dans la copie de travail.
- Un second rejeu d’audit utilise un seul worker RapidFuzz en mémoire. Les matrices de scores concordent avec celles du réglage habituel sur trois demandes et quatre fonctions de similarité. La comparaison complète des deux sorties passe également avec ce réglage local, sans changement du script.
- Test séparé dans un dossier temporaire. Une correction avec un `player_id` absent de `players.csv` reçoit le statut `manual` et passe dans `build_output` avec date de naissance et valorisation manquantes. La correction proposée consiste à contrôler l’existence de l’ID dans les données préparées avant d’appliquer la ligne manuelle. La jointure et les données attendent la revue commune avant toute correction. Les seules modifications à publier sont `AGENTS.md` et `PROJECT_CONTEXT.md`, sauvegardées localement sur la base de `6515297`.

### 15 décembre 2026 à 13 h 41 — Anaëlle — Validation des quatre corrections et sécurisation du CSV manuel

- Anaëlle valide l’audit et confirme les quatre rapprochements après une dernière vérification dans les deux CSV et auprès des clubs. `manual_matches.csv` contient les couples exacts de nom et club côté EA FC. Vini Jr. / Real Madrid → `371998`, André-Franck Zambo Anguissa / SSC Napoli → `354361`, Ezequiel Ávila / Real Betis → `167721`, Valentin Castellanos / Latium → `522784`. Les quatre ont un âge, une taille et une nationalité concordants dans les sources locales. Le libellé `Latium` est conservé dans le CSV manuel car la clé est celle du fichier EA FC. Insigne reste à examiner car sa fiche locale est périmée. Laba reste à examiner car son ID est absent des données locales.
- `load_manual_matches(fc, tm, path)` vérifie le CSV avant `match_all` et avant les exports. Une jointure à gauche sur le nom et le club compte les lignes EA FC retenues pour chaque clé. `pd.to_numeric` et `isin` contrôlent l’identifiant Transfermarkt par rapport à la table préparée qui nourrit l’export. `duplicated` contrôle l’unicité des joueurs EA FC et des identifiants Transfermarkt dans les corrections. Une `ValueError` regroupe le chemin du fichier, les rangs des entrées en cause et tous les motifs détectés. Un CSV absent ou avec en-tête seul signifie qu’il n’y a pas de correction. `apply_manual` applique ensuite les entrées validées et laisse `match_score` vide pour ces lignes. `flag_duplicates` conserve la priorité existante de la correction manuelle sur un appariement automatique concurrent, renvoyé en revue.
- Les tests locaux avec Python 3.11.9 couvrent 12 cas invalides et 4 contrôles valides. Les erreurs attendues sont obtenues pour les identifiants inconnus, vides, littéraux ou fractionnaires, les joueurs absents, l’équipe incorrecte, une clé EA FC ambiguë, les doublons des deux côtés et les CSV mal formés. Les contrôles valides couvrent l’absence du fichier, l’en-tête seul, le remplacement manuel et les quatre lignes réelles. Les tests utilisent des fichiers temporaires et les dépendances existantes du venv.
- Le test de `main()` avec un CSV invalide temporaire confirme que les trois motifs présents sont signalés ensemble. `match_all`, `build_output` et `build_review` ne sont pas appelées, et les deux fichiers de sortie de test restent identiques. `pip check` passe.

### 15 décembre 2026 à 13 h 44 — Anaëlle — Régénération et contrôle des exports finaux

- La première exécution de `python -m src.data.join_players` depuis le venv a écrit les deux sorties puis s’est interrompue en affichant `Beşiktaş` dans le résumé sur la sortie Windows encodée en CP1252. La relance `python -X utf8 -m src.data.join_players` s’est terminée normalement et a affiché 99,26 % d’appariement automatique, 99,75 % de couverture totale et zéro identifiant dupliqué. Les empreintes SHA-256 des quatre CSV bruts sont restées identiques.
- Vérification après exécution avec `pandas.read_parquet`, `pandas.read_csv` et des assertions sur les dimensions, les ID, les couples nom et club, les statuts et les valeurs manquantes. La comparaison exacte des 800 lignes automatiques et des deux lignes de revue conservées avec les copies prises avant régénération passe. Un tri par identifiant et date dans l’historique brut reproduit les deux colonnes de valeur et le cas manquant de Kaku. Les mesures détaillées figurent en section 11.
- Sauvegarde locale sur `6515297`. Les fichiers de cette tâche sont `src/data/join_players.py`, `data/manual/manual_matches.csv`, `data/processed/players.parquet`, `data/processed/to_review.csv` et `PROJECT_CONTEXT.md`. Le changement d’organisation par relais dans `AGENTS.md` est encore local depuis la tâche précédente. `criteria_schema.py` est l’étape suivante après validation de la base finale.

### 15 décembre 2026 à 14 h 11 — Anaëlle — Proposition de contrat d’interface

- Anaëlle valide la base finale. `git status`, `git log` et la lecture de GitHub confirment un arbre local propre avec `HEAD`, `origin/main` et `main` distant à `5e2e38f`. Aucun développement fonctionnel plus récent n’a été observé. La proposition de la section 7 réutilise le découpage intentions et entités des TP1 et TP2, le contexte du TP3 et la distinction entre attributs et score du TP5. La feuille de route et les consignes officielles ont été relues.
- Vérification en lecture seule avec le venv Python 3.11.9, `pandas.read_parquet`, `dtypes`, `value_counts`, `isna`, et découpage des colonnes à valeurs multiples. Relevés sur la base de 804 × 68, dont postes EA FC, pieds, libellés des clubs et compétitions, styles, notes de gardien et ambiguïté sur `Rodri`. Pydantic n’est pas installé dans ce venv. La documentation v2 de Pydantic a été consultée pour la validation stricte, la validation inter-champs et la distinction entre absence et `null`.
- Les sept exemples documentés ont été lus par `json.loads`. Les noms accompagnés de leur club quand nécessaire se résolvent chacun à une ligne. Pour l’exemple du latéral droit, une première assertion supposait retrouver les deux pieds dans les résultats. Le contrôle a établi que les cinq joueurs retenus par les contraintes sont droitiers. La préférence pour un gaucher illustre donc le maintien des cinq candidats. Il s’agit de contrôles des exemples et des données, avant les tests fonctionnels du contrat.
- Le livrable est une proposition documentaire locale. Les conventions budgétaire et de club restent celles déjà validées. Les choix de poste principal, de source du pied, de comportement avec budget inconnu, de rôle tactique et de mémoire sont soumis à la validation du contrat. Les tests fonctionnels du contrat sont listés pour l’étape d’implémentation.

### 15 décembre 2026 à 14 h 35 — Anaëlle — Implémentation du contrat et tests

- Anaëlle a validé le contrat proposé, les six intentions et le poste principal pour la V1. `src/criteria_schema.py` implémente les cinq champs, la validation stricte, la résolution des références dans le catalogue et les fonctions d’affinage sans état de session. La distinction entre un champ omis, une valeur et un `null`, les règles des listes et l’interface des fonctions sont documentées en section 7. Le texte tactique original est restitué exactement. Le rôle tactique reste disponible comme contexte pour la suite, sans classement implémenté.
- Installation limitée à `venv/` avec Python 3.11.9. La première commande de vérification du package a échoué sur une chaîne mal échappée sous PowerShell. La vérification corrigée a confirmé l’absence de Pydantic, puis l’index accessible dans la session restreinte n’a pas proposé de distribution. L’installation depuis l’index PyPI a abouti. `requirements.txt` déclare `pydantic>=2.12,<3`. Version testée 2.14.4, avec `pydantic-core` 2.50.5, `annotated-types` 0.8.0, `typing-extensions` 4.16.0 et `typing-inspection` 0.4.5 en dépendances transitives. `pip check` passe.
- `python -X utf8 -m unittest discover -s tests -v` passe les **19 tests** de `tests/test_criteria_schema.py`. Les cas invalides sont isolés par sous-tests. Le catalogue synthétique vérifie les alias, les homonymes, les doublons après résolution, les couples club/championnat et les PlayStyles. Les tests de fusion vérifient la conservation des champs omis, le remplacement, la suppression par `null`, la contradiction après fusion, la recherche neuve et la préservation de l’état lors d’un tour hors sujet, tactique ou de comparaison.
- Un contrôle supplémentaire utilise `load_catalogue()` sur les 804 lignes du Parquet et exécute les sept exemples de la section 7. Six tours sont traités, dont le tour hors sujet, et le tour « Plus jeune » produit la clarification attendue. Les deux `Rodri` sont proposés comme homonymes et les quatre alias validés lors de la jointure correspondent à leurs identifiants. Le code de recommandation et le dialogue complet restent à développer. La proposition initiale et le journal ont été préservés.
- Travail sauvegardé localement sur la base de `5e2e38f`. Le seul ajout aux dépendances de projet est Pydantic v2. Les fichiers à publier sont `src/criteria_schema.py`, `tests/test_criteria_schema.py`, `requirements.txt`, `AGENTS.md` et `PROJECT_CONTEXT.md`. Anaëlle publiera le commit avec un Summary et une Description dans GitHub Desktop.

### 15 décembre 2026 à 14 h 50 — Anaëlle — Format d’entraînement et premiers dialogues manuels

- Anaëlle valide l’implémentation du contrat. `HEAD`, `origin/main` et GitHub correspondent à `376c04b`, publié par Anaëlle. Aucun commit ultérieur de Grégoire n’est présent sur `main`. Les 19 tests existants passent dans le venv Python 3.11.9 avec Pydantic 2.14.4. Consultation du contrat implémenté, des tests, de la V2, des consignes officielles et des TP3 et TP4.
- Ajout du guide dans `data/training/extraction/README.md` et des premiers textes originaux d’Anaëlle dans `seeds_extraction.jsonl`. Les trois cibles initiales couvrent `recommend`, `similar` et `refine`. Les duels aériens de la première demande sont traduits en préférences de saut et de précision de la tête, complétées par les interceptions. Pour la seconde demande, le catalogue résout Vitinha de `Paris SG` à l’identifiant `487469`. La fusion supprime le plafond de 40 M€, ajoute l’âge maximal de 23 ans et conserve la référence.
- Contrôles effectués avec `CriteriaRequest.model_validate_json`, `validate_catalogue` et `update_search` depuis le venv. Le dialogue du guide sur les deux Rodri déclenche la précision attendue et le second tour résout le joueur du Betis. L’exercice du guide est exclu des partitions. Le premier lancement du contrôle des métadonnées sous PowerShell a converti le prénom accentué du code transmis sur l’entrée standard. Le passage du flux en UTF-8 a permis de confirmer le contrôle. Aucune dépendance ajoutée et aucun entraînement exécuté.

### 15 décembre 2026 à 14 h 53 — Anaëlle — Validation des six dialogues de départ

- Anaëlle a rédigé quatre dialogues supplémentaires et confirmé l’ensemble des annotations avec assistance. Les six lignes de `seeds_extraction.jsonl` comportent neuf cibles et couvrent les six intentions. La provenance du texte, l’assistance à l’annotation et la relecture par Anaëlle sont indiquées pour chaque dialogue. Les six familles sont destinées à l’entraînement. Les ensembles de validation et de test indépendant restent à constituer.
- La comparaison Dembélé/Saka conserve d’abord le nom d’Ousmane Dembélé et déclenche une relance pour le second joueur. Le tour suivant résout les ID `288230` et `433177`. La demande sur un bloc bas est annotée `tactical_advice` et celle sur un restaurant `out_of_scope`. Pour Rodri seul, le catalogue impose une clarification. Le deuxième tour résout l’ID `357565` à Manchester City. La relance est conservée dans `reply` comme contexte du dialogue, hors de la cible à apprendre.
- Les neuf cibles passent le schéma Pydantic. Sept demandes sont exploitables après les contrôles du catalogue et deux déclenchent la relance attendue. Le test sur Vitinha confirme la conservation du joueur de référence et le retrait effectif du plafond au tour suivant. Les 19 tests existants du contrat continuent de passer. Le lot 50 exemples, le test indépendant et le notebook Colab restent à préparer. Aucune génération synthétique n’a été lancée. Les fichiers de cette tâche sont sauvegardés localement sur la base de `376c04b`.

## 10. Décisions et écarts documentaires

- Le 15 décembre 2026, le binôme adopte le travail par relais avec accès à toutes les briques. La V2 envisageait une piste A pour les données et la recommandation, une piste B pour le LLM et l'interface, et des tâches communes. Cette répartition reste une référence historique du cadrage.
- Dans les sessions d’Anaëlle, lorsque des changements locaux sont prêts à publier, lui transmettre les champs **Summary** et **Description** du commit dans GitHub Desktop. Anaëlle prépare le commit et le push.
- Pour toute la durée du projet, Anaëlle effectue elle-même la sélection des fichiers, les commits et les pushes de son travail. Son assistant assure la consultation et les récupérations autorisées, les modifications et tests locaux, la documentation et la proposition de message de commit. Les règles de collaboration de Grégoire avec son assistant lui appartiennent.
- Le 15 décembre 2026, Anaëlle valide `market_value_ref_eur` comme référence du futur filtre de budget et `Team` comme club de référence EA FC 25. La valeur récente du snapshot Transfermarkt reste une information complémentaire. Les prix non renseignés restent à leur valeur manquante d’origine. Les écarts de sources sur le pied restent documentés en attente de la convention du contrat de recrutement.
- Le barème du PDF officiel prévaut sur la diapositive 3 du cours d'introduction, qui indique 30 % pour rapport et code, 30 % pour l'évaluation orale de la professeure et 10 % par les pairs.
- L'exécution locale et QLoRA sont des choix ScoutBot. Le PDF officiel exige une innovation et encadre l'assistance IA, sans imposer ces technologies ni confirmer précisément le protocole de génération des données et des fiches évoqué dans la V2. La validation spécifique du sujet et de ce protocole reste à consigner. La vidéo de secours est prévue par la V2 et la démonstration en direct reste obligatoire.
- Le RAG apparaît dans les slides d'introduction au titre de l'ancrage des réponses et dans le programme du cours d'IA agentique. L'innovation à défendre pour ScoutBot porte sur l'implémentation et l'évaluation d'un corpus tactique, son indexation par métadonnées et sa combinaison avec la recommandation explicable.
- La V2 résume la jointure par le nom, la date de naissance et le club. Le CSV EA FC contient l'âge et ne fournit pas la date de naissance. L'implémentation reconstruit donc l'âge Transfermarkt au jour de référence et utilise le club comme bonus. Le dépôt amont annonce une pause de la collecte. Le 6 juillet 2026 correspond à la dernière date des matchs, tandis que les valorisations s'arrêtent au 12 juin 2026, ce que confirme le CSV local. [État de la collecte Transfermarkt](https://github.com/dcaribou/transfermarkt-datasets#transfermarkt-datasets)

## 11. Contrôles et évaluation

- Contrôles réalisés au cadrage. Sommes SHA-256 identiques pour les 17 références. Règles d'exclusion Git actives pour les copies et le venv. 806 lignes du CSV EA FC avec `OVR >= 78`. Six cas dans le CSV de revue. Syntaxe de `join_players.py` vérifiée. Le Parquet présente les marqueurs attendus et un pied de fichier de 33 410 octets. La jointure n'a pas été réexécutée et le contenu du Parquet n'a pas été validé avec pyarrow.
- Évaluation prévue. Comparer extraction de base et fine-tuning sur validité JSON, précision par critère et relances correctes. Mesurer `recall@3` sur environ 30 requêtes tactiques annotées. Tester la pertinence des recommandations, la cohérence des clusters et le dialogue sur 20 à 50 demandes indépendantes prévues par la V2. `TASK_jointure.md` fixe une cible d'au moins 90 % d'appariements automatiques, zéro identifiant dupliqué dans l'export et la revue humaine de 20 correspondances fuzzy tirées avec une graine de 42.

### Audit de la jointure du 15 décembre 2026

| Statut | Joueurs | Part des 806 retenus |
| --- | ---: | ---: |
| `exact` | 747 | 92,68 % |
| `fuzzy` | 53 | 6,58 % |
| `manual` | 0 | 0 % |
| `review` | 3 | 0,37 % |
| `not_found` | 3 | 0,37 % |
| **Total apparié automatiquement** | **800** | **99,26 %** |

- Aucun doublon de ligne, de `player_id` ou d’URL EA FC et aucun `player_id` manquant. Les 800 lignes correspondent à leurs entrées EA FC sur les 56 champs conservés. Les champs Transfermarkt contrôlés concordent avec les CSV bruts, club et championnat compris lorsque disponibles. Le fichier `male_players.csv` permet de sélectionner le jeu de données masculin par sa provenance. Il ne contient pas de colonne `gender` ou `sex` pour valider cette propriété ligne par ligne.
- Âges EA FC de 17 à 40 ans. L’âge Transfermarkt recalculé au 27 septembre 2024 est identique pour 780 lignes et supérieur d’un an pour 20 lignes. Les 87 gardiens EA FC sont aussi gardiens selon Transfermarkt et possèdent tous leurs cinq notes de gardien. Les 713 joueurs de champ ont ces notes à vide. Un regroupement simple en quatre familles donne 98 écarts de classification, dont 63 `LM` ou `RM` classés en attaque par Transfermarkt. Les postes des deux sources répondent à des nomenclatures différentes. Pour Rui Silva (`234811`), `Preferred foot` vaut `Right` et `foot` vaut `left`. Pour 21 joueurs, Transfermarkt indique `both`. Les deux écarts de taille les plus élevés relevés sont de 8 cm pour Morgan Gibbs-White (`429014`) et Wilfried Singo (`648779`), tous deux appariés par leur nom exact.
- Valeurs manquantes hors notes de gardien. `Alternative positions` pour 323 joueurs, `play style` pour 48, fin de contrat pour 90, club et championnat Transfermarkt pour 7 et les deux valeurs marchandes pour un seul joueur, Kaku (`355817`). `Name`, `Position`, `Age`, `Team`, `OVR` et les deux champs de pied sont renseignés sur l’ensemble de l’export.
- Les 799 valorisations de référence vont de 400 000 à 180 000 000 €. Un calcul indépendant par tri des dates et dernière ligne par `player_id` avant ou au 27 septembre 2024 reproduit les 799 valeurs et l’absence pour Kaku. Les dates effectivement utilisées vont du 26 juin 2023 au 27 septembre 2024, avec un décalage médian de 116 jours. Les 799 valeurs les plus récentes observées vont de 100 000 à 200 000 000 € et concordent avec la dernière valeur dans l’historique local des joueurs retenus. Aucune valeur renseignée n’est nulle ou négative.
- Le club issu de la dernière valorisation avant la référence présente au moins 80 points de similarité de nom avec `Team` pour 524 des 799 clubs disponibles. Le club du snapshot donne 434 sur 793. Ce rapprochement textuel ne prouve ni l’identité ni un transfert. Par exemple, la valorisation historique comporte Fulham pour Palhinha et Heidenheim pour Beste. Leurs transferts respectifs à Bayern et Benfica en juillet 2024 précèdent le 27 septembre. [FC Bayern](https://fcbayern.com/de/news/2024/07/vertrag-bis-2028-fc-bayern-verpflichtet-joao-palhinha) · [SL Benfica](https://www.slbenfica.pt/en-us/agora/noticias/2024/07/11/futebol-benfica-jan-niklas-beste-reforco)
- Échantillon de 20 des 53 `fuzzy`, avec `sample(20, random_state=42)`. Comparaison du nom ou de l’alias, du poste, des deux clubs, du pays, de la taille et de l’âge. Les 20 ont le même âge et un écart de taille d’au plus 2 cm. Aucune erreur d’identité apparente. Exemples avec alias ou ordre différent des noms. Jan-Niklas Beste / Niklas Beste, Benjamin White / Ben White, Lee Kang In / Kang-in Lee et Kepa / Kepa Arrizabalaga. Les annonces de clubs éclairent notamment les changements de club de Beste, Palhinha et Kepa. Ce contrôle par sondage ne valide pas individuellement les 33 autres `fuzzy` ou chaque `exact`. [SC Freiburg](https://www.scfreiburg.com/en/latest/news/first-team/2024-25/niklas-beste-joins-sc-freiburg) · [Premier League](https://www.premierleague.com/es/news/4099061)

### Revue des six cas de l’audit

| Joueur EA FC | Statut | Identifiant Transfermarkt proposé | Vérification |
| --- | --- | ---: | --- |
| Vini Jr. | `review` | 371998 | Vinicius Junior. Âge, club, nationalité et taille concordent. Égalité à 105 avec Vini Souza, dont le club et le poste sont différents. [Real Madrid](https://www.realmadrid.com/en-US/football/first-team/players/vinicius-paixao-de-oliveira-junior/) |
| André-Franck Zambo Anguissa | `not_found` | 354361 | Frank Anguissa. Âge, taille, club et pays concordent. Score de nom 68,3, sous le seuil 70, et total 83,3, sous le seuil 90. [SSC Napoli](https://sscnapoli.it/en/stagione/rosa/andre-frank-anguissa) |
| Ezequiel Ávila | `review` | 167721 | Chimy Ávila. Le surnom et le nom de naissance sont confirmés par le Betis. Le bon candidat obtient 71,2 au total et reste hors du top 3 affiché. [Real Betis](https://www.realbetisbalompie.es/news/current_news/lsquo-chimy-rsquo-avila-nuevo-jugador-del-real-betis-29845) |
| Valentin Castellanos | `review` | 522784 | Taty Castellanos. Âge, poste, taille et pays concordent. Le passage de Lazio à West Ham explique l’écart de club entre les snapshots. Score total 87,8. [West Ham](https://www.whufc.com/en/teams/mens-team/valentin-castellanos?page=0&tab=news) |
| Lorenzo Insigne | `not_found` | 133964 | L’identité et Toronto sont corroborés. Le filtre écarte la fiche locale `last_season = 2021`, qui contient encore SSC Napoli dans `current_club_name`. La dernière valorisation locale, 8 M€, est datée du 22 août 2023 et porte sur Toronto. Valider le traitement de cette fiche périmée avant ajout. [Toronto FC](https://www.torontofc.ca/players/lorenzo-insigne/) |
| Kodjo Fo-Doh Laba | `not_found` | 425973 (externe) | L’identité est corroborée, mais l’ID est absent de `players.csv` et de `player_valuations.csv`. À conserver en revue ou à enrichir après décision sur une source additionnelle. [Al Ain](https://alainclub.ae/fc/al-ain-club-has-been-crowned-with-the-fans-attendance-award-and-laba-claims-the-golden-shoe-award-in-a-celebration-held-by-the-uae-pro-league/) · [Transfermarkt](https://www.transfermarkt.com/kodjo-laba/profil/spieler/425973) |

Anaëlle a confirmé les quatre premières correspondances. Les statuts ci-dessus sont ceux de l’audit initial. Insigne et Laba restent dans le CSV de revue avec le statut `not_found`.

### Contrôles de la base finale du 15 décembre 2026

- 804 joueurs sur 806 (99,75 %) sont appariés, dont 747 `exact`, 53 `fuzzy` et 4 `manual`. Les deux autres joueurs sont `not_found`. Les 800 lignes automatiques et les deux lignes de revue conservées sont identiques aux exports d’avant correction. Le Parquet ne contient aucun identifiant Transfermarkt manquant ou dupliqué. Les deux sorties couvrent exactement le périmètre des 806 joueurs EA FC retenus, sans recouvrement.
- 803 joueurs ont des valeurs strictement positives pour les deux colonnes de marché. Un second calcul depuis `player_valuations.csv` retrouve les valeurs des 803 joueurs et l’absence pour Kaku. Les dates des valorisations de référence vont du 26 juin 2023 au 27 septembre 2024, avec un décalage médian de 116 jours. Les dates des dernières valeurs connues des joueurs appariés vont du 26 juin 2023 au 5 juin 2026. Le 12 juin 2026 est la date maximale de l’historique brut complet. Ces valeurs sont des estimations datées.
- Le Parquet contient 324 valeurs manquantes pour les postes alternatifs, 48 pour `play style`, 91 pour la fin de contrat et 7 pour le club et le championnat Transfermarkt. Les 717 joueurs de champ ont les cinq notes de gardien à vide. Les quatre scores manuels sont volontairement manquants. Kaku reste le seul joueur apparié sans valeur de marché renseignée. Les 4 ajouts ont le même âge dans les deux sources à la date de référence, portant le total à 784 âges identiques et 20 écarts d’un an. La divergence gauche/droite pour Rui Silva et les 21 mentions Transfermarkt `both` subsistent.

## 12. Limites et risques

- Le seuil `OVR >= 78` limite les choix à petit budget. Le passage éventuel à 75 est une option de la V2. Tester les résultats avant de changer le périmètre. Mesurer et documenter les valeurs manquantes et l'écart temporel entre les attributs, clubs et valorisations.
- Le club de la dernière valorisation reflète la date de cette ligne. `current_club_name`, le championnat et la fin de contrat proviennent d’un snapshot distinct. Les conventions de budget et de club EA FC figurent dans les décisions du 15 décembre. La gestion d’un budget avec valeur inconnue et la convention du pied restent à décider à deux.
- Le score `fuzzy` est un classement de similarité de nom augmenté de trois bonus allant jusqu’à 5 points chacun. Il varie de 90 à 115 dans l’export et ne représente pas une probabilité. Trois appariements fuzzy entre joueurs coréens illustrent des libellés différents de nationalité (`Korea Republic` et `Korea, South`) qui privent ces candidats du bonus dans l’algorithme actuel. Les pistes de correction immédiate sont une table manuelle validée et un contrôle de l’ID avant export. Les seuils globaux restent des paramètres à réévaluer sur des cas annotés si le besoin se confirme.
- Les droits de redistribution et versions exactes des données déjà suivies restent à vérifier. Les 17 documents pédagogiques restent locaux et les chemins correspondant aux motifs d'exclusion sont absents de l'index Git.
- La disponibilité du GPU Colab et la qualité des données synthétiques restent à éprouver. La V2 prévoit un simple prompt si le deuxième fine-tuning retarde le projet et une version minimale des archétypes si nécessaire.

## 13. Installation et reproductibilité

Sous Windows sur le poste d'Anaëlle, `venv\Scripts\python.exe` exécute Python 3.11.9. Le runtime local provient de la distribution Windows x64 publiée sur NuGet et réside dans `venv/.python`. Sur un poste qui dispose déjà de Python 3.11.9, créer le venv avec `py -3.11 -m venv venv` après vérification de la version exacte, puis vérifier `sys.executable` depuis le venv. Installer `requirements.txt` dans le venv avant une exécution de la jointure. Le fichier liste `pandas`, `pyarrow`, `rapidfuzz`, `unidecode` sans versions épinglées. Le module importe aussi NumPy, installé normalement comme dépendance de pandas. La commande de jointure depuis la racine est `python -X utf8 -m src.data.join_players` avec le Python du venv. Le mode UTF-8 permet d’afficher les noms accentués sur une sortie Windows redirigée. La commande réécrit les deux exports traités. Le projet se limite actuellement à cette brique et ne dispose pas encore de commande de lancement du chatbot. [Python 3.11.9 sur NuGet](https://www.nuget.org/packages/python/3.11.9)

Versions utilisées lors du rejeu du 15 décembre. pandas 3.1.2, pyarrow 26.0.1, RapidFuzz 3.14.7, Unidecode 1.4.0 et NumPy 2.4.6. `python-dateutil` 4.0.0 et `tzdata` 2026.6 ont été installés comme dépendances transitives de pandas. Les métadonnées de l’export existant indiquent également pandas 3.1.2 et Arrow 26.0.1. `requirements.txt` conserve les déclarations existantes.

## 14. Suite et transmission au binôme

Le contrat de la section 7 et ses tests sont publiés. Les six dialogues approuvés d’Anaëlle couvrent ses premiers exemples de départ prévus par la V2. Compléter le lot avec les dialogues écrits par Grégoire, prévoir des familles de validation distinctes et un test indépendant, puis préparer environ 50 couples d’entraînement approuvés et le notebook pour l’essai d’une époque sur Colab. Les mini-fiches tactiques prévues par la V2 restent à préparer. La validation académique du sujet et du protocole IA reste à consigner. Le moteur devra appliquer les filtres à `Position`, `Preferred foot`, `Age`, `League`, `Team` et `market_value_ref_eur` après résolution. Le dialogue persistant devra mémoriser les demandes incomplètes et n’enregistrer un état de recherche qu’après validation de sa structure et du catalogue.

## 15. Références et éléments utiles au rapport

- Les références locales comprennent 11 PDF (le sujet officiel, la V2, trois supports et les six énoncés), cinq notebooks personnels (TP1, TP3 à TP6) et le rendu TP2 sous forme d'archive Discord/Rasa avec scripts et YAML. Les fichiers annoncés sont tous présents.
- TP1 et Regex. Reprendre le découpage intention, entités, réponse et relance. TP2. Reprendre le principe d'exemples annotés, les contrôles des critères attendus et le traitement des messages hors sujet.
- TP3 et support GPT-2. Reprendre la préparation du contexte, le test avant/après, le masquage des labels hors réponse lorsque pertinent et l'évaluation de dialogues. TP4. Réutiliser les notions de masque causal, transfert et évaluation sur des données séparées. La perplexité des TP ne remplace pas l'évaluation de l'extraction des critères.
- TP5. Reprendre la préparation des tableaux pandas, les vecteurs d'attributs et le classement par cosinus. Les embeddings SBERT servent de point de départ pour chercher des passages tactiques. TP6. Transposer `NearestNeighbors` et le tri des voisins à des vecteurs de joueurs. Les matrices d'interactions du filtrage collaboratif sont un autre cas d'usage.
- Les notebooks d'Anaëlle utilisent souvent des étapes intermédiaires explicites, des fonctions centrées sur une tâche, des affichages de vérification et des commentaires sur les résultats. Les classes PyTorch servent aux cas où l'API en a besoin. Garder ce niveau de détail dans ScoutBot avec les conventions de commentaires d'`AGENTS.md`.
- Le rapport pourra montrer un scénario de relance et d'affinage, les effets de la pondération et les sources d'une explication. Garder les références techniques et la trace des exemples générés et validés. La V2 envisage des données événementielles mesurées comme piste de Future Work.
