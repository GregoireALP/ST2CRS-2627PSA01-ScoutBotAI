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

## 6. Modèles et entraînement prévus

La V2 privilégie Qwen2.5-1.5B-Instruct pour le test QLoRA sur Colab T4, avec Llama 3.2 3B-Instruct en alternative. QLoRA prévoit une base quantifiée en 4 bits et l'entraînement d'adaptateurs de faible rang. Le corpus d'extraction part de 5 à 10 exemples écrits par membre et vise environ 2 000 exemples d'entraînement et 300 de test. Documenter la génération, valider le JSON, relire des échantillons, séparer les variantes d'un même exemple entre partitions et conserver un test indépendant. Le corpus tactique vise une trentaine de fiches sourcées et relues, indexées par embeddings multilingues et métadonnées. GMM par poste et PCA/UMAP sont prévus pour les archétypes. Le fine-tuning de la rédaction reste optionnel selon le calendrier.

## 7. Contrats d'interface

Le contrat de recrutement (`criteria_schema.py`) reste à écrire et à valider à deux. Il doit couvrir les intentions, les critères exprimés ou absents, la demande de précision et les cas d'affinage. La V2 prévoit `recommend(criteria)` et `retrieve(query)`. Le Parquet existant porte les attributs EA FC, `player_id`, `match_status`, `match_score` et les champs Transfermarkt, dont les deux valeurs marchandes. La colonne utilisée par un filtre de budget doit être explicitée avec sa date de référence.

## 8. Avancement et répartition

La branche publique `main` contient deux commits au moment de la vérification, `1a94eea` pour la jointure, puis `85ddd60` pour la documentation initiale. La jointure et ses exports sont présents. Les contrôles de cette session portent sur la lecture des CSV, la syntaxe du module et la structure minimale du fichier Parquet. Le taux de jointure, le contrôle manuel de l'échantillon fuzzy et la qualité des appariements restent à valider. Le dialogue, l'extraction, le moteur de recommandation, le RAG, les archétypes et l'interface restent à faire.

Anaëlle a validé l'initialisation le 14 décembre 2026. La V2 affecte la base et la recommandation à la piste A, le LLM et l'interface à la piste B. Le cadrage, les exemples manuels, l'intégration et l'évaluation sont communs. L'affectation nominative de chaque piste et la confirmation de la professeure restent à consigner. Le développement des fonctionnalités attend la répartition à communiquer par Anaëlle.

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

## 10. Décisions et écarts documentaires

- Pour toute la durée du projet, Anaëlle effectue elle-même la sélection des fichiers, les commits et les pushes de son travail. Son assistant assure la consultation et les récupérations autorisées, les modifications et tests locaux, la documentation et la proposition de message de commit. Les règles de collaboration de Grégoire avec son assistant lui appartiennent.
- Le barème du PDF officiel prévaut sur la diapositive 3 du cours d'introduction, qui indique 30 % pour rapport et code, 30 % pour l'évaluation orale de la professeure et 10 % par les pairs.
- L'exécution locale et QLoRA sont des choix ScoutBot. Le PDF officiel exige une innovation et encadre l'assistance IA, sans imposer ces technologies ni confirmer précisément le protocole de génération des données et des fiches évoqué dans la V2. La validation spécifique du sujet et de ce protocole reste à consigner. La vidéo de secours est prévue par la V2 et la démonstration en direct reste obligatoire.
- Le RAG apparaît dans les slides d'introduction au titre de l'ancrage des réponses et dans le programme du cours d'IA agentique. L'innovation à défendre pour ScoutBot porte sur l'implémentation et l'évaluation d'un corpus tactique, son indexation par métadonnées et sa combinaison avec la recommandation explicable.
- La V2 résume la jointure par le nom, la date de naissance et le club. Le CSV EA FC contient l'âge et ne fournit pas la date de naissance. L'implémentation reconstruit donc l'âge Transfermarkt au jour de référence et utilise le club comme bonus. Le dépôt amont annonce une pause de la collecte. Le 6 juillet 2026 correspond à la dernière date des matchs, tandis que les valorisations s'arrêtent au 12 juin 2026, ce que confirme le CSV local. [État de la collecte Transfermarkt](https://github.com/dcaribou/transfermarkt-datasets#transfermarkt-datasets)

## 11. Contrôles et évaluation

- Contrôles réalisés au cadrage. Sommes SHA-256 identiques pour les 17 références. Règles d'exclusion Git actives pour les copies et le venv. 806 lignes du CSV EA FC avec `OVR >= 78`. Six cas dans le CSV de revue. Syntaxe de `join_players.py` vérifiée. Le Parquet présente les marqueurs attendus et un pied de fichier de 33 410 octets. La jointure n'a pas été réexécutée et le contenu du Parquet n'a pas été validé avec pyarrow.
- Évaluation prévue. Comparer extraction de base et fine-tuning sur validité JSON, précision par critère et relances correctes. Mesurer `recall@3` sur environ 30 requêtes tactiques annotées. Tester la pertinence des recommandations, la cohérence des clusters et le dialogue sur 20 à 50 demandes indépendantes prévues par la V2. `TASK_jointure.md` fixe une cible d'au moins 90 % d'appariements automatiques, zéro identifiant dupliqué dans l'export et la revue humaine de 20 correspondances fuzzy tirées avec une graine de 42.

## 12. Limites et risques

- Le seuil `OVR >= 78` limite les choix à petit budget. Le passage éventuel à 75 est une option de la V2. Tester les résultats avant de changer le périmètre. Mesurer et documenter les valeurs manquantes et l'écart temporel entre les attributs, clubs et valorisations.
- Les droits de redistribution et versions exactes des données déjà suivies restent à vérifier. Les 17 documents pédagogiques restent locaux et les chemins correspondant aux motifs d'exclusion sont absents de l'index Git.
- La disponibilité du GPU Colab et la qualité des données synthétiques restent à éprouver. La V2 prévoit un simple prompt si le deuxième fine-tuning retarde le projet et une version minimale des archétypes si nécessaire.

## 13. Installation et reproductibilité

Sous Windows sur le poste d'Anaëlle, `venv\Scripts\python.exe` exécute Python 3.11.9. Le runtime local provient de la distribution Windows x64 publiée sur NuGet et réside dans `venv/.python`. Sur un poste qui dispose déjà de Python 3.11.9, créer le venv avec `py -3.11 -m venv venv` après vérification de la version exacte, puis vérifier `sys.executable` depuis le venv. Installer `requirements.txt` dans le venv avant une exécution de la jointure. Le fichier liste `pandas`, `pyarrow`, `rapidfuzz`, `unidecode` sans versions épinglées. Le module importe aussi NumPy, installé normalement comme dépendance de pandas. La commande de jointure depuis la racine est `python -m src.data.join_players` avec le Python du venv. Elle réécrit les deux exports traités. Le projet se limite actuellement à cette brique et ne dispose pas encore de commande de lancement du chatbot. [Python 3.11.9 sur NuGet](https://www.nuget.org/packages/python/3.11.9)

## 14. Suite et transmission au binôme

La prochaine étape commune de la V2 est de définir et valider à deux `criteria_schema.py`, le contrat entre l'extraction et la recommandation. Confirmer l'affectation A/B et la validation académique du sujet et du protocole IA. Les étapes suivantes prévues sont la revue des appariements de la base, les exemples d'extraction et fiches écrits à la main, puis un essai technique Colab de 50 exemples sur une époque pour tester la sauvegarde et le rechargement de l'adaptateur.

## 15. Références et éléments utiles au rapport

- Les références locales comprennent 11 PDF (le sujet officiel, la V2, trois supports et les six énoncés), cinq notebooks personnels (TP1, TP3 à TP6) et le rendu TP2 sous forme d'archive Discord/Rasa avec scripts et YAML. Les fichiers annoncés sont tous présents.
- TP1 et Regex. Reprendre le découpage intention, entités, réponse et relance. TP2. Reprendre le principe d'exemples annotés, les contrôles des critères attendus et le traitement des messages hors sujet.
- TP3 et support GPT-2. Reprendre la préparation du contexte, le test avant/après, le masquage des labels hors réponse lorsque pertinent et l'évaluation de dialogues. TP4. Réutiliser les notions de masque causal, transfert et évaluation sur des données séparées. La perplexité des TP ne remplace pas l'évaluation de l'extraction des critères.
- TP5. Reprendre la préparation des tableaux pandas, les vecteurs d'attributs et le classement par cosinus. Les embeddings SBERT servent de point de départ pour chercher des passages tactiques. TP6. Transposer `NearestNeighbors` et le tri des voisins à des vecteurs de joueurs. Les matrices d'interactions du filtrage collaboratif sont un autre cas d'usage.
- Les notebooks d'Anaëlle utilisent souvent des étapes intermédiaires explicites, des fonctions centrées sur une tâche, des affichages de vérification et des commentaires sur les résultats. Les classes PyTorch servent aux cas où l'API en a besoin. Garder ce niveau de détail dans ScoutBot avec les conventions de commentaires d'`AGENTS.md`.
- Le rapport pourra montrer un scénario de relance et d'affinage, les effets de la pondération et les sources d'une explication. Garder les références techniques et la trace des exemples générés et validés. La V2 envisage des données événementielles mesurées comme piste de Future Work.
