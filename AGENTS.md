# AGENTS.md — ScoutBot

## 1. Contexte et objectif du projet

ScoutBot est un projet académique réalisé par Anaëlle Pollart et Grégoire dans le cadre du module Chatbots & Recommender Systems de l'EFREI.

- Repository : https://github.com/GregoireALP/ST2CRS-2627PSA01-ScoutBotAI
- Branche unique : `main`.
- Date limite de rendu : 4 janvier 2027 à 23 h 59.

ScoutBot est un assistant conversationnel de recrutement footballistique capable de comprendre les besoins d'un entraîneur, de recommander des joueurs adaptés et de justifier ses recommandations à partir des données disponibles et de connaissances tactiques.

Les références du projet sont les consignes officielles de la professeure, les supports de cours, les TP1 à TP6, la feuille de route validée et le fichier `PROJECT_CONTEXT.md`. Respecter les consignes académiques en priorité. Ne pas considérer une fonctionnalité prévue dans la feuille de route comme déjà implémentée.

## 2. Continuité du développement

Les deux membres du binôme travaillent séparément et leurs échanges avec les outils d'assistance ne sont pas automatiquement partagés.

Anaëlle et Grégoire développent le projet à tour de rôle. Chacun reprend là où l'autre s'est arrêté, selon ses disponibilités, et peut intervenir sur tous les modules. Les pistes A et B de la feuille de route V2 décrivent l'organisation initialement envisagée. Le binôme travaille désormais sans répartition fixe. Avant de passer le relais, consigner le dernier état vérifié et la prochaine action dans `PROJECT_CONTEXT.md`.

Le fichier `PROJECT_CONTEXT.md`, situé à la racine du repository, constitue la mémoire commune et permanente du projet. Il doit permettre de reprendre le travail sans avoir accès aux conversations précédentes.

Sa lecture et sa mise à jour sont obligatoires pour toute tâche significative. GitHub constitue la source de vérité commune : les fichiers locaux et les conversations ne remplacent pas la version synchronisée du projet.

Ne jamais supposer que le contexte d'une conversation précédente est encore à jour. Si `PROJECT_CONTEXT.md` est absent, l'initialiser avec les informations vérifiées et signaler les éléments manquants. S'il est inaccessible, ne pas effectuer de modifications risquant d'entrer en conflit avec le travail existant.

## 3. Avant chaque tâche

Dans les sessions d’Anaëlle, terminer chaque étape significative par un point de sauvegarde et indiquer explicitement si elle peut s’arrêter et passer le relais à Grégoire. Attendre son accord avant de commencer l’étape suivante. Pour limiter les lectures redondantes, consulter systématiquement les deux fichiers de contexte, puis les seuls supports et fichiers utiles à la tâche en cours.

1. Lire `AGENTS.md` et la dernière version de `PROJECT_CONTEXT.md`.
2. Vérifier l'état du repository, les derniers commits et les éventuelles modifications locales non sauvegardées.
3. Récupérer la dernière version de `main` sans écraser les modifications locales.
4. Lire les fichiers concernés et vérifier si la fonctionnalité existe déjà.
5. Identifier la dernière tâche réalisée, la prochaine tâche à reprendre et les décisions ou dépendances qui la concernent.
6. Identifier les éventuels conflits avec le travail de l'autre membre.
7. Présenter brièvement les étapes du développement prévu.

Ne modifier que les éléments nécessaires à la tâche. En cas d'incohérence entre le code et la documentation, vérifier l'état réel du code et signaler l'écart.

### Économie de crédits dans les sessions d’Anaëlle

- Lire systématiquement `AGENTS.md`, puis les sections pertinentes de `PROJECT_CONTEXT.md` et `ROADMAP.md`. Consulter seulement les supports et fichiers utiles à la tâche, sans répéter les audits déjà validés si leurs entrées n’ont pas changé.
- Regrouper les lectures indépendantes, analyser les grands fichiers avec des scripts simples dans le venv et afficher des statistiques ou extraits ciblés. Limiter les recherches Internet aux besoins réels.
- Préférer les modifications ciblées et les comptes rendus courts. Référencer les analyses détaillées plutôt que les recopier dans le journal.
- Préserver la qualité, la diversité des données, les tests nécessaires et la compréhension du binôme. L’économie de crédits ne justifie pas de réduire ces exigences.

## 4. Organisation GitHub — branche unique main

Tout le développement est réalisé directement sur `main`. Ne pas créer de branches de développement séparées. Ne pas imposer de workflow de pull requests.

- Avant toute modification, vérifier `git status` et récupérer les derniers changements de `main` (par exemple avec `git pull --ff-only` lorsque l'état local le permet).
- Se relayer et signaler les fichiers en cours de modification pour éviter les conflits.
- Synchroniser régulièrement les modifications, par petits commits cohérents.
- Utiliser des messages de commit courts, explicites et décrivant le travail réellement réalisé.
- Inclure autant que possible le code et la mise à jour de `PROJECT_CONTEXT.md` dans le même commit.
- Avant chaque push, vérifier que les changements récents de l'autre membre ont été pris en compte.
- Si un push est refusé ou si les historiques divergent, examiner les différences et intégrer les changements sans perdre les contributions existantes. En cas de conflit, résoudre explicitement les différences ou demander une validation commune.
- Ne jamais effectuer de force push, de reset destructif ou d'écrasement de fichiers pour résoudre un conflit.
- Ne pas modifier le nom d'une fonction, une interface ou un format de données partagé sans vérifier les conséquences sur les autres modules.

Dans les sessions de Grégoire, son assistant doit disposer d'une autorisation explicite ou préalable pour effectuer un commit ou un push. Si la synchronisation est impossible, indiquer l'état local et les fichiers à intégrer.

### Règle permanente pour l’assistant d’Anaëlle

Anaëlle sélectionne elle-même les fichiers à publier, crée ses commits et les pousse sur GitHub. Pendant toute la durée du projet, son assistant ne doit jamais exécuter `git add`, `git commit` ou `git push`, ni effectuer les opérations équivalentes par une autre interface. Il ne doit jamais modifier la configuration Git ou les informations d’auteur, ni créer de branche secondaire.

L’assistant peut consulter GitHub, récupérer les changements de `main` sans écraser les modifications locales, modifier les fichiers locaux, exécuter les tests et mettre à jour `PROJECT_CONTEXT.md`. À la fin de chaque tâche, il indique les fichiers créés ou modifiés, les résultats des tests et l’état de la sauvegarde. Lorsque les modifications sont prêtes à publier, il le signale à Anaëlle et fournit un **Summary** court et une **Description** pour le commit dans GitHub Desktop. Cette règle concerne l’assistant d’Anaëlle. Grégoire reste libre de définir les modalités de publication avec son propre assistant dans le respect des règles communes du dépôt.

## 5. Mise à jour obligatoire de PROJECT_CONTEXT.md

Mettre à jour ce fichier dès qu'une étape significative est réalisée, sans attendre la fin d'une longue session. Documenter également les décisions, expériences infructueuses et blocages qui seront utiles à la suite du projet.

Maintenir deux niveaux d'information : une synthèse actualisée de l'état du projet et un journal chronologique cumulatif. Ne jamais effacer les entrées historiques. Lorsqu'une décision change, mettre à jour la synthèse et conserver la justification de l'ancienne décision dans le journal.

### Structure à maintenir

1. Informations générales, objectifs et contraintes académiques.
2. Périmètre fonctionnel et innovations prévues ou réalisées.
3. Architecture technique, technologies et flux de données.
4. Arborescence du repository et rôle des fichiers importants.
5. Datasets, sources, licences, colonnes et transformations.
6. Modèles, algorithmes, paramètres et méthodes d'entraînement.
7. Contrats d'interface, entrées, sorties et schémas JSON.
8. État d'avancement et répartition des tâches.
9. Journal chronologique des modifications.
10. Décisions techniques et justifications.
11. Tests, métriques et résultats réels.
12. Bugs, limitations et risques connus.
13. Installation, lancement et reproductibilité.
14. Prochaines étapes et informations à transmettre au binôme.
15. Éléments utiles au rapport, à la soutenance et références.

### Contenu de chaque entrée du journal

- Date et heure, membre responsable (Anaëlle ou Grégoire).
- Objectif de la tâche et état d'avancement.
- Travail effectué en détail, fichiers et fonctions concernés.
- Explications techniques et raisons des choix effectués.
- Commandes exécutées, dépendances et paramètres utilisés lorsque pertinents.
- Tests effectués et résultats réellement obtenus.
- Problèmes rencontrés, tentatives et solutions.
- Conséquences sur les autres composants et informations à transmettre.
- Prochaines étapes, éventuels blocages et référence Git lorsqu'elle est disponible.

Ne pas se contenter de formulations vagues comme « fonctionnalité ajoutée » ou « bug corrigé ». Expliquer précisément ce qui a changé, comment et pourquoi, sans recopier inutilement tout le code source.

Avant de sauvegarder le journal, vérifier sa dernière version sur GitHub et intégrer les entrées de l'autre membre. Ne jamais remplacer une version récente par une ancienne copie.

## 6. Architecture technique de référence

Respecter la feuille de route validée et les décisions les plus récentes documentées dans `PROJECT_CONTEXT.md`.

Les choix initiaux comprennent :

- Python, pandas, NumPy, scikit-learn, pyarrow, rapidfuzz et unidecode pour les données.
- EA SPORTS FC 25 et Transfermarkt pour les profils et informations des joueurs.
- Un petit LLM préentraîné, Qwen2.5-1.5B-Instruct en priorité (ou Llama 3.2 3B-Instruct), adapté par QLoRA avec Transformers, PEFT, TRL et bitsandbytes.
- Google Colab pour les entraînements nécessitant un GPU et exécution locale du LLM pour le chatbot final.
- Pydantic pour valider les critères structurés en JSON.
- Content-based recommendation, similarité cosinus et KNN pour la recommandation.
- Percentiles par poste, pondérations tactiques, GMM et visualisation PCA/UMAP pour les profils de joueurs.
- Sentence Transformers multilingue et ChromaDB pour le RAG tactique.
- Streamlit pour l'interface et matplotlib/mplsoccer pour les visualisations.
- Collaborative filtering facultatif, selon les données et le temps disponible.

Le fonctionnement final ne doit nécessiter aucune API d'IA générative externe. Les chiffres des joueurs doivent provenir de la base de données, pas de la mémoire du LLM. Les sorties générées doivent être contrôlées lorsque nécessaire.

Ces technologies sont des choix de départ, pas une liste de composants déjà développés. Ne pas ajouter de technique ou de dépendance sans besoin identifié. Toute évolution structurante doit être expliquée, validée et documentée.

## 7. Style et simplicité du code — obligatoire

### Niveau de programmation

Le code doit correspondre au niveau de deux étudiants en dernière année d'école d'ingénieurs en Data et Intelligence Artificielle. L'objectif est que les deux membres puissent comprendre, modifier et expliquer chaque partie du projet.

ScoutBot est un projet académique de Master 2 Data & IA, pas un projet industriel. Ces principes s'appliquent à Codex, Claude et aux autres assistants pendant toutes les prochaines sessions :

- Prendre les TP de la professeure comme référence de niveau, de méthodes et d'organisation. Préférer une solution simple, lisible et explicable à l'oral.
- Limiter les fichiers, scripts et dossiers au strict nécessaire. Regrouper les fonctions liées lorsque cela reste lisible ; ne pas ajouter d'abstractions ou de contrôles disproportionnés.
- Ne pas créer systématiquement de JSON de contrôle, de rapports intermédiaires, d'historiques ou de README. Réutiliser la documentation existante et conserver seulement les preuves nécessaires.
- Garder les tests utiles au fonctionnement, aux données et à la reproductibilité, sans construire une infrastructure de tests industrielle.
- Produire des notebooks pédagogiques en anglais simple, avec `we` et `our`, qui expliquent notre démarche et les résultats réellement observés.
- Ne pas ajouter de fonctionnalité ou de mécanisme sans demande ou besoin concret justifié.
- Conserver temporairement les seules sauvegardes et informations de relais réellement utiles. Supprimer les doublons devenus inutiles après vérification des dépendances, plutôt que les déplacer systématiquement dans une archive.
- Une demande explicite de nettoyage autorise les suppressions ciblées concernées ; elle ne nécessite pas une seconde confirmation. Préserver les données gelées, la reproduction, la provenance, les validations humaines et l'historique Git.

Le suivi dans `PROJECT_CONTEXT.md` reste obligatoire et proportionné à la tâche. Résumer les décisions, résultats et limites sans recopier les rapports ou multiplier les documents.

- Privilégier les méthodes vues en cours et dans les TP. Consulter les notebooks disponibles avant d'introduire une méthode nouvelle et adapter les approches étudiées au projet.
- Écrire du code simple, direct, lisible et organisé en étapes logiques.
- Utiliser des noms de variables et de fonctions explicites, en cohérence avec les fichiers existants.
- Préférer des boucles, conditions et opérations pandas classiques lorsqu'elles sont plus faciles à comprendre.
- Éviter les longues chaînes d'opérations, compréhensions imbriquées, fonctions lambda, décorateurs, classes complexes et abstractions inutiles lorsqu'une solution plus simple existe.
- Utiliser des fonctions lorsqu'elles clarifient le code ou évitent une vraie duplication, sans découper artificiellement chaque opération.
- Éviter la sur-ingénierie, les dépendances superflues et les optimisations prématurées.
- Conserver un code rigoureux : ne pas sacrifier la validité des calculs, la gestion des erreurs ou la reproductibilité pour le rendre plus simple.

Les techniques avancées nécessaires aux innovations (QLoRA, RAG, ChromaDB, GMM, etc.) restent autorisées. Utiliser les bibliothèques adaptées et une implémentation compréhensible. Expliquer les notions nouvelles plutôt que d'ajouter de la complexité sans justification.

### Langue, démarche et documents destinés au rendu

Ces règles s’appliquent à Anaëlle, à Grégoire et aux assistants qui les accompagnent pendant toutes les sessions.

- Rédiger en anglais les Markdown des notebooks, les commentaires, les docstrings et la documentation technique destinée au rendu. Les échanges et les fichiers internes de coordination peuvent rester en français. Préserver la langue des demandes de coach et des données lorsque cela correspond à la tâche du modèle.
- Employer `we` et `our` dans les explications pour présenter la démarche collective, avec un vocabulaire simple et naturel. Expliquer ce que le binôme réalise, pourquoi et comment il interprète les résultats réellement observés.
- Les Markdown des notebooks expliquent l’expérience. Réserver les consignes d’ouverture, d’exécution et d’accompagnement aux échanges ou à une documentation d’utilisation adaptée. Retirer les instructions adressées aux assistants des fichiers de rendu.
- S’inspirer de la structure et du niveau des notebooks de TP. Garder un code direct et pédagogique. Évaluer l’utilité des fonctions, abstractions, assertions et mécanismes techniques avant de les ajouter. Conserver les contrôles nécessaires à la validité des calculs, à la fiabilité et à la reproductibilité.
- Identifier les notebooks d’essai et les fichiers prévus pour le rendu. Le notebook `01_pilote_qlora.ipynb` était un essai technique ; Anaëlle l'a archivé localement avec sa version exécutée. Le rapport `results/pilot_20261215_173640/resultats.json` et l'historique Git conservent les preuves. Les quatre notebooks V1, GMM, V2 et hybride sont conservés avec leurs résultats utiles.
- Préserver une présentation honnête de l’assistance IA. Anaëlle et Grégoire participent aux choix, relisent les résultats et doivent pouvoir expliquer et modifier chaque partie. L’usage de `we` ne remplace pas la déclaration de l’assistance utilisée.
- Pendant l’exécution du pilote dans Colab, attendre la fin et la validation de l’essai avant de modifier sa rédaction ou son organisation.

### Commentaires dans le code Python

- Rédiger les commentaires en anglais simple et en minuscules.
- Ne mettre aucun espace après le caractère `#` : écrire `#load the dataset` et non `# Load the dataset`.
- Ajouter un commentaire par bloc logique lorsque cela apporte une information utile, pas un commentaire par ligne.
- Commenter les étapes importantes, les traitements non évidents et les raisons de certains choix techniques.
- Ne pas commenter systématiquement les imports, affectations, affichages ou autres instructions évidentes.
- Éviter les commentaires répétitifs, les longs paragraphes, les séparateurs décoratifs et les emojis.
- Conserver les directives techniques imposées par les outils ou interpréteurs dans leur syntaxe requise.

Cette convention s'applique aussi aux cellules de code des notebooks. Elle est propre au projet et diffère volontairement de PEP 8 pour l'espace après le `#`.

Exemple de style attendu (noms de colonnes illustratifs) :

```python
import pandas as pd

#load and clean the dataset
players = pd.read_csv("players.csv")
players = players.drop_duplicates()
players = players.dropna(subset=["overall", "market_value"])

#keep players matching the coach's criteria
selected_players = players[players["overall"] >= 78]
selected_players = selected_players[selected_players["age"] <= max_age]
selected_players = selected_players[selected_players["market_value"] <= budget]

selected_players = selected_players.sort_values("overall", ascending=False)
selected_players.head(5)
```

Ne pas introduire volontairement des erreurs, des maladresses ou des incohérences. La simplicité doit servir la compréhension et la maîtrise réelle du code.

## 8. Données et modèles

Pour chaque dataset, conserver sa provenance, son lien, sa licence, sa période de référence, son emplacement, ses colonnes, ses dimensions et ses limitations. Documenter le nettoyage, les filtres, les jointures, les valeurs manquantes et les résultats des contrôles de qualité.

Distinguer les notes EA FC, qui sont des évaluations de scouting utilisées dans un jeu vidéo, des statistiques mesurées pendant les matchs. Aligner les sources temporellement et vérifier les correspondances entre joueurs. Présenter les valeurs marchandes comme des estimations, pas des prix de transfert garantis.

Pour chaque modèle, expliquer son objectif, son fonctionnement, ses paramètres, les données utilisées, les méthodes d'entraînement et d'évaluation ainsi que ses limites.

Documenter la génération des données synthétiques : exemples manuels, modèle de génération, prompts ou références vers les scripts, volumes, contrôles et validation humaine. Éviter les doublons et les fuites entre entraînement, validation et test, notamment entre variantes d'un même exemple.

Les fiches tactiques du RAG doivent être vérifiées et sourcées. Ne pas traiter des informations générées automatiquement comme des faits vérifiés sans contrôle.

## 9. Tests, résultats et reproductibilité

Après chaque développement, exécuter les tests pertinents lorsque l'environnement le permet : fonctionnement, entrées/sorties, cas limites, erreurs et compatibilité avec les autres modules. Privilégier des tests simples et reproductibles.

Distinguer les statuts : à faire, en cours, implémenté mais non testé, testé et validé, bloqué, reporté, abandonné.

Ne jamais inventer de résultat ou prétendre qu'un test, un entraînement ou un téléchargement a été effectué s'il ne l'a pas été. Lorsque l'exécution est impossible, expliquer le blocage, fournir la procédure à suivre et documenter le statut réel.

Conserver les versions de Python et des dépendances, les commandes d'installation et de lancement, les paramètres d'entraînement, les seeds, les emplacements des données et des modèles, ainsi que les conditions de reproduction des expériences.

Évaluer les contributions réellement implémentées : extraction des critères avant/après fine-tuning, qualité de la recherche RAG, pertinence des recommandations, cohérence des clusters et scénarios de dialogue. Les métriques doivent être calculées à partir des tests réels.

## 10. Environnement virtuel, dépendances et sécurité

### Utilisation obligatoire du venv

Le projet dispose d'un environnement virtuel Python local (`venv`). Chaque membre doit utiliser son propre environnement virtuel du projet pour toutes les exécutions locales : scripts Python, notebooks, tests, entraînements locaux et lancement de Streamlit.

- Avant toute exécution ou installation, vérifier que l'interpréteur Python utilisé appartient bien au venv du projet.
- Réutiliser le venv existant. Ne pas créer un second environnement sans nécessité ni validation. Si le venv est absent sur un poste, le créer localement avec la version de Python retenue pour le projet.
- Installer uniquement les packages réellement nécessaires, après avoir vérifié s'ils sont déjà disponibles dans le venv. Privilégier les dépendances existantes et la bibliothèque standard de Python.
- Installer les packages exclusivement dans le venv avec `python -m pip install ...` après activation et vérification de l'interpréteur, ou en utilisant directement l'exécutable Python du venv.
- Ne jamais installer de packages dans le Python global, avec `pip install --user` ou avec des droits administrateur. Ne pas modifier les autres environnements Python de l'ordinateur.
- Ne pas mettre à jour toutes les dépendances sans raison. Vérifier la compatibilité des versions avant toute modification.
- Tenir `requirements.txt` à jour avec les dépendances nécessaires au projet et leurs versions compatibles. Ne pas y ajouter les packages sans rapport avec le projet.
- Documenter chaque ajout, suppression ou changement de version dans `PROJECT_CONTEXT.md`, avec sa justification et les éventuelles conséquences sur les autres modules.
- Dans VS Code et Jupyter, sélectionner explicitement l'interpréteur ou le kernel associé au venv.

Commandes de référence si le dossier se nomme `venv` (adapter au chemin réel si nécessaire) :

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
source venv/bin/activate
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements.txt
```

Vérifier que le chemin affiché correspond au venv avant toute installation. N'exécuter l'installation depuis `requirements.txt` que si elle est nécessaire et si le fichier existe. Pour lancer Streamlit, privilégier `python -m streamlit run` suivi du chemin de l'application afin d'utiliser le même interpréteur.

Google Colab constitue une exception pour les entraînements GPU prévus dans la feuille de route : les installations sont limitées à l'environnement distant de la session Colab, et les versions utilisées doivent être documentées. Elles ne doivent pas entraîner d'installation globale sur les ordinateurs personnels.

### Sécurité et gestion des fichiers

Ne jamais publier de mots de passe, tokens, clés API, informations confidentielles ou données sensibles, y compris dans le journal de développement, les notebooks et leurs sorties.

Utiliser un `.gitignore` adapté pour les environnements virtuels (`venv/`, `.venv/`), caches, fichiers temporaires, configurations locales et secrets. Ne jamais versionner le contenu du venv : chaque membre doit pouvoir reconstruire son environnement local à partir des dépendances documentées. Ne pas déposer de datasets volumineux, checkpoints ou poids de modèles dans GitHub sans stratégie de stockage validée. Documenter leur emplacement et la procédure de récupération. Vérifier les licences et droits de redistribution avant de publier des données ou des documents.

## 11. Présentation du repository et intégrité académique

Conserver une présentation sobre, cohérente et adaptée au projet. Ne pas ajouter de signatures automatiques d'assistants, de mentions promotionnelles, de références inutiles aux conversations ou de transcriptions des échanges dans le code, les commentaires, les fichiers et les messages de commit.

Les entrées de `PROJECT_CONTEXT.md` indiquent le membre responsable du travail. Cette responsabilité ne doit pas être présentée comme une affirmation d'auteur exclusif si une assistance a été utilisée. Ne pas falsifier l'origine du code, les métadonnées Git ou les contributions.

Respecter les règles de la professeure concernant l'usage de l'IA et le plagiat. Documenter la génération des données synthétiques et l'assistance à la préparation des fiches tactiques, ainsi que tout autre usage devant être déclaré selon les consignes académiques. Conserver les références et attributions requises par les licences.

Les outils d'assistance doivent aider à apprendre, comprendre, tester et améliorer le projet, sans se substituer intégralement au travail personnel des deux étudiants.

## 12. Communication et accompagnement

Communiquer en français avec les membres du binôme. Expliquer le travail étape par étape et le fonctionnement des parties importantes du code, en faisant le lien avec les cours et les TP lorsque pertinent. Les commentaires Python restent en anglais simple selon les règles de la section 7.

Distinguer les faits vérifiés, les hypothèses, les propositions, les décisions validées et les actions réellement effectuées. Signaler les risques, les choix non validés et les limites. Ne pas décider seul d'un changement important du périmètre, de l'architecture ou d'un contrat partagé.

Conserver dans `PROJECT_CONTEXT.md` les explications, résultats, références et difficultés qui seront utiles à la rédaction du rapport et à la soutenance. Chaque membre doit être capable d'expliquer les algorithmes, les choix techniques et les innovations effectivement réalisées.

## 13. Fin de chaque tâche et de chaque session

1. Vérifier les fichiers modifiés et la cohérence du code.
2. Exécuter les tests possibles et noter les résultats réels.
3. Actualiser la synthèse et ajouter une entrée détaillée dans `PROJECT_CONTEXT.md`.
4. Vérifier que les contributions précédentes ont été conservées.
5. Pour les sessions d’Anaëlle, lui laisser la sélection et la publication des modifications selon la règle de la section 4. Les deux membres veillent à conserver les contributions déjà présentes sur `main`.
6. Indiquer clairement les éléments terminés, non testés ou bloqués, et les prochaines étapes.
7. Confirmer où le travail est sauvegardé. Pour les sessions d’Anaëlle, lister les fichiers créés ou modifiés, donner les résultats des tests et, lorsque le travail est prêt à publier, fournir le Summary et la Description du commit.

Une tâche ne peut pas être déclarée entièrement terminée tant que son travail, sa documentation et son statut de validation ne sont pas sauvegardés. Si la synchronisation n'est pas possible, le signaler explicitement et fournir les éléments à intégrer.

Ces règles s'appliquent jusqu'à la finalisation de ScoutBot. Aucune information importante pour la poursuite du projet ne doit rester uniquement dans une conversation privée.

## 14. Préparation et vérification obligatoires du rendu final

La feuille de route comporte une étape dédiée au nettoyage et à la vérification du rendu, décrite dans `ROADMAP.md`, complément de la V2 conservée dans les références locales. Effectuer cette étape à la fin du développement, avant la remise du code.

- Préparer un dossier de rendu contenant les notebooks, scripts, données autorisées, tests et documents utiles au fonctionnement et à la reproduction des résultats.
- Conserver séparément `AGENTS.md` et `PROJECT_CONTEXT.md` pour le suivi du binôme et les exclure du dossier remis à la professeure.
- Examiner les fichiers temporaires, scripts de diagnostic et fichiers de travail destinés aux assistants pour identifier ceux qui sont inutiles au rendu. Conserver les tests nécessaires à la validation du projet.
- Retirer du dossier de rendu les consignes destinées aux assistants, les imports inutilisés, les duplications et les commentaires superflus. Harmoniser la documentation technique et les notebooks en anglais simple avec `we` et `our`.
- Vérifier le lancement à partir des dépendances documentées, les tests, les résultats annoncés et la compréhension du code par les deux membres. Documenter honnêtement l’aide de l’IA, les sources et les licences.
- Préserver les fichiers de coordination pendant le développement. Toute suppression définitive et toute modification de l’historique Git exigent l’accord explicite du binôme. La préparation du dossier de rendu ne constitue pas une autorisation de suppression des originaux.
