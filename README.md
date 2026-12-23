# ScoutBot

## Présentation du projet

Projet développé par Anaëlle POLLART & Grégoire ALPEROVITCH
ScoutBot est un assistant conversationnel de recrutement footballistique dans le cadre du module Chatbots & Recommender Systems de l'EFREI. Nous aidons les entraîneurs à rechercher des joueurs adaptés à leurs besoins et à exploiter des connaissances tactiques sourcées.

## Fonctionnalités

- Recommandation de joueurs selon le poste, le budget, l'âge et les qualités recherchées.
- Affinage conversationnel, clarification des demandes et comparaison de joueurs.
- Recherche de joueurs similaires et visualisation des profils GMM.
- Conseils tactiques contextualisés avec leurs sources.

## Fonctionnement général

Nous avons fusionné les données EA FC 25 et Transfermarkt pour constituer un catalogue de 804 joueurs. Nous avons adapté Qwen2.5-1.5B-Instruct avec QLoRA. L'extraction hybride associe le modèle à des règles et à une validation Pydantic. Le moteur filtre les joueurs et les classe selon des percentiles pondérés. La similarité repose sur le cosinus des attributs standardisés. Le GMM identifie des profils par famille de postes. Le RAG recherche et reclasse des passages parmi 32 fiches tactiques validées humainement. Streamlit présente les réponses et leurs visualisations. L'inférence fonctionne localement.

## Structure du projet

| Dossier ou fichier | Contenu |
| --- | --- |
| `app.py` | Interface Streamlit |
| `src/` | Dialogue, modèles, recommandation, RAG et préparation des données |
| `data/` | Sources, catalogue, corpus tactique, données annotées et provenance |
| `artifacts/extraction_v2/` | Adaptateur LoRA final et tokenizer |
| `notebooks/` | Quatre notebooks exécutés |
| `results/` | Résultats expérimentaux et évaluations fonctionnelles |
| `reproduction/` | Trois archives historiques nécessaires aux expériences |

## Installation et lancement

Nous utilisons Python 3.11.9 sous Windows. Téléchargez le ZIP du dépôt, décompressez-le dans un chemin court (par exemple `C:\ScoutBot`) et ouvrez PowerShell dans le dossier contenant `app.py`. Installez [Python 3.11.9](https://www.python.org/downloads/release/python-3119/) si nécessaire.

```powershell
py -3.11 --version
py -3.11 -m venv venv
.\venv\Scripts\python.exe -c "import sys; print(sys.executable, sys.version)"
```

Choisissez l'installation correspondant à votre matériel.

**CPU** (testé sur Intel Core i7-1260P, 32 Go de RAM)

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-llm.txt
```

**GPU NVIDIA** (testé sur RTX 3050 Mobile, 6 Go de VRAM, CUDA 13.2)

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.\venv\Scripts\python.exe -m pip install -r requirements-llm.txt
$env:BNB_CUDA_VERSION="130"
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Pour une autre configuration CUDA, consultez les [instructions PyTorch](https://pytorch.org/get-started/locally/) et vérifiez la compatibilité avec bitsandbytes 0.49.2. La variable `BNB_CUDA_VERSION=130` concerne notre configuration CUDA 13.2. Qwen utilise automatiquement le GPU en 4 bits lorsqu'il est disponible, sinon le CPU en float32. Le RAG utilise le CPU.

**Lancement**

```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -B -X utf8 -m streamlit run app.py
```

Au premier lancement, une connexion Internet permet de télécharger les modèles épinglés (environ 4 Go) dans `models/` et de construire l'index tactique. Le chemin court évite les erreurs de longueur de chemins Windows. Après préparation, ScoutBot fonctionne hors ligne. Aucune clé API ni entraînement supplémentaire n'est nécessaire.

## Principaux résultats et limites

| Évaluation | Résultats |
| --- | --- |
| Jointure | 804/806 joueurs (99,75 %) |
| QLoRA initial, 300 cibles historiques | Exact match JSON de 5,7 % à 33,3 % |
| Extraction historique, 50 questions tenues à part | Règles 82 %, hybride 90 % d'exact match, F1 hybride 97,86 % |
| Rejeu du post-traitement final, mêmes 50 sorties Qwen | Règles 78 %, hybride 86 % d'exact match, F1 hybride 97,25 % |
| GMM | 8 profils, 6 familles de postes |
| RAG historique, Recall@3 filtré | Développement de 58,3 % à 78,3 %, test indépendant 62,5 % |
| Rejeu RAG final, 32 fiches validées | Recall@3 filtré 78,3 % (développement), 62,5 % (test) |
| Évaluation Anaëlle, 35 scénarios | 71,4 % puis 100 % |
| Évaluation Grégoire, 20 scénarios | 40 % puis 95 %, 1 partiel, 0 échec |

Les taux fonctionnels après correction concernent le rejeu de scénarios connus. La campagne de Grégoire compte 11 scénarios améliorés, aucune régression de verdict et 1 453 valeurs du catalogue et 111 scores vérifiés sans écart. Le temps moyen de Grégoire passe de 8,47 à 6,67 s sur 33 messages. Sur cinq questions communes, les moyennes sont de 57,8 s sur CPU et 7,18 s sur GPU, mesurées sur des versions différentes. Les résultats scientifiques détaillés sont dans `results/` et les notebooks. Les deux classeurs finaux sont disponibles dans [`results/functional/`](results/functional/).

Les 32 fiches tactiques, rédigées avec assistance IA, ont été validées par le binôme les 22 et 23 décembre 2026 avec les réserves indiquées dans `data/tactical/cards.tsv` et la feuille « Validation RAG » du classeur final de Grégoire. Le classeur consigne également la validation humaine des 20 verdicts et les cinq mesures CPU approximatives extraites du journal d'Anaëlle. Les 38 questions de développement et les 20 questions de test RAG conservent leur statut `proposed_ai`, en l'absence de validation humaine confirmée de leurs annotations.

Le rejeu du RAG final utilise les mêmes questions et paramètres que l'évaluation historique (seuil 0,80, poids lexical 0,35, trois candidats). Les résultats détaillés sont sauvegardés séparément dans [`tactical_retrieval_final.json`](results/tactical_retrieval_final.json) et [`tactical_test_final.json`](results/tactical_test_final.json), avec l'empreinte du nouvel index et les 32 validations humaines. Les questions déjà exposées et leurs annotations provisoires limitent la portée de cette mesure.

L'évaluation de l'extraction sur Colab T4 est conservée dans [`extraction_hybrid.json`](results/extraction_hybrid.json). Le [rejeu du code final](results/extraction_hybrid_final_replay.json) applique le post-traitement actuel aux mêmes 50 sorties brutes historiques. Deux cas auparavant exacts deviennent incorrects : HT018 ajoute la note de tir malgré une négation et HT044 omet la suppression du filtre championnat. Les nouvelles générations CPU ont été arrêtées après 21 questions à la demande du binôme. Elles sont archivées hors dépôt et exclues des métriques. Le score de 86 % mesure donc le rejeu du post-traitement, et aucune nouvelle mesure complète de l'inférence finale n'est revendiquée.

Les notes EA FC sont des évaluations de scouting et les valeurs Transfermarkt des estimations au 27 septembre 2024. Les pondérations et l'admissibilité des postes secondaires influencent le classement. Certains profils similaires restent éloignés de leur référence. Les conseils couvrent un corpus limité et les campagnes fonctionnelles sont de taille modeste. Les réponses peuvent être lentes sur CPU.

### Reproduction des notebooks

Les notebooks sont fournis exécutés. Reproduisez les expériences dans une copie de travail, avec les dépendances indiquées dans leurs cellules. Les entraînements nécessitent un GPU CUDA.

- `02_qlora_extraction.ipynb` : révision historique `d3bde62b37fc0e5bf29b3e0b1e7d48196c6a8755` du dépôt GitHub.
- `03_player_archetypes.ipynb` : catalogue fourni. La jointure peut être reproduite par `python -m src.data.join_players` depuis le venv. Cette commande réécrit les fichiers traités.
- `04_qlora_optimization.ipynb` : archive `reproduction/scoutbot_extraction_20261219_171459.zip`, `supplement_v2.tsv`, `validation_attributes_v2.tsv` et `src/extraction_optimization.py`.
- `05_hybrid_extraction.ipynb` : archive `reproduction/scoutbot_optimization_20261219_184855_candidate_backup.zip` et fichiers `hybrid_development.tsv`, `hybrid_test.tsv`, `extraction_optimization.py`, `extraction_hybrid.py`, `extraction_hybrid_evaluation.py` extraits de `reproduction/scoutbot_hybrid_20261219_213116.zip`.

Les notebooks 04 et 05 utilisent la révision historique `a4f690a4ae8f4fa348093ac69e2d78d54d85c834` accessible sur [GitHub](https://github.com/GregoireALP/ST2CRS-2627PSA01-ScoutBotAI). Les manifestes, corrections et décisions de validation restent dans `data/training/extraction/full/`.

## Sources et licences

- [EA SPORTS FC 25 Database, Ratings and Stats](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats), publié par nyagami. Licence déclarée Apache 2.0 ([métadonnées Kaggle](https://www.kaggle.com/api/v1/datasets/view/nyagami/ea-sports-fc-25-database-ratings-and-stats), version 5 du 26 septembre 2024). Les droits sur les données EA Sports d'origine et la version exacte du fichier récupéré restent à confirmer indépendamment. Le texte intégral de la licence Apache 2.0 figure dans [la licence conservée avec l'adaptateur](artifacts/extraction_v2/LICENSE).
- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets), publié par dcaribou sous [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode).
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), Apache 2.0 ([licence originale](artifacts/extraction_v2/LICENSE)).
- [Multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small), MIT ; [Cross-encoder mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) et [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), Apache 2.0.
- [Coaches' Voice](https://learning.coachesvoice.com/) et [FIFA Training Centre](https://www.fifatrainingcentre.com/). Chaque fiche tactique reformulée contient sa source dans `data/tactical/cards.tsv`.

Nous avons utilisé une assistance IA pour la préparation de données synthétiques et de fiches tactiques, relues et validées humainement, ainsi que pour accompagner le développement. Les informations de provenance figurent dans les données et le rapport du projet.
