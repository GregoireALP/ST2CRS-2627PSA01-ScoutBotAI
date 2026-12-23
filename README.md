# ScoutBot

ScoutBot est un assistant conversationnel de recrutement footballistique développé par Anaëlle Pollart et Grégoire dans le cadre du module Chatbots & Recommender Systems de l'EFREI. Notre objectif est d'aider un entraîneur à rechercher des joueurs adaptés à un besoin sportif et à comprendre les recommandations à partir de données de scouting et de connaissances tactiques sourcées.

## Fonctionnalités

- Recommander des joueurs selon leur poste, leur âge, leur budget, leurs qualités et les préférences du coach.
- Affiner une recherche au fil de la conversation et demander une précision si nécessaire.
- Rechercher des profils similaires à un joueur et comparer deux joueurs à partir du catalogue.
- Afficher les fiches des joueurs, les radars, le terrain et les probabilités des profils GMM.
- Fournir des conseils tactiques liés au contexte et aux joueurs, avec les sources consultables dans l'interface.

Quelques exemples de demandes en français utilisables dans ScoutBot.

- « Je cherche un défenseur central de moins de 28 ans, bon dans les interceptions, à 30 millions maximum. »
- « Et uniquement des gauchers. »
- « Trouve-moi des profils similaires à Bukayo Saka. »
- « Compare Haaland et Mbappé sur la finition et la vitesse. »
- « Comment ressortir le ballon face à un pressing haut ? »

## Fonctionnement

Nous avons fusionné les notes EA FC 25 et les données de Transfermarkt pour constituer un catalogue de 804 joueurs. La jointure associe les noms normalisés, les dates de naissance et d'autres informations relatives aux joueurs, avec des corrections manuelles vérifiées. Les valeurs estimées sont prises au 27 septembre 2024.

Nous avons adapté le modèle Qwen2.5-1.5B-Instruct avec QLoRA pour extraire les critères d'une demande. L'extraction hybride combine le LLM et des règles explicites pour identifier les critères footballistiques, résoudre les noms et conserver le contexte. Pydantic valide les requêtes structurées.

Le moteur applique les contraintes strictes puis classe les joueurs à l'aide de notes exprimées en percentiles et de pondérations. La recherche de similarité repose sur la similarité cosinus des attributs détaillés standardisés. Les modèles GMM identifient des tendances au sein de six familles de postes. Les conseils tactiques reposent sur une recherche documentaire hybride dans un corpus de 32 fiches relues, avec embeddings multilingues, ChromaDB et reclassement par cross-encoder. Streamlit présente les résultats et les visualisations. Les chiffres des joueurs et les scores viennent des données et des calculs du moteur. L'inférence fonctionne localement.

```text
Coach -> extraction hybride Qwen + règles -> validation Pydantic
      -> dialogue et critères actifs -> recommandation / similarité / comparaison
                                    -> profils GMM et recherche tactique RAG
      -> interface Streamlit et sources
```

### Structure du projet

| Fichier ou dossier | Rôle |
| --- | --- |
| `app.py` | Interface Streamlit |
| `src/` | Dialogue, extraction hybride, recommandation, GMM et RAG |
| `src/data/` | Jointure et préparation des données d'extraction |
| `data/raw/`, `data/manual/`, `data/processed/` | Sources, corrections et catalogue de joueurs |
| `data/training/extraction/` | Données d'entraînement et d'évaluation annotées |
| `data/tactical/` | Corpus tactique, vocabulaire et questions d'évaluation |
| `artifacts/extraction_v2/` | Adaptateur LoRA final, tokenizer et configuration |
| `notebooks/` | Quatre notebooks exécutés avec leurs résultats |
| `results/`, `results/functional/` | Évaluations techniques et campagnes fonctionnelles |
| `reproduction/` | Archives originales nécessaires à la reproduction des expériences |
| `licenses/` | Textes des licences déclarées des datasets |

## Installation et lancement

Nous utilisons Python 3.11.9. Le projet est testé sous Windows, sur CPU (32 Go de RAM, Intel Core i7-1260P) et sur GPU NVIDIA (RTX 3050 Mobile, 6 Go de VRAM et 16 Go de RAM système). Ces configurations sont des exemples vérifiés. Une connexion Internet et plusieurs Go disponibles sur le disque sont nécessaires au premier lancement pour les dépendances et les modèles.

Téléchargez et décompressez le dépôt GitHub dans un dossier au chemin court (par exemple `C:\ScoutBot` sous Windows). Les caches Hugging Face utilisent des chemins longs, qui peuvent dépasser la limite de Windows. Ouvrez un terminal PowerShell dans le dossier contenant `app.py`. Installez [Python 3.11.9](https://www.python.org/downloads/release/python-3119/) si nécessaire.

```powershell
py -3.11 --version
py -3.11 -m venv venv
.\venv\Scripts\python.exe -c "import sys; print(sys.executable, sys.version)"
```

Vérifiez que la version affichée est bien 3.11.9. Choisissez ensuite l'installation PyTorch adaptée à votre ordinateur.

**CPU**

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-llm.txt
```

**GPU NVIDIA** (configuration CUDA 13.2 testée sur l'ordinateur de Grégoire)

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.\venv\Scripts\python.exe -m pip install -r requirements-llm.txt
$env:BNB_CUDA_VERSION="130"
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Pour une autre configuration CUDA, consultez les [instructions d'installation de PyTorch](https://pytorch.org/get-started/locally/) et vérifiez la compatibilité avec bitsandbytes 0.49.2. La variable `BNB_CUDA_VERSION=130` concerne notre configuration CUDA 13.2. Elle doit être définie avant le lancement dans le même terminal. Le modèle Qwen utilise automatiquement CUDA si disponible (quantification NF4 en 4 bits) ou le CPU en float32. Les modèles de recherche tactique utilisent le CPU dans les deux cas.

**Lancement**

```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -B -X utf8 -m streamlit run app.py
```

Le catalogue, les probabilités GMM et l'adaptateur LoRA final sont inclus. Au premier lancement, ScoutBot télécharge les versions épinglées du modèle Qwen, des embeddings et du cross-encoder (environ 4 Go au total), puis construit l'index tactique. Les ressources sont enregistrées dans `models/`, exclu de Git. Aucun entraînement ni clé API n'est nécessaire pour lancer l'application. Après cette première préparation, vous pouvez relancer ScoutBot hors ligne.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\venv\Scripts\python.exe -B -X utf8 -m streamlit run app.py
```

Nous avons conservé dans notre archive locale de développement la suite de 150 tests automatisés réussis lors de la validation de la version fonctionnelle gelée.

## Résultats

| Évaluation | Résultats |
| --- | --- |
| Jointure des données | 804 joueurs sur 806 (99,75 %) |
| Fine-tuning initial, 300 cibles de test historiques | Correspondance JSON exacte de 5,7 % à 33,3 % |
| Extraction hybride, 50 questions de test tenues à part | 90 % de correspondance exacte, F1 des critères de 97,9 % |
| Archétypes GMM | 8 profils dans 6 familles de postes pour 804 joueurs |
| RAG | Recall@3 filtré de 78,3 % sur le développement et de 62,5 % sur le test indépendant historique |
| Campagne fonctionnelle d'Anaëlle | 25/35 (71,4 %) initialement, 35/35 (100 %) au rejeu |
| Campagne fonctionnelle de Grégoire | 8/20 (40 %) initialement, 19/20 (95 %) au rejeu, 1 partiel et aucun échec |
| Tests automatisés | 150 réussis |

Les résultats d'extraction et de recherche documentaire proviennent des configurations évaluées dans les notebooks et rapports historiques. Les taux après correction des campagnes fonctionnelles concernent les mêmes scénarios connus. Ils mesurent la correction des anomalies et ne permettent pas d'estimer la généralisation sur des demandes inédites. Nous avons vérifié 1 453 valeurs du catalogue et 111 scores lors de la campagne finale de Grégoire, sans écart relevé. Les 32 fiches tactiques sont validées humainement avec les réserves figurant dans le classeur final. Le rejeu des questions historiques du RAG avec le corpus enrichi donne les mêmes métriques filtrées.

Sur l'ordinateur de Grégoire, le temps moyen sur 33 messages est passé de 8,47 à 6,67 secondes. Pour cinq questions communes, nous avons mesuré 57,8 secondes en moyenne sur le CPU d'Anaëlle et 7,18 secondes sur le GPU de Grégoire. Les versions et conditions de mesure diffèrent. Ces chiffres sont indicatifs.

Les notebooks et les résultats détaillés sont disponibles dans [`notebooks/`](notebooks/) et [`results/`](results/). Les deux classeurs dans [`results/functional/`](results/functional/) conservent les questions, critères, verdicts, résultats et mesures des campagnes de Grégoire. Les métadonnées des classeurs ont été nettoyées des chemins locaux. Les cellules et résultats restent identiques. La validation humaine définitive des verdicts et des passages tactiques a été confirmée par le binôme.

### Reproduction des expériences

Les quatre notebooks sont conservés avec leurs cellules exécutées. Leur exécution n'est pas nécessaire pour utiliser ScoutBot. Pour reproduire les expériences historiques, utilisez un espace de travail séparé et les versions enregistrées dans les notebooks.

- `02_qlora_extraction.ipynb` : entraînement QLoRA V1 (version historique `d3bde62b37fc0e5bf29b3e0b1e7d48196c6a8755`, disponible dans l'historique [GitHub du projet](https://github.com/GregoireALP/ST2CRS-2627PSA01-ScoutBotAI)).
- `03_player_archetypes.ipynb` : construction et analyse des archétypes à partir du catalogue fourni.
- `04_qlora_optimization.ipynb` : sous Colab GPU, fournir `reproduction/scoutbot_extraction_20261219_171459.zip`, `supplement_v2.tsv`, `validation_attributes_v2.tsv` et `src/extraction_optimization.py`.
- `05_hybrid_extraction.ipynb` : sous Colab GPU, fournir `reproduction/scoutbot_optimization_20261219_184855_candidate_backup.zip` et extraire de `reproduction/scoutbot_hybrid_20261219_213116.zip` les deux TSV `hybrid_development.tsv` et `hybrid_test.tsv`, ainsi que les trois modules `extraction_optimization.py`, `extraction_hybrid.py` et `extraction_hybrid_evaluation.py`. Les notebooks 04 et 05 utilisent la révision historique `a4f690a4ae8f4fa348093ac69e2d78d54d85c834` accessible sur GitHub.

Les archives et modules historiques permettent de reproduire les expériences avec les empreintes exactes attendues. La version actuelle du module hybride contient les corrections fonctionnelles ultérieures. Les notebooks d'entraînement nécessitent un GPU CUDA et les bibliothèques épinglées dans leurs cellules d'installation. Le catalogue est fourni. La commande `python -m src.data.join_players` depuis le venv permet de reproduire la jointure à partir des quatre CSV et des corrections manuelles. Elle réécrit les fichiers traités et doit donc être utilisée dans une copie de travail.

### Limites

Les notes EA FC sont des évaluations de scouting et les valeurs Transfermarkt des estimations. Les postes secondaires sont admissibles et les pondérations peuvent favoriser un joueur moins performant sur une qualité isolée. Les profils GMM décrivent des tendances statistiques. La recherche de similarité peut retourner des joueurs assez éloignés de la référence. Le petit corpus tactique couvre un ensemble limité de situations et certains conseils restent généraux. Le temps de réponse dépend du matériel. La taille des campagnes fonctionnelles limite la portée des résultats.

## Sources et licences

- [EA SPORTS FC 25 Database, Ratings and Stats](https://www.kaggle.com/datasets/nyagami/ea-sports-fc-25-database-ratings-and-stats), publié par nyagami sur Kaggle. La métadonnée publique [du dataset](https://www.kaggle.com/api/v1/datasets/view/nyagami/ea-sports-fc-25-database-ratings-and-stats) indique [Apache 2.0](licenses/EAFC25-Apache-2.0.txt) pour la version 5 du 26 septembre 2024. Les données proviennent des évaluations EA Sports. La licence déclarée est celle du dataset publié par son auteur. Les droits sur les données sources d'EA Sports et la version exacte du fichier récupéré ne sont pas confirmés indépendamment.
- [Transfermarkt datasets](https://github.com/dcaribou/transfermarkt-datasets), publié par dcaribou, avec licence [CC0 1.0](licenses/Transfermarkt-datasets-CC0-1.0.txt) affichée par le dépôt. Nous avons conservé les fichiers source utilisés pour reproduire nos résultats.
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), licence Apache 2.0 (licence incluse dans `artifacts/extraction_v2/LICENSE`).
- [Multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small), MIT.
- [Cross-encoder mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), Apache 2.0.
- [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), Apache 2.0 (comparaison historique).
- [Coaches' Voice](https://learning.coachesvoice.com/) et [FIFA Training Centre](https://www.fifatrainingcentre.com/). Les fiches tactiques sont des reformulations et chaque fiche contient son lien source dans `data/tactical/cards.tsv`.

Nous avons utilisé une assistance IA pour la préparation de données synthétiques et de fiches tactiques, relues et validées humainement, ainsi que pour accompagner le développement. Les informations de provenance figurent dans les données et le rapport du projet.
