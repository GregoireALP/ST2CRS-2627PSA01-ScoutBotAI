# Tâche : joindre EA FC 25 et Transfermarkt

## Contexte du projet

Projet de cours (EFREI, « Chatbots & Recommender systems ») : **ScoutBot**, un chatbot de recrutement football. Un coach décrit son besoin (poste, budget, âge, style…), un moteur de recommandation propose des joueurs, et un LLM fine-tuné explique comment les faire jouer.

Cette tâche construit la **base de joueurs** utilisée par le moteur de recommandation, en combinant :
- **EA FC 25** : attributs techniques (profil du joueur) ;
- **Transfermarkt** : valeur marchande, contrat, pied, date de naissance, club.

## Fichiers d'entrée (`data/raw/`, ne jamais les modifier)

| Fichier | Source | Contenu |
|---|---|---|
| `male_players.csv` | Kaggle « EA SPORTS FC 25 Database, Ratings and Stats » (nyagami) | Joueurs FC 25 : `Name`, `OVR`, `Position`, `Alternative positions`, `Age`, `Nation`, `League`, `Team`, `Height`, `Weight`, `Preferred foot`, attributs (PAC, SHO, PAS, DRI, DEF, PHY et détaillés), … |
| `players.csv` | github.com/dcaribou/transfermarkt-datasets | Joueurs Transfermarkt : `player_id`, `name`, `first_name`, `last_name`, `date_of_birth`, `position`, `sub_position`, `foot`, `height_in_cm`, `country_of_citizenship`, `current_club_id`, `current_club_name`, `contract_expiration_date`, `market_value_in_eur`, `last_season`, … |
| `player_valuations.csv` | idem | Historique des valeurs : `player_id`, `date`, `market_value_in_eur`, … |
| `clubs.csv` | idem | Clubs : `club_id`, `name`, `domestic_competition_id`, … |

**Les noms de colonnes ci-dessus sont supposés.** Première action : charger chaque fichier, afficher `columns`, `dtypes` et `head()`, puis adapter le code aux vrais noms. Signaler tout écart important (par exemple une colonne absente).

## Contraintes connues

- **FC 25 n'a pas de date de naissance**, seulement `Age`. La jointure repose sur le nom (approximatif), aidé par l'âge, la taille et le club.
- **Les dates diffèrent** : FC 25 décrit les joueurs vers le 27/09/2024. Transfermarkt s'arrête au 06/07/2026. Beaucoup de joueurs ont changé de club entre-temps : le club ne doit servir **que de bonus**, jamais de condition obligatoire.
- Les noms diffèrent souvent : accents, surnoms (« Vini Jr. » / « Vinicius Junior »), noms complets ou courts, noms composés.

## Décisions

- Garder uniquement les joueurs FC 25 avec `OVR >= 78` (paramètre modifiable). Vérifier que `male_players.csv` ne contient bien que des hommes.
- Côté Transfermarkt, ne garder que les joueurs avec `last_season >= 2023` et une date de naissance renseignée.
- Date de référence : `2024-09-27` (sortie de FC 25).
- Valeur marchande : ajouter **deux colonnes**
  - `market_value_ref_eur` : dernière valeur de `player_valuations` **avant ou à** la date de référence (cohérente avec FC 25), via `merge_asof` ;
  - `market_value_latest_eur` : `market_value_in_eur` de `players.csv` (dernière valeur connue).

## Méthode de jointure

1. **Normalisation des noms** : `unidecode`, minuscules, suppression de la ponctuation, espaces multiples, suffixes (`jr`, `junior`, `filho`, `neto`).
2. **Âge Transfermarkt à la date de référence** à partir de `date_of_birth` ; un candidat n'est valide que si `|age_tm - Age_fc| <= 1`.
3. **Passe 1, exacte** : nom normalisé identique + âge compatible + un seul candidat → `status = "exact"`.
4. **Passe 2, approximative** sur les candidats d'âge compatible, avec `rapidfuzz` :
   - score = max(`token_set_ratio`, `partial_ratio`) sur le nom complet ; tester aussi le nom FC contre `last_name` Transfermarkt pour les joueurs connus par un seul nom (par exemple « Rodri ») ;
   - bonus +5 si l'écart de taille est ≤ 2 cm ;
   - bonus +5 si le club FC 25 ressemble au club Transfermarkt (`token_set_ratio >= 80` sur les noms normalisés) ;
   - accepter si score ≥ 90 **et** écart avec le 2e candidat ≥ 5 → `status = "fuzzy"` ; sinon `status = "review"` (garder les 3 meilleurs candidats) ; aucun candidat → `status = "not_found"`.
5. **Passe 3, manuelle** : lire `data/manual/manual_matches.csv` (colonnes `fc_name`, `fc_team`, `player_id`) s'il existe, et l'appliquer en priorité sur tout le reste → `status = "manual"`.
6. **Contrôles** :
   - aucun `player_id` attribué à deux joueurs FC (sinon, passer les deux en `review`) ;
   - afficher la répartition des statuts (en nombre et en %) ;
   - afficher 20 correspondances `fuzzy` tirées au hasard (nom FC, club FC, nom TM, club TM, score) pour vérification humaine.

## Sorties

- `data/processed/players.parquet` : joueurs FC 25 retenus (statut `exact`, `fuzzy` ou `manual`), avec toutes les colonnes FC 25 et les colonnes Transfermarkt `player_id`, `date_of_birth`, `foot`, `height_in_cm`, `sub_position`, `contract_expiration_date`, `current_club_name`, `market_value_ref_eur`, `market_value_latest_eur`, ainsi que le championnat du club actuel via `clubs.csv` (`domestic_competition_id`), `match_status` et `match_score`.
- `data/processed/to_review.csv` : joueurs `review` et `not_found` avec leurs 3 meilleurs candidats (nom, club, âge, `player_id`, score), pour remplir `manual_matches.csv` à la main.
- Un résumé dans la console : nombre de joueurs FC retenus, taux par statut, doublons détectés.

## Code attendu

- Un module `src/data/join_players.py` exécutable (`python -m src/data/join_players` ou `python src/data/join_players.py`), découpé en fonctions courtes : chargement, normalisation, appariement, valeurs marchandes, contrôles, export.
- Paramètres (chemins, seuil OVR, date de référence, seuils de score) en constantes en haut du fichier.
- **Style** : code concis et minimaliste, **docstrings en anglais au format numpy (Parameters / Returns)** sur chaque fonction, **aucun commentaire inline**, pas de prints de debug en dehors du résumé final.
- Dépendances : `pandas`, `pyarrow`, `rapidfuzz`, `unidecode`. Les ajouter à `requirements.txt`.
- Ne pas modifier `data/raw/`. Créer `data/processed/` et `data/manual/` si besoin.

## Critère de réussite

- ≥ 90 % des joueurs FC 25 retenus appariés automatiquement (`exact` + `fuzzy`), le reste listé dans `to_review.csv`.
- Aucun doublon de `player_id` dans `players.parquet`.
- Les 20 correspondances tirées au hasard sont correctes.

Une fois le script terminé, l'exécuter, donner le résumé obtenu et indiquer les cas difficiles rencontrés (types de noms qui ne matchent pas, ajustements de seuils proposés).
