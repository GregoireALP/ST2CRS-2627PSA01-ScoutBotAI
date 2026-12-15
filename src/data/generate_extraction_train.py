"""Build our TRAIN candidates from isolated inputs and assisted wording banks."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.criteria_schema import ClarificationNeeded, CriteriaRequest, load_catalogue, update_search, validate_catalogue
from src.extraction_pilot import dialogue_examples


ROOT = Path(__file__).resolve().parents[2]
SEED = 26121501
SCRIPT = "src/data/generate_extraction_train.py"
INPUTS = [
    "data/training/extraction/seeds_extraction.jsonl",
    "data/training/extraction/train_synthetic.jsonl",
    "data/training/extraction/incoming/train_extra_candidates.jsonl",
]
QUOTAS = {"recommend": 600, "similar": 350, "compare": 300, "refine": 450,
          "tactical_advice": 150, "out_of_scope": 150}

#these wording roots were written by codex in an isolated train context
RECOMMEND = """Je dois recruter {position} pour notre effectif.|Quel joueur proposerais-tu au poste de {position} ?|Notre priorité au mercato est de trouver {position}.|Il nous manque {position}, peux-tu préparer une sélection ?|J'aimerais examiner des candidats pour jouer comme {position}.|Aide-moi à renforcer le poste de {position}.|Pour compléter mon équipe, je vise {position}.|Peux-tu ouvrir une recherche de {position} ?|Je voudrais une liste de joueurs au poste de {position}.|Notre cellule de recrutement attend des noms pour le poste de {position}.|Le chantier de cet été concerne le poste de {position}.|J'ai besoin de solutions pour recruter {position}.|On lance le recrutement de {position}, tu me suggères qui ?|Je cherche des pistes concrètes pour le poste de {position}.|Peux-tu sélectionner des profils de {position} ?|Mon groupe doit être renforcé par {position}.|Quels candidats retiendrais-tu pour jouer au poste de {position} ?|Je te confie une recherche : il me faut {position}.|Pour mon prochain recrutement, regarde les joueurs au poste de {position}.|Constituons une première liste pour le poste de {position}.|Le directeur sportif me demande des propositions pour le poste de {position}.|Sur notre liste de besoins figure {position} : qui regarder ?|Il reste une place de {position} dans l'effectif.|Je souhaite étudier le marché au poste de {position}.|Donne-moi quelques options de recrutement pour le poste de {position}.|Je veux démarrer un dossier de recrutement pour {position}.|On doit anticiper un départ au poste de {position}, propose des remplaçants.|J'aimerais avoir des solutions supplémentaires au poste de {position}.|Fais-moi une sélection pour recruter {position}.|À qui pourrait-on s'intéresser pour le poste de {position} ?|Nous avons décidé de recruter {position}, aide-moi à cibler.|Pour la saison prochaine, je veux ajouter {position} à mon groupe.|Je prépare une liste courte au poste de {position}.|Tu peux me proposer des joueurs pour occuper le poste de {position} ?|Le besoin est clair : recruter {position}.|Je n'ai encore aucun nom, seulement un poste : {position}.|Regardons les possibilités pour renforcer le poste de {position}.|Peux-tu m'aider à identifier notre futur joueur au poste de {position} ?|J'attends des recommandations pour le poste de {position}.|Pour commencer le mercato, occupons-nous du poste de {position}.""".split("|")

SIMILAR = """Cherche une alternative à {player}.|Je voudrais retrouver le profil de {player} chez un autre joueur.|Qui ressemble à {player} dans notre base ?|Propose un joueur comparable à {player}.|J'aime le profil de {player}, cherche quelque chose de proche.|Peux-tu trouver des équivalents de {player} ?|Je voudrais une piste dans le même registre que {player}.|Notre référence pour ce recrutement est {player}.|Prends {player} comme point de départ pour une recherche de similarité.|Quel autre joueur se rapproche de {player} ?|Je cherche une doublure au profil similaire à {player}.|Identifie des alternatives au profil de {player}.|Pour orienter la recherche, inspire-toi de {player}.|Nous voulons un joueur dont le profil rappelle {player}.|Trouvons une solution proche de {player}.|Je souhaite voir des profils voisins de celui de {player}.|Utilise {player} comme référence de recrutement.|Un joueur dans le style de {player}, tu en connais dans la base ?|Peux-tu me suggérer des profils analogues à {player} ?|J'aimerais explorer les alternatives à {player}.|Le profil que je vise ressemble à celui de {player}.|Pour remplacer {player}, je veux des candidats comparables.|Fais une recherche de joueurs similaires à {player}.|Quel profil pourrait jouer un rôle proche de celui de {player} ?|Je prends {player} comme exemple du joueur recherché.|Nous cherchons l'équivalent de {player} dans les données.|Montre-moi les candidats dont le profil est proche de {player}.|Je ne demande pas une comparaison : trouve des alternatives à {player}.|Partons du profil de {player} pour identifier des recrues.|Je voudrais des noms évoquant le profil de {player}.|Peux-tu repérer un autre joueur du même type que {player} ?|L'idée serait de recruter quelqu'un qui ressemble à {player}.|Le staff apprécie {player}, cherche des profils comparables.|Je veux examiner les joueurs les plus proches du profil de {player}.|En utilisant {player} comme modèle, propose des solutions.|Quel joueur de notre catalogue pourrait ressembler à {player} ?|On aimerait retrouver certaines qualités de {player} chez une recrue.|Pour ma liste courte, cherche des alternatives à {player}.|J'ai un nom de référence : {player}. Trouve des profils semblables.|Qui pourrait correspondre à un profil similaire à celui de {player} ?""".split("|")

COMPARE = """Compare {a} et {b}.|Quelles différences vois-tu entre {a} et {b} ?|Je veux mettre {a} face à {b} dans une comparaison.|Peux-tu confronter les profils de {a} et de {b} ?|Aide-moi à départager {a} et {b}.|Dressons un comparatif entre {a} et {b}.|J'hésite entre {a} et {b}, compare-les.|Que donne une comparaison de {a} avec {b} ?|Montre les points forts respectifs de {a} et {b}.|J'aimerais examiner {a} et {b} côte à côte.|Peux-tu présenter les écarts entre {a} et {b} ?|Notre choix se joue entre {a} et {b} : fais le comparatif.|Analyse les profils de {a} et de {b} ensemble.|Je voudrais savoir ce qui distingue {a} de {b}.|Mets en perspective les qualités de {a} et de {b}.|Entre {a} et {b}, quelles sont les différences de profil ?|Le staff demande une comparaison de {a} et {b}.|Peux-tu opposer les caractéristiques de {a} à celles de {b} ?|Prépare un face-à-face entre {a} et {b}.|Nous étudions {a} et {b}, aide-nous à les comparer.|Comment se situent {a} et {b} l'un par rapport à l'autre ?|Fais ressortir les différences entre {a} et {b}.|J'ai deux pistes : {a} et {b}. Comparons-les.|Regardons les forces et les faiblesses de {a} face à {b}.|Je veux un bilan comparatif pour {a} et {b}.|Avant de choisir, comparons {a} à {b}.|Deux noms restent sur ma liste, {a} et {b} : confronte-les.|Est-ce que tu peux comparer les notes de {a} et {b} ?|Qu'apporte {a} par rapport à {b} ? Compare leurs profils.|Un comparatif détaillé de {a} et {b}, s'il te plaît.|Je dois présenter {a} et {b} au staff dans un même comparatif.|En quoi les profils de {a} et de {b} se ressemblent-ils ou diffèrent-ils ?|On a retenu {a} et {b}, montre leurs différences.|J'aimerais une lecture croisée des profils de {a} et {b}.|Peux-tu analyser {a} en comparaison avec {b} ?|Établis les avantages respectifs de {a} et de {b}.|Pour décider, il me faut une comparaison de {a} avec {b}.|Je veux voir {a} et {b} dans le même tableau comparatif.|Quelle lecture fais-tu du duel de profils entre {a} et {b} ?|Compare ces deux options de recrutement : {a} et {b}.""".split("|")

TACTICAL = """Comment organiser un pressing haut en 4-3-3 ?|Explique le rôle du troisième homme dans la relance.|À quoi sert un milieu sentinelle devant la défense ?|Comment défendre face à un bloc qui surcharge les côtés ?|Quelles différences tactiques entre 4-4-2 et 4-2-3-1 ?|Comment fermer les espaces entre mes lignes ?|Pourquoi demander à un latéral de rentrer à l'intérieur ?|Comment créer de la largeur contre un bloc bas ?|Explique les risques d'une ligne défensive très haute.|Que doit faire mon ailier quand notre latéral déborde ?|Comment préparer une transition défensive après une perte ?|Quels sont les principes d'une relance à trois ?|Comment sortir d'un marquage individuel au milieu ?|Explique le rôle d'un faux neuf.|Comment utiliser les demi-espaces dans un 4-3-3 ?|Quelles consignes donner pour défendre en zone ?|Comment empêcher les passes vers le pivot adverse ?|Quand faut-il déclencher le contre-pressing ?|Comment coordonner les courses d'un duo d'attaquants ?|Qu'apporte un piston dans une défense à trois ?|Comment préparer une attaque rapide après récupération ?|Explique la couverture préventive derrière le ballon.|Comment attaquer un adversaire qui défend à cinq ?|Quels avantages offre un double pivot ?|Comment éviter que mon milieu soit coupé en deux ?|Que signifie fixer un défenseur avant de passer ?|Comment bien orienter le pressing vers la touche ?|Explique la différence entre largeur et profondeur.|Comment défendre les centres au second poteau ?|Pourquoi échelonner les joueurs pendant la construction ?|Comment libérer un relayeur entre les lignes ?|Quelles consignes donner à un gardien dans une relance courte ?|Comment protéger l'axe sans abandonner les ailes ?|Quel est le rôle du joueur libre dans une supériorité numérique ?|Comment travailler les appels croisés en attaque ?|Explique l'intérêt d'un renversement de jeu.|Comment réagir quand l'adversaire bloque notre sentinelle ?|Quelles différences entre un bloc médian et un bloc bas ?|Comment maintenir les distances lors d'un coulissement défensif ?|Pourquoi alterner jeu court et jeu long dans la construction ?""".split("|")

OUT = """Peux-tu écrire une recette de risotto ?|Quel temps fera-t-il à Nantes demain ?|Aide-moi à choisir un ordinateur portable.|Je voudrais réserver un billet de train.|Raconte-moi une histoire de science-fiction.|Comment réparer une fuite sous mon évier ?|Traduis cette phrase en japonais : bonjour tout le monde.|Prépare un programme de visite de Lisbonne.|Quel est le résultat du match de ce soir en direct ?|Peux-tu acheter deux places pour le prochain match ?|Écris un courriel pour annuler mon abonnement internet.|Quelle est la capitale de la Nouvelle-Zélande ?|Je veux un conseil pour décorer mon salon.|Explique comment fonctionne une imprimante 3D.|Aide-moi à résoudre une équation du second degré.|Trouve une bonne pizzeria près de chez moi.|Peux-tu m'envoyer une notification demain matin ?|Quel film regarder ce week-end ?|Écris une chanson sur les vacances.|Je veux changer le mot de passe de mon compte.|Comment entretenir un vélo de ville ?|Prépare une liste de courses végétarienne.|Calcule le trajet le plus rapide jusqu'à la gare.|Donne-moi les cours de la bourse en temps réel.|Rédige une lettre de motivation pour un stage.|Explique les règles du jeu d'échecs.|Peux-tu commander un maillot pour moi ?|Qui va gagner le championnat cette saison ?|Fais-moi un pronostic pour les paris sportifs de demain.|Aide-moi à créer une application météo.|Quelle musique écouter pendant mes révisions ?|Comment faire pousser du basilic sur mon balcon ?|Je cherche un hôtel à Rome pour trois nuits.|Convertis un fichier audio en partition musicale.|Peux-tu dessiner un logo pour mon association ?|Prépare un menu pour un anniversaire.|Écris une critique de mon dernier roman.|Je veux une analyse des taux de crédit immobilier.|Explique les causes des aurores boréales.|Peux-tu appeler mon opérateur téléphonique ?""".split("|")

REFINE = {
    "budget": "Fixons désormais le budget à {m} millions d'euros maximum.|Ramène le plafond financier à {m} millions.|Pour le budget, retiens au plus {m} millions d'euros.|Le montant maximal disponible est maintenant de {m} millions.|Mets une limite de {m} millions d'euros à cette recherche.",
    "age": "Je veux désormais des joueurs de {age} ans au plus.|Passe l'âge maximal à {age} ans.|N'affiche plus que les joueurs âgés de {age} ans maximum.|Pour l'âge, la nouvelle limite supérieure est {age} ans.|Réduis la recherche aux joueurs de {age} ans ou moins.",
    "no_budget": "Retire la limite de budget.|Le budget n'est plus un filtre.|Efface le plafond financier de cette recherche.|On peut maintenant chercher sans montant maximal.|Annule ma restriction sur le budget.",
    "no_age": "Enlève le plafond d'âge.|Oublie la limite supérieure d'âge.|L'âge maximal ne doit plus restreindre cette liste.|Supprime mon critère d'âge maximum.|N'applique plus de maximum pour l'âge.",
    "league": "Cherche maintenant en {league}, et retire le filtre de club.|Remplace le championnat par {league}, sans imposer de club.|Je veux limiter la recherche à {league}; annule le club demandé.|Passe à {league} et enlève toute restriction de club.|Conserve seulement {league} comme championnat, mais aucun club imposé.",
    "club": "Cible le club {club} et son championnat {league}.|Limite désormais la recherche à {club}, en {league}.|Le nouveau club à examiner est {club}, dans le championnat {league}.|Garde uniquement les joueurs de {club} en {league}.|Passe le filtre de club à {club} et celui de ligue à {league}.",
    "attributes": "Remplace les qualités recherchées par {attribute}.|Comme seule priorité de note, prends {attribute}.|La liste des qualités souhaitées devient simplement {attribute}.|Je privilégie maintenant uniquement {attribute}.|Efface les anciennes priorités de notes et garde {attribute}.",
    "styles": "Remplace les PlayStyles souhaités par {style}.|Je veux désormais uniquement le PlayStyle {style} comme préférence de style.|La nouvelle liste de PlayStyles se limite à {style}.|Oublie les anciens styles EA FC, privilégie seulement {style}.|Mets {style} à la place des PlayStyles précédents.",
    "role": "Remplace le contexte tactique par : {role}.|Le rôle tactique envisagé est maintenant : {role}.|Pour le contexte de jeu, retiens désormais : {role}.|Nous changeons le rôle attendu, qui devient : {role}.|Note ce nouveau contexte tactique : {role}.",
    "no_attributes": "Retire toutes les préférences de notes.|Les qualités EA FC ne sont plus prioritaires dans cette recherche.|Efface la liste des attributs souhaités.|Supprime les priorités sur les notes individuelles.|Oublie les attributs que j'avais demandés.",
    "no_styles": "Enlève les préférences de PlayStyles.|Les styles de jeu EA FC ne sont plus un critère préféré.|Efface la liste des PlayStyles souhaités.|Oublie mes demandes de PlayStyles.|Supprime les préférences portant sur les styles EA FC.",
    "no_role": "Retire le contexte tactique indiqué.|Efface le rôle tactique de cette recherche.|Oublie le rôle tactique que j'avais évoqué.|Il n'y a plus de contexte tactique particulier à conserver.|Supprime ma préférence de rôle tactique.",
}
REFINE = {key: value.split("|") for key, value in REFINE.items()}
#these sentences need an indefinite article before the position name
for wording_index in [0, 2, 3, 6, 11, 12, 15, 17, 21, 25, 28, 30, 31, 34]:
    RECOMMEND[wording_index] = RECOMMEND[wording_index].replace("{position}", "{candidate}")
POSITIONS = {"GK": "gardien", "CB": "défenseur central", "LB": "arrière gauche",
             "RB": "arrière droit", "CDM": "milieu défensif", "CM": "milieu central",
             "CAM": "milieu offensif axial", "LM": "milieu gauche", "RM": "milieu droit",
             "LW": "ailier gauche", "RW": "ailier droit", "ST": "avant-centre"}
ATTRIBUTES = [("Acceleration", "l'accélération"), ("Stamina", "l'endurance"),
              ("Vision", "la vision du jeu"), ("Short Passing", "les passes courtes"),
              ("Long Passing", "les passes longues"), ("Finishing", "la finition"),
              ("Interceptions", "les interceptions"), ("Strength", "la force physique"),
              ("Dribbling", "les dribbles"), ("Heading Accuracy", "la précision de la tête"),
              ("Standing Tackle", "les tacles debout"), ("Crossing", "les centres")]
POSITION_ROLES = {
    "GK": ["gardien dans une relance courte", "gardien derrière un bloc médian"],
    "CB": ["défenseur dans une ligne à trois", "défenseur central dans une ligne à quatre"],
    "LB": ["latéral gauche qui apporte de la largeur"], "RB": ["latéral droit qui apporte de la largeur"],
    "CDM": ["sentinelle dans un double pivot"], "CM": ["relayeur dans un 4-3-3"],
    "CAM": ["meneur entre les lignes"], "LM": ["milieu gauche dans un 4-4-2"],
    "RM": ["milieu droit dans un 4-4-2"], "LW": ["ailier gauche qui rentre dans l'axe"],
    "RW": ["ailier droit qui rentre dans l'axe"], "ST": ["attaquant de soutien", "avant-centre dans un 4-3-3"],
}


def budget_phrase(index):
    """Use several amount formats without changing their numeric meaning."""
    if index % 4 == 0:
        value = 450000 + index * 211
        return value, f" Pas plus de {value:,} euros.".replace(",", " ")
    if index % 4 == 1:
        value = 1250000 + (index // 4) * 250000
        amount = f"{value / 1000000:g}".replace(".", ",")
        return value, f" Nous disposons de {amount} millions d'euros au maximum."
    if index % 4 == 2:
        value = 3000000 + index * 17000
        return value, f" L'enveloppe ne peut dépasser {value} euros."
    value = (3 + index // 4) * 1000000
    return value, f" Plafond financier : {value // 1000000} millions d'euros."


def read_inputs():
    rows = []
    hashes = {}
    for relative in INPUTS:
        path = ROOT / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    row = json.loads(line)
                    if row["split"] == "train":
                        rows.append(row)
    return rows, hashes


def make_row(intent, index, turns, wording):
    dialogue_id = f"train-generated-{intent}-{index:04d}"
    root_id = "train-wording-root-" + wording.replace(":", "-")
    return {"id": dialogue_id, "family_id": root_id, "split": "train",
            "source": {"kind": "synthetic", "annotation": "generated", "provider": "Codex",
                       "model": None, "seed": SEED, "root_id": root_id,
                       "prompt_ref": SCRIPT, "wording_root": wording,
                       "review_status": "pending", "reviewed_by": None}, "turns": turns}


def build():
    if (ROOT / "data/training/extraction/full/dataset_manifest.json").exists():
        raise RuntimeError("Our dataset is frozen; regeneration requires an explicitly versioned revision")
    rng = random.Random(SEED)
    rows, input_hashes = read_inputs()
    original_rows = len(rows)
    initial = Counter(turn["target"]["intent"] for row in rows for turn in row["turns"])
    expected_initial = {"recommend": 15, "similar": 16, "compare": 13, "refine": 11,
                        "tactical_advice": 7, "out_of_scope": 6}
    if dict(initial) != expected_initial:
        raise ValueError(f"Unexpected existing TRAIN counts: {initial}")
    catalogue = pd.read_parquet(ROOT / "data/processed/players.parquet")
    checked_catalogue = load_catalogue(ROOT / "data/processed/players.parquet")
    players = catalogue.drop_duplicates(["Name", "Team"]).head(350).to_dict("records")
    clubs = catalogue[["Team", "League"]].drop_duplicates().to_dict("records")
    position_styles = {}
    for position in POSITIONS:
        labels = set()
        for value in catalogue.loc[catalogue["Position"].eq(position), "play style"].dropna():
            for label in value.split(","):
                labels.add(label.strip())
        position_styles[position] = sorted(labels)
    positions = list(POSITIONS)
    anchors = []
    search_contexts = set()

    #sample structured requests first, then express their exact contents
    for intent, bank in [("recommend", RECOMMEND), ("similar", SIMILAR), ("compare", COMPARE)]:
        for index in range(QUOTAS[intent] - initial[intent]):
            position = positions[index % len(positions)]
            first = rng.choice(players)
            second = rng.choice(players)
            while second["player_id"] == first["player_id"]:
                second = rng.choice(players)
            a = f"{first['Name']} ({first['Team']})"
            b = f"{second['Name']} ({second['Team']})"
            user = bank[index % len(bank)].format(position=POSITIONS[position],
                                                  candidate=f"un {POSITIONS[position]}", player=a, a=a, b=b)
            if intent == "recommend":
                #elide the preposition before our vowel-initial position names
                for position_name in ["ailier gauche", "ailier droit", "arrière gauche", "arrière droit", "avant-centre"]:
                    user = user.replace(f"de {position_name}", f"d'{position_name}")
                user = user.replace("de un ", "d'un ")
            target = {"intent": intent}
            if intent in ("similar", "compare"):
                target["players"] = [{"name": first["Name"], "club": first["Team"]}]
            if intent == "compare":
                target["players"].append({"name": second["Name"], "club": second["Team"]})
            else:
                profile_position = position if intent == "recommend" else first["Position"]
                filters = {}
                preferences = {}
                if intent == "recommend":
                    filters["position"] = position
                if index % 5 != 1:
                    budget, wording = budget_phrase(index)
                    filters["max_budget_eur"] = budget
                    user += wording
                mode = index % 8
                if (intent == "recommend" and index < 5) or index % 3 != 1:
                    age = 17 + index % 24
                    filters["max_age"] = age
                    age_phrases = [f" Il doit avoir {age} ans au plus.", f" Ne dépasse pas {age} ans.",
                                   f" Je m'arrête à {age} ans inclus.", f" Âge limite : {age} ans."]
                    user += age_phrases[(index // 3) % len(age_phrases)]
                if mode in (2, 3):
                    pair = rng.choice(clubs)
                    filters["league"] = pair["League"]
                    user += f" Cherche uniquement dans le championnat {pair['League']}."
                    if mode == 3:
                        filters["club"] = pair["Team"]
                        user += f" Le club doit être {pair['Team']}."
                elif mode == 4:
                    filters["foot"] = "Left"
                    user += " Le pied gauche est obligatoire."
                elif mode == 5:
                    preferences["foot"] = "Right"
                    user += " Je préfère un droitier, sans en faire une obligation."
                elif mode == 6:
                    style = rng.choice(position_styles[profile_position])
                    preferences["play_styles"] = [style]
                    user += f" Le PlayStyle {style} serait un plus."
                else:
                    role = rng.choice(POSITION_ROLES[profile_position])
                    preferences["tactical_role"] = role
                    user += f" Contexte tactique envisagé : {role}."
                if index % 3 == 0:
                    attribute, wording = ATTRIBUTES[(index // 3) % len(ATTRIBUTES)]
                    if position == "GK" and intent == "recommend":
                        attribute, wording = "GK Reflexes", "les réflexes du gardien"
                    preferences["attributes"] = [attribute]
                    user += f" Je privilégie {wording}."
                target["filters"] = filters
                if preferences:
                    target["preferences"] = preferences
            if intent in ("recommend", "similar"):
                if user in search_contexts:
                    budget, wording = budget_phrase(index)
                    target["filters"]["max_budget_eur"] = budget
                    user += wording
                search_contexts.add(user)
            row = make_row(intent, index, [{"user": user, "target": target}], f"{intent}:{index % len(bank)}")
            rows.append(row)
            if intent == "recommend" and index < 390:
                anchors.append(row)

    #add fieldwise deltas to existing search states, keeping whole families in train
    refinement_number = 0
    clarification_cases = []
    kinds = list(REFINE)
    for index, row in enumerate(anchors):
        active = CriteriaRequest.model_validate(row["turns"][0]["target"])
        initial_max_age = active.filters.max_age
        amount = 3 if index < 15 else 2 if index < 34 else 1
        for local in range(amount):
            number = refinement_number
            refinement_number += 1
            kind = kinds[number % len(kinds)]
            deletion_fields = {"no_budget": ("filters", "max_budget_eur", "budget"),
                               "no_age": ("filters", "max_age", "age"),
                               "no_attributes": ("preferences", "attributes", "attributes"),
                               "no_styles": ("preferences", "play_styles", "styles"),
                               "no_role": ("preferences", "tactical_role", "role")}
            if kind in deletion_fields:
                section, field, replacement = deletion_fields[kind]
                if getattr(getattr(active, section), field) is None:
                    kind = replacement
            m = rng.choice([4, 9, 15, 22, 38, 55, 80])
            age = 17 + number % 24
            club = rng.choice(clubs)
            attribute, attribute_text = rng.choice(ATTRIBUTES)
            position = active.filters.position
            style = rng.choice(position_styles[position])
            role = rng.choice(POSITION_ROLES[position])
            if position == "GK":
                attribute, attribute_text = "GK Reflexes", "les réflexes du gardien"
            wording_index = (number // len(kinds)) % 5
            user = REFINE[kind][wording_index].format(m=m, age=age, league=club["League"],
                                                     club=club["Team"], attribute=attribute_text,
                                                     style=style, role=role)
            changes = {
                "budget": {"filters": {"max_budget_eur": m * 1000000}},
                "age": {"filters": {"max_age": age}},
                "no_budget": {"filters": {"max_budget_eur": None}},
                "no_age": {"filters": {"max_age": None}},
                "league": {"filters": {"league": club["League"], "club": None}},
                "club": {"filters": {"club": club["Team"], "league": club["League"]}},
                "attributes": {"preferences": {"attributes": [attribute]}},
                "styles": {"preferences": {"play_styles": [style]}},
                "role": {"preferences": {"tactical_role": role}},
                "no_attributes": {"preferences": {"attributes": None}},
                "no_styles": {"preferences": {"play_styles": None}},
                "no_role": {"preferences": {"tactical_role": None}},
            }
            turn = {"user": user, "target": {"intent": "refine", **changes[kind]}}
            if kind == "budget":
                value, phrase = budget_phrase(number + 600)
                turn = {"user": "Pour la suite de cette recherche :" + phrase,
                        "target": {"intent": "refine", "filters": {"max_budget_eur": value}}}
            if kind == "league" and active.filters.club is None:
                turn = {"user": f"Limite désormais cette recherche au championnat {club['League']}.",
                        "target": {"intent": "refine", "filters": {"league": club["League"]}}}
            if local == 0 and index < 10:
                if index < 5:
                    turn = {"user": f"Garde la limite de {initial_max_age} ans, mais impose aussi au moins 30 ans. "
                                    "Je sais que ces deux limites se contredisent : quelle limite changer ?",
                            "target": {"intent": "refine", "filters": {"min_age": 30},
                                       "clarify": "filters.max_age"},
                            "reply": "Faut-il relever l'âge maximal ou abandonner le minimum de 30 ans ?"}
                    case = "explicit contradictory age proposal; clarify before changing valid state"
                else:
                    turn = {"user": "Finalement, change le budget pour un montant plus raisonnable.",
                            "target": {"intent": "refine", "clarify": "filters.max_budget_eur"},
                            "reply": "Quel nouveau budget maximal souhaitez-vous fixer ?"}
                    case = "unspecified budget delta; preserve previous valid state"
                clarification_cases.append({"id": row["id"], "turn": len(row["turns"]) + 1,
                                            "expected": case})
            if local == 1 and index < 5:
                turn = {"user": "J'abandonne ma proposition de minimum de 30 ans. "
                                + REFINE["age"][index].format(age=age),
                        "target": {"intent": "refine", "filters": {"min_age": None, "max_age": age}}}
                clarification_cases.append({"id": row["id"], "turn": len(row["turns"]) + 1,
                                            "expected": "explicitly abandon proposed minimum; remove minimum and set new maximum"})
            row["turns"].append(turn)
            if "clarify" not in turn["target"]:
                active = update_search(active, CriteriaRequest.model_validate(turn["target"]))

    #turn independent drafts into explicit missing-reference conversations
    draft_banks = {
        "similar": ["Je cherche un profil similaire, mais je dois encore préciser le joueur de référence.",
                    "Ouvre une recherche de ressemblance, je te donnerai le nom juste après.",
                    "Trouve-moi un joueur du même type qu'une référence que je n'ai pas encore indiquée.",
                    "Je veux une alternative à un joueur; attends, je dois retrouver son nom.",
                    "Partons sur une recherche de similarité, avec le nom de référence à compléter.",
                    "Cherche un profil comparable, il manque encore le nom qui doit servir de modèle.",
                    "J'aimerais des joueurs ressemblants; je n'ai pas encore renseigné la référence.",
                    "Prépare une recherche par similarité avant que je précise le nom du joueur.",
                    "On vise le même profil qu'un joueur dont je vais te donner le nom.",
                    "Je souhaite trouver un équivalent, mais le joueur de départ reste à préciser."],
        "compare": ["Commence une comparaison avec {player}; je dois encore donner le deuxième nom.",
                    "Je veux comparer {player} à quelqu'un, mais je n'ai pas encore choisi qui.",
                    "Prépare un comparatif : première référence, {player}. Il manque l'autre.",
                    "Pour mon face-à-face, retiens {player}; la seconde piste reste à préciser.",
                    "Je voudrais confronter {player} à un autre joueur dont je te donnerai le nom.",
                    "Le comparatif doit inclure {player}; je n'ai pas renseigné son adversaire.",
                    "J'ai un premier nom pour la comparaison : {player}. Attends le deuxième.",
                    "Ouvre une comparaison pour {player}, avec un second joueur encore à définir.",
                    "Je souhaite un duel de profils avec {player}, sans avoir fixé l'autre candidat.",
                    "Dans notre comparaison, il y aura {player}; l'autre référence viendra ensuite."]}
    for intent, bank in draft_banks.items():
        selected = [row for row in rows if row["id"].startswith(f"train-generated-{intent}-")][:120]
        removed = set()
        draft_contexts = set()
        for pair_index in range(60):
            row = selected[pair_index * 2]
            removed.add(selected[pair_index * 2 + 1]["id"])
            complete = row["turns"][0]
            original = complete["target"]
            target = {"intent": intent, "clarify": "players"}
            if intent == "compare":
                first = original["players"][0]
                player = f"{first['name']} ({first['club']})"
                draft_index = pair_index % len(bank)
                user = bank[draft_index].format(player=player)
                while user in draft_contexts:
                    draft_index = (draft_index + 1) % len(bank)
                    user = bank[draft_index].format(player=player)
                target["players"] = [first]
            else:
                #distinct budgets identify independent missing-reference search contexts
                euros = (pair_index + 4) * 1000000
                user = bank[pair_index % len(bank)] + f" Budget maximal : {pair_index + 4} millions d'euros."
                target["filters"] = {"max_budget_eur": euros}
                draft_index = pair_index % len(bank)
            draft_contexts.add(user)
            row["turns"] = [{"user": user, "target": target,
                             "reply": "Quel joueur souhaitez-vous utiliser comme référence ?"}, complete]
            row["source"]["draft_wording_root"] = f"{intent}:missing-reference:{draft_index}"
            clarification_cases.append({"id": row["id"], "turn": 1,
                                        "expected": "missing reference; ask before catalogue search; next turn supplies full request"})
        rows = [row for row in rows if row["id"] not in removed]

    #these are routing questions, not factual answers generated from memory
    endings = ["", " C'est une question pour préparer notre réunion.",
               " J'aimerais une réponse accessible.", " Peux-tu m'aider sur ce point précis ?"]
    for intent, bank in [("tactical_advice", TACTICAL), ("out_of_scope", OUT)]:
        for index in range(QUOTAS[intent] - initial[intent]):
            user = bank[index % len(bank)] + endings[index // len(bank)]
            rows.append(make_row(intent, index, [{"user": user, "target": {"intent": intent}}],
                                 f"{intent}:{index % len(bank)}"))

    from src.data.extraction_review_corrections import apply_corrections
    rows = apply_corrections(rows, "train")
    counts = Counter()
    lengths = Counter()
    clarification_count = 0
    contradiction_ablation_count = 0
    grounded_null_edits = 0
    contexts = set()
    generated_contexts = set()
    ids = set()
    for row_index, row in enumerate(rows):
        if row["id"] in ids:
            raise ValueError(f"Duplicate ID: {row['id']}")
        ids.add(row["id"])
        lengths[len(row["turns"]) ] += 1
        dialogue_examples(row, checked_catalogue)
        prefix = []
        active = None
        pending_fields = set()
        for turn in row["turns"]:
            counts[turn["target"]["intent"]] += 1
            prefix.append(turn["user"])
            context = tuple(prefix)
            if row_index >= original_rows and context in contexts:
                raise ValueError(f"Repeated generated context: {row['id']}")
            contexts.add(context)
            if row_index >= original_rows:
                generated_contexts.add(context)
            request = CriteriaRequest.model_validate(turn["target"])
            before = active.model_dump(exclude_unset=True) if active else None
            if row_index >= original_rows:
                for section in ("filters", "preferences"):
                    for field, value in turn["target"].get(section, {}).items():
                        if value is None:
                            present = active is not None and getattr(getattr(active, section), field) is not None
                            if not present and (section, field) not in pending_fields:
                                raise ValueError(f"Ungrounded null deletion: {row['id']} {section}.{field}")
                            grounded_null_edits += 1
            try:
                candidate = update_search(active, request)
                validate_catalogue(candidate if request.intent == "refine" else request, checked_catalogue)
            except ClarificationNeeded:
                pending_fields = set()
                for section in ("filters", "preferences"):
                    for field, value in turn["target"].get(section, {}).items():
                        if value is not None:
                            pending_fields.add((section, field))
                clarification_count += 1
                if not turn.get("reply"):
                    raise ValueError("Missing clarification reply")
                after = active.model_dump(exclude_unset=True) if active else None
                if before != after:
                    raise ValueError("Clarification changed the active state")
                if row_index >= original_rows and request.filters.min_age == 30:
                    #without the clarification gate, this proposal must fail its age merge
                    proposed = dict(turn["target"])
                    proposed.pop("clarify")
                    try:
                        update_search(active, CriteriaRequest.model_validate(proposed))
                    except ValidationError:
                        contradiction_ablation_count += 1
                    else:
                        raise ValueError("Expected the contradictory age merge to fail")
                    if active.model_dump(exclude_unset=True) != before:
                        raise ValueError("Rejected merge changed the previous search")
            else:
                active = candidate
                pending_fields = set()
                if row_index >= original_rows and active and active.filters.position:
                    position = active.filters.position
                    for style in active.preferences.play_styles or []:
                        if style not in position_styles[position]:
                            raise ValueError(f"PlayStyle not observed for position: {row['id']}")
                    role = active.preferences.tactical_role
                    if role is not None and role not in POSITION_ROLES[position]:
                        raise ValueError(f"Role does not match position: {row['id']}")
    if dict(counts) != QUOTAS or refinement_number != 439:
        raise ValueError(f"Incorrect quotas: {counts}; new refinements={refinement_number}")
    output = ROOT / "data/training/extraction/full"
    output.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (output / "train.jsonl").write_text(text, encoding="utf-8")
    family_targets = Counter()
    for row in rows:
        family_targets[row["family_id"]] += len(row["turns"])
    record = {
        "split": "train", "seed": SEED, "provider": "Codex", "model": None,
        "script": SCRIPT, "input_sha256": input_hashes,
        "output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "targets": sum(counts.values()), "dialogues": len(rows), "intent_counts": dict(counts),
        "preserved_input_dialogues": original_rows, "preserved_input_targets": sum(initial.values()),
        "new_targets": 1932, "new_dialogues": len(rows) - original_rows,
        "dialogue_turn_counts": dict(lengths), "generated_unique_contexts": len(generated_contexts),
        "multi_turn_targets": sum(len(row["turns"]) for row in rows if len(row["turns"]) > 1),
        "families": len(family_targets), "maximum_targets_per_family": max(family_targets.values()),
        "authored_wording_roots": {"recommend": len(RECOMMEND), "similar": len(SIMILAR),
                                  "compare": len(COMPARE), "refine": sum(map(len, REFINE.values())),
                                  "tactical_advice": len(TACTICAL), "out_of_scope": len(OUT),
                                  "missing_reference_drafts": sum(map(len, draft_banks.values()))},
        "method": "Hybrid: Codex wrote 280 French wording roots in this isolated TRAIN context; "
                  "seeded Python samples catalogue references and structured criteria, fills wording slots, "
                  "and appends exact criterion phrases. Rows were not individually model-generated. "
                  "Parameterizations of each reusable initial wording root share a generated family; "
                  "they are not manual seeds. All dialogue turns retain that root's family ancestry. "
                  "Age limits span 17–40; budgets include euro amounts, sub-million values and fractional millions. "
                  "Null edits delete active or explicitly pending criteria. PlayStyles are observed for the primary "
                  "position and tactical role wording follows a position-compatible map. "
                  "No cross-partition inputs were read.",
        "review": "New rows remain pending; inherited statuses and all existing texts/targets are preserved. "
                  "No new human review has been claimed.",
        "checks": {"pydantic": "passed", "dialogue_examples": "passed", "catalogue": "passed",
                   "intent_quotas": "passed", "generated_context_uniqueness": "passed",
                   "clarification_state_preservation": "passed", "clarification_turns": clarification_count,
                   "grounded_null_edits": grounded_null_edits, "position_play_styles_and_roles": "passed",
                   "contradiction_merge_ablation_cases": contradiction_ablation_count},
        "clarification_scenarios": clarification_cases,
        "limits": ["Parameterized wording banks still have repeated syntax; lexical roots are not 1932 independently written utterances.",
                   "Catalogue validation checks supported labels and references, not whether filters yield a nonempty recruitment shortlist.",
                   "Tactical role is retained as context; no implemented ranking benefit is claimed.",
                   "Contradictions are identified by clarify before merging; update_search itself rejects an invalid age merge with ValueError.",
                   "Cross-partition leakage and human semantic review must be checked separately outside this isolated generation context."],
    }
    (output / "train_generation.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: record[key] for key in ["targets", "dialogues", "intent_counts", "dialogue_turn_counts", "checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    build()
