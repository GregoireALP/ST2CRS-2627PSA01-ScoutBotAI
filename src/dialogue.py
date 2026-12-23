"""Run a dialogue turn and keep the coach's active search and visible history."""

import json
import re
from typing import Callable
from functools import lru_cache

import pandas as pd
from pydantic import ValidationError

from src.archetypes import FEATURES, GROUPS, get_archetypes, load_archetypes
from src.criteria_schema import (CLUB_ALIASES, LEAGUE_ALIASES, PLAYER_ALIASES, ClarificationNeeded, CriteriaRequest,
                                 PlayerReference, resolve_label, resolve_player,
                                 update_search, validate_catalogue, matches_play_style)
from src.data.join_players import normalize_text
from src.extraction_pilot import SYSTEM_PROMPT
from src.extraction_hybrid import (ATTRIBUTES, FOOT_PATTERNS, STRICT_FOOT, POSITIONS, budget_bounds,
                                   attribute_mentions, catalogue_mentions, hybrid_output, numeric_filters, mentions)
from src.recommender import (GK_ATTRIBUTES, SUMMARY_ATTRIBUTES, can_play, compare_players,
                             recommend_players, similar_players, split_positions)
from src.tactical_rag import POSITION_LABELS, load_cards, load_search_terms

Extractor = Callable[[list[dict]], str]
QUESTIONS = {
    "filters.position": "Quel poste précis recherchez-vous ?",
    "filters.min_age": "Quel âge minimum souhaitez-vous ?",
    "filters.max_age": "Quel âge maximum souhaitez-vous ?",
    "filters.max_budget_eur": "Quel est votre budget maximum, en euros ?",
    "filters.foot": "Quel pied fort exigez-vous, gauche ou droit ?",
    "filters.league": "Pouvez-vous préciser le championnat ?",
    "filters.club": "Pouvez-vous préciser le club ?",
    "preferences.foot": "Quel pied fort préférez-vous, gauche ou droit ?",
    "preferences.attributes": "Quelles qualités sont prioritaires pour vous ? Par exemple : vitesse, finition, dribble, vision, jeu de tête ou endurance.",
    "preferences.play_styles": "Quel PlayStyle recherchez-vous ?",
    "preferences.tactical_role": "Quel rôle tactique envisagez-vous ?",
    "players": "Quel joueur souhaitez-vous utiliser comme référence ?",
    "search": "Quelle recherche souhaitez-vous modifier ? Décrivez le joueur recherché.",
}
NOT_UNDERSTOOD = "Je n'ai pas bien compris votre demande. Pouvez-vous la reformuler ?"
OUT_OF_SCOPE = "Je peux vous aider à recruter, comparer des joueurs, trouver des profils similaires et discuter de tactique footballistique."
TACTICAL = "La recherche tactique est indisponible pour le moment."
INCONSISTENT = "Ces critères sont incompatibles. Pouvez-vous préciser ce que vous voulez changer ?"
NO_RESULT = "Aucun joueur ne correspond à ces critères. Souhaitez-vous assouplir l'âge, le budget ou le poste ?"
NO_PASSAGE = "Je n'ai pas trouvé de fiche suffisamment pertinente. Pouvez-vous préciser le rôle, la formation ou le principe de jeu ?"
PREFERENCE_SKIPPED = "Je n'ai pas reconnu cette préférence, voici une sélection selon vos autres critères. Vous pourrez l'ajouter ensuite, par exemple « Je préfère la vitesse et la finition »."
VALUE_NOTE = "Valeurs marchandes estimées par Transfermarkt au 27 septembre 2024. Les notes EA FC sont des évaluations de scouting."
DATA_NOTES = (
    VALUE_NOTE,
    "Les fiches tactiques donnent des repères généraux. Le catalogue ne confirme pas leur application réelle par les joueurs.",
)
FOOT = {"Left": "gauche", "Right": "droit"}
POSITIONS_FR = {**POSITION_LABELS, "CB": "défenseur central", "LB": "latéral gauche",
                "RB": "latéral droit", "CDM": "milieu défensif", "CAM": "milieu offensif",
                "LM": "milieu gauche", "RM": "milieu droit"}
ARCHETYPES = {
    "General centre-back": "défenseur central généraliste", "General full-back": "latéral généraliste",
    "Creative midfielder": "milieu créatif", "Defensive midfielder": "milieu défensif",
    "Attack-oriented wide player": "joueur de couloir à orientation offensive",
    "Defensive-support wide player": "joueur de couloir à orientation défensive",
    "General striker": "attaquant généraliste", "General goalkeeper": "gardien généraliste",
}
LABELS = {
    "PAC": "vitesse", "SHO": "tir", "PAS": "passe", "DRI": "dribble", "DEF": "défense", "PHY": "physique",
    "Acceleration": "accélération", "Sprint Speed": "vitesse de pointe", "Positioning": "placement offensif",
    "Finishing": "finition", "Shot Power": "puissance de frappe", "Long Shots": "tirs de loin", "Volleys": "reprises de volée",
    "Penalties": "penalties", "Vision": "vision", "Crossing": "centres", "Free Kick Accuracy": "coups francs",
    "Short Passing": "passes courtes", "Long Passing": "passes longues", "Curve": "effet", "Dribbling": "dribble",
    "Agility": "agilité", "Balance": "équilibre", "Reactions": "réactivité", "Ball Control": "contrôle de balle",
    "Composure": "sang-froid", "Interceptions": "interceptions", "Heading Accuracy": "jeu de tête",
    "Def Awareness": "placement défensif", "Standing Tackle": "tacles debout", "Sliding Tackle": "tacles glissés",
    "Jumping": "détente", "Stamina": "endurance", "Strength": "force", "Aggression": "agressivité",
    "GK Diving": "plongeons", "GK Handling": "prises de balle", "GK Kicking": "jeu au pied",
    "GK Positioning": "placement du gardien", "GK Reflexes": "réflexes", "OVR": "note générale",
}
#a comparison or explicit rating question can use the names of the aggregate EA FC ratings
RATING_ATTRIBUTES = {**ATTRIBUTES, "PAS": ATTRIBUTES["PAS"] + r"|passes?",
                     "DEF": ATTRIBUTES["DEF"] + r"|defense", "PHY": ATTRIBUTES["PHY"] + r"|physique"}
#descriptive proxies for qualities mentioned in the tactical cards
TACTICAL_ATTRIBUTES = {
    "T01": ["GK Kicking"], "T02": ["Short Passing", "Long Passing", "Ball Control"],
    "T03": ["Sprint Speed", "Def Awareness"], "T05": ["Crossing", "Stamina"],
    "T06": ["Vision", "Ball Control", "Short Passing"], "T08": ["Def Awareness", "Interceptions", "Short Passing"],
    "T09": ["Vision", "Long Passing"], "T10": ["Stamina", "Short Passing"],
    "T13": ["Dribbling", "Finishing"], "T14": ["Ball Control", "Short Passing"],
    "T22": ["Stamina", "Reactions"], "T25": ["Reactions", "Stamina"],
}


def new_state():
    """Keep JSON extraction history separate from the conversation shown to the coach."""
    return {"messages": [], "history": [], "search": None, "pending": None,
            "pending_field": None, "compare_draft": None, "last_ids": [],
            "comparison_ids": [], "focus_id": None, "fact_question": "", "conflict_bounds": {},
            "search_text": "", "pending_text": "", "tactical_text": "",
            "tactical_pending": False, "tactical_ids": [], "tactical_sources": []}


def format_value(value):
    if pd.isna(value):
        return "valeur inconnue"
    if value < 1_000_000:
        return f"{value:,.0f} €".replace(",", " ")
    return f"{value / 1_000_000:g} M€".replace(".", ",")


def rating(value):
    return "non renseigné" if pd.isna(value) else f"{value:.0f}/100"


def profile_description(profiles):
    #a single-component group adds no distinction between players at the same position
    if profiles is None or len(profiles) < 2:
        return ""
    first = profiles.iloc[0]
    label = ARCHETYPES.get(first["archetype"], first["archetype"])
    if first["probability"] < 0.6:
        return "un profil aux tendances mixtes"
    return f"un profil de {label}"


#position-specific scouting notes used for explanations only
ROLE_ATTRIBUTES = {
    "Centre-backs": ["Def Awareness", "Standing Tackle", "Long Passing", "Heading Accuracy", "Strength"],
    "Full-backs": ["Stamina", "Crossing", "Sprint Speed", "Standing Tackle", "Short Passing"],
    "Central midfielders": ["Vision", "Short Passing", "Long Passing", "Ball Control", "Dribbling", "Interceptions", "Stamina"],
    "Wide attackers": ["Sprint Speed", "Dribbling", "Crossing", "Ball Control", "Finishing"],
    "Strikers": ["Finishing", "Positioning", "Sprint Speed", "Ball Control", "Heading Accuracy", "Strength"],
    "Goalkeepers": GK_ATTRIBUTES,
}


def position_group(position):
    return next(group for group, positions in GROUPS.items() if position in positions)


def recommendation_explanations(results, request, profiles, reference, details):
    """Describe the ranking with catalogue values, without changing its computation."""
    explanations = {}
    wanted = request.filters.position
    if wanted is None and reference is not None:
        wanted = reference["Position"]
    for _, row in results.iterrows():
        player_id = int(row["player_id"])
        player = details.loc[details["player_id"].eq(player_id)].iloc[0] if details is not None else row
        attributes = list(request.preferences.attributes or [])
        notes = []
        if reference is not None:
            relevant = ROLE_ATTRIBUTES[position_group(wanted)]
            #prefer relevant strong shared qualities over small gaps in unrelated ratings
            available = [a for a in relevant if pd.notna(player[a]) and pd.notna(reference[a])]
            available.sort(key=lambda a: min(player[a], reference[a]) - abs(player[a] - reference[a]), reverse=True)
            selected = list(dict.fromkeys(attributes + available[:3]))
            qualities = []
            for a in selected:
                if pd.notna(reference[a]):
                    qualities.append(f"{LABELS[a]} {rating(player[a])} ({reference['Name']} : {rating(reference[a])})")
                else:
                    qualities.append(f"{LABELS[a]} {rating(player[a])}")
            if available:
                nearest = min(available[:3], key=lambda a: abs(player[a] - reference[a]))
                notes.append(f"Profil proche notamment en {LABELS[nearest]}.")
        else:
            selected = attributes or ["OVR"]
            qualities = [f"{LABELS[a]} {rating(player[a])}" for a in selected]
            if attributes:
                strongest = max(attributes, key=lambda a: row.get(a + " pct", 0))
                percentile = row.get(strongest + " pct")
                if pd.notna(percentile):
                    if percentile >= 90:
                        notes.append(f"Parmi les 10 % les mieux notés à son poste en {LABELS[strongest]}.")
                    elif percentile >= 75:
                        notes.append(f"Parmi les 25 % les mieux notés à son poste en {LABELS[strongest]}.")
                    elif percentile > 50:
                        notes.append(f"Au-dessus de la médiane de son poste en {LABELS[strongest]}.")
                    else:
                        notes.append("Sa note générale contribue aussi à son classement.")
            else:
                notes.append("Sélection selon la note générale et vos critères.")
        #enrich only the recommendation card with a fixed position-specific set of ratings
        display_attributes = selected
        if reference is None:
            group = position_group(wanted or player["Position"])
            relevant = list(dict.fromkeys(ROLE_ATTRIBUTES[group] + FEATURES[group]))
            requested_labels = {LABELS[a] for a in attributes}
            complementary = [a for a in relevant if a in player.index and LABELS[a] not in requested_labels][:6]
            display_attributes = list(dict.fromkeys(attributes + complementary))
        #keep the selected ratings available for the interface without parsing the terminal text
        attribute_ratings = [
            {"attribute": a, "label": LABELS[a], "value": player[a],
             "reference": reference[a] if reference is not None else None, "requested": a in attributes}
            for a in display_attributes if a != "OVR"
        ]
        play_styles = []
        for style in request.preferences.play_styles or []:
            status = "présent" if matches_play_style(style, player["play style"]) else "non confirmé"
            play_styles.append(f"PlayStyle {style} {status}")
        qualities.extend(play_styles)
        if request.preferences.foot and player["Preferred foot"] != request.preferences.foot:
            notes.append("Pied différent de votre préférence.")
        if row["warning"]:
            notes.append("budget non vérifiable, à confirmer.")
        alternate = ""
        if wanted and row["Position"] != wanted:
            alternate = f"Peut aussi jouer {POSITIONS_FR.get(wanted, wanted)}."
        description = profile_description(profiles.get(player_id))
        if description:
            notes.append(f"Tendance : {description}.")
        explanations[player_id] = {"qualities": qualities, "notes": notes, "alternate": alternate,
                                   "attribute_ratings": attribute_ratings, "play_styles": play_styles}
    return explanations


def recommendation_summary(results, request, reference):
    if results.empty:
        return NO_RESULT
    lines = [f"Voici les profils les plus proches de {reference['Name']} ({reference['Team']})." if reference is not None
             else "Voici ma sélection, classée selon vos critères."]
    if reference is not None:
        lines.append("La similarité porte sur l'ensemble des notes détaillées. Les qualités affichées illustrent la comparaison.")
        if request.filters.position and request.filters.position != reference["Position"]:
            lines.append(f"Je conserve le poste recherché de {POSITIONS_FR[request.filters.position]} pour cette sélection.")
        if len(results) > 1:
            low, high = results["similarity"].min(), results["similarity"].max()
            interval = f"{low:g} % à {high:g} %".replace(".", ",")
            lines.append(f"Les similarités vont de {interval}. Les profils les moins proches sont à examiner avec davantage d'attention.")
        if request.preferences.foot:
            lines.append("La préférence de pied départage les profils de similarité égale.")
        if request.preferences.play_styles:
            lines.append("Les PlayStyles souhaités servent de repères de lecture.")
    if request.preferences.tactical_role:
        lines.append("Le rôle souhaité oriente le conseil tactique. La sélection suit vos autres critères.")
    return " ".join(lines)


def recommendation_reply(results, request, profiles, reference=None, details=None, explanations=None):
    if results.empty:
        return NO_RESULT
    if explanations is None:
        explanations = recommendation_explanations(results, request, profiles, reference, details)
    lines = [recommendation_summary(results, request, reference), ""]
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        info = explanations[int(row["player_id"])]
        position = POSITIONS_FR.get(row["Position"], row["Position"])
        score = (f"Similarité avec {reference['Name']} {row['similarity']} %" if reference is not None
                 else f"Score de recommandation {row['score']}/100")
        lines.append(f"{rank}. {row['Name']} ({row['Team']}, {position}, {row['Age']} ans, "
                     f"{format_value(row['market_value_ref_eur'])}, pied {FOOT.get(row['Preferred foot'], 'inconnu')}) - {score}. "
                     + ", ".join(info["qualities"]) + ". " + " ".join([*info["notes"], info["alternate"]]).strip())
    return "\n".join(lines)


def comparison_summary(details, active_search=None, shortlist=None, requested_attributes=None):
    """Summarise measured differences and recall the existing ranking when relevant."""
    first, second = details.iloc[0], details.iloc[1]
    sentences = []
    names = {row["player_id"]: row["Name"] if first["Name"] != second["Name"] else f"{row['Name']} ({row['Team']})"
             for _, row in details.iterrows()}
    leader = None
    if shortlist and not requested_attributes:
        leader = min(details["player_id"].tolist(), key=shortlist.index)
        sentences.append(f"{names[leader]} est le mieux placé des deux dans votre sélection précédente.")
    attributes = list(requested_attributes or (active_search.preferences.attributes or [] if active_search else []))
    if not attributes and (first["Position"] == "GK") == (second["Position"] == "GK"):
        common = ROLE_ATTRIBUTES[position_group(first["Position"])]
        attributes = [a for a in common if pd.notna(first[a]) and pd.notna(second[a])]
        attributes.sort(key=lambda a: abs(first[a] - second[a]), reverse=True)
    #also give one useful contrasting attacking or defensive quality if available
    extras = SUMMARY_ATTRIBUTES if first["Position"] != "GK" and second["Position"] != "GK" else []
    if active_search and active_search.filters.position == "ST":
        extras = ["SHO", "DRI", "PHY", "PAS", "PAC"]
    if attributes and extras and not requested_attributes:
        extras = [a for a in extras if a not in attributes and pd.notna(first[a]) and pd.notna(second[a])]
        if not active_search or active_search.filters.position != "ST":
            extras.sort(key=lambda a: abs(first[a] - second[a]), reverse=True)
        attributes = attributes + extras[:1]
    advantages = {}
    compared_attributes = attributes if requested_attributes else attributes[:3]
    for a in compared_attributes:
        if pd.notna(first[a]) and pd.notna(second[a]) and first[a] != second[a]:
            best, other = (first, second) if first[a] > second[a] else (second, first)
            advantages.setdefault(best["player_id"], []).append(f"{LABELS[a]} ({best[a]:.0f} contre {other[a]:.0f})")
        elif requested_attributes:
            if pd.notna(first[a]) and pd.notna(second[a]):
                sentences.append(f"Même note en {LABELS[a]} ({first[a]:.0f}/100).")
            else:
                sentences.append(f"La note de {LABELS[a]} est manquante pour au moins un joueur.")
    previous = leader
    for player_id, qualities in advantages.items():
        name = "Il" if player_id == previous else names[player_id]
        sentences.append(f"{name} se distingue en " + " et en ".join(qualities) + ".")
        previous = player_id
    v1, v2 = first["market_value_ref_eur"], second["market_value_ref_eur"]
    if not requested_attributes and pd.notna(v1) and pd.notna(v2) and v1 != v2:
        best = first if v1 < v2 else second
        name = "Il" if best["player_id"] == previous else names[best["player_id"]]
        sentences.append(f"{name} est estimé moins cher ({format_value(best['market_value_ref_eur'])}).")
    if not requested_attributes and active_search and active_search.preferences.foot and first["Preferred foot"] != second["Preferred foot"]:
        for row in (first, second):
            if row["Preferred foot"] == active_search.preferences.foot:
                sentences.append(f"{names[row['player_id']]} correspond à votre préférence de pied.")
    return " ".join(sentences) or "Le choix dépend des qualités que vous souhaitez privilégier.", compared_attributes


def compare_reply(table, profiles, ids, attributes):
    first, second = table.columns
    lines = [f"Comparons {first} et {second}.", ""]
    for label in ["Position", "Age", "Preferred foot", "OVR"] + attributes:
        values = table.loc[label].tolist()
        if label == "Position":
            values = [POSITIONS_FR.get(value, value) for value in values]
        elif label == "Preferred foot":
            values = [FOOT.get(value, "inconnu") for value in values]
        elif label in LABELS:
            values = [rating(value) for value in values]
        lines.append(f"- {LABELS.get(label, {'Age': 'Âge', 'Preferred foot': 'Pied fort'}.get(label, label))} : {values[0]} / {values[1]}")
    lines.append(f"- Valeur estimée : {format_value(table.loc['market_value_ref_eur', first])} / {format_value(table.loc['market_value_ref_eur', second])}")
    lines.append("")
    descriptions = [profile_description(profiles.get(player_id)) for player_id in ids]
    if descriptions[0] and descriptions[0] == descriptions[1]:
        lines.append(f"Les deux joueurs présentent plutôt {descriptions[0]}.")
    else:
        for name, description in zip(table.columns, descriptions):
            if description:
                lines.append(f"{name} présente plutôt {description}.")
    return "\n".join(lines).rstrip()


def everyday_reply(text):
    if re.fullmatch(r"(?:bonjour|bonsoir|salut|hello|coucou|slt|bjr)(?: scoutbot)?(?: ca va)?", text):
        return "Bonjour coach ! Quel profil recherchez-vous aujourd'hui ?"
    if re.fullmatch(r"(?:merci(?: beaucoup| bien| pour ton aide)?|super|parfait|top)(?: a bientot| au revoir)?", text):
        return "Avec plaisir, coach ! À bientôt." if "bientot" in text or "revoir" in text else "Avec plaisir ! Souhaitez-vous affiner votre recherche ?"
    if re.fullmatch(r"(?:au revoir|a bientot|a plus|bye|bonne journee|bonne soiree)(?: coach| scoutbot)?", text):
        return "À bientôt, coach ! Bonne continuation."
    if re.fullmatch(r"(?:que (?:peux tu faire|sais tu faire|fais tu)|quelles sont tes fonctionnalites|comment (?:tu fonctionnes|fonctionnes tu)|aide|qui es tu|tu peux faire quoi)", text):
        return OUT_OF_SCOPE + " Donnez-moi un poste, un budget ou un joueur de référence pour commencer."
    return None


def reference_ids(text, ids):
    """Use the displayed shortlist order to resolve ordinal references."""
    if re.search(r"\b(?:deux|2) premiers\b", text):
        return ids[:2] if len(ids) >= 2 else []
    ranks = []
    for index, pattern in enumerate(["premier(?! controle| appui| pas| metre)|premiere", "deuxieme|second", "troisieme",
                                     "quatrieme", "cinquieme", "sixieme", "septieme", "huitieme", "neuvieme", "dixieme"], 1):
        for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
            ranks.append((match.start(), index))
    for match in re.finditer(r"\b(\d+)(?:er|e|eme)\b", text):
        ranks.append((match.start(), int(match[1])))
    for match in re.finditer(r"\bdernier\b", text):
        ranks.append((match.start(), len(ids) or 1))
    if not ranks or any(not 1 <= index <= len(ids) for _, index in ranks):
        return []
    return list(dict.fromkeys(ids[index - 1] for _, index in sorted(ranks)))


def references_from_ids(ids, players):
    rows = players.set_index("player_id").loc[ids]
    return [PlayerReference(name=row["Name"], club=row["Team"]) for _, row in rows.iterrows()]


def attach_players(result, ids, players, archetypes):
    """Expose the same catalogue rows and profile distributions for every player-based answer."""
    details = players.set_index("player_id").loc[ids].reset_index()
    result["player_ids"] = ids
    result["player_details"] = details
    result["radar"] = details[["player_id", *SUMMARY_ATTRIBUTES, *GK_ATTRIBUTES]]
    if archetypes is not None:
        result["archetypes"] = {player_id: get_archetypes(player_id, archetypes) for player_id in ids}


def player_question(text, ids, players):
    """Answer a simple superlative about known players using catalogue values."""
    if not ids:
        return None
    attributes = mentions(text, ATTRIBUTES)
    ascending = "moins" in text
    if re.search(r"\b(?:jeune|age|vieux)\b", text):
        column, label = "Age", "âge"
        ascending = "jeune" in text or ascending
    elif re.search(r"\b(?:cher|cout|coute|valeur|budget)\b", text):
        column, label = "market_value_ref_eur", "valeur estimée"
    elif len(attributes) == 1:
        column = attributes[0]
        label = LABELS[column]
    else:
        return None
    rows = players.set_index("player_id").loc[ids].dropna(subset=[column])
    if rows.empty:
        return "Cette information est inconnue pour les joueurs évoqués."
    best_value = rows[column].min() if ascending else rows[column].max()
    names = rows.loc[rows[column].eq(best_value), "Name"].tolist()
    value = format_value(best_value) if column == "market_value_ref_eur" else f"{best_value} ans" if column == "Age" else rating(best_value)
    verb = "ressort" if len(names) == 1 else "ressortent"
    return f"Parmi les joueurs évoqués, {' et '.join(names)} {verb} sur ce critère ({label} : {value})."


def player_fact(text, displayed_ids, rank_ids, state, players, catalogue):
    """Resolve a single previously displayed player and report the requested catalogue facts."""
    selector = re.fullmatch(r"(?:le|la) (?:premier|premiere|deuxieme|second|troisieme|quatrieme|cinquieme|dernier|sixieme|septieme|huitieme|neuvieme|dixieme|\d+(?:er|e|eme)|moins cher|plus jeune)|(?:celui|celle) (?:du|de|d) .+",
                            text)
    pending = state.get("fact_question", "")
    named = catalogue_mentions(text, catalogue[catalogue["player_id"].isin(displayed_ids)], "Name", PLAYER_ALIASES)
    if pending and (selector or named and normalize_text(named[0]) == text):
        question = pending
    else:
        question = text
    if not selector and not rank_ids and question == text and not re.search(
            r"\b(?:quel|quelle|quels|quelles|combien|peut il|est il|son pied fort|sa note|son age|son club|sa valeur)\b", text):
        return None
    columns = []
    if re.search(r"\b(?:pied fort|quel pied|est il gaucher|est il droitier|il est gaucher|il est droitier)\b", question):
        columns.append("Preferred foot")
    if re.search(r"\b(?:quel age|son age|age a t il|combien d annees)\b", question):
        columns.append("Age")
    if re.search(r"\b(?:combien (?:coute|vaut)|quel (?:est son )?prix|sa valeur|son cout|son prix)\b", question):
        columns.append("market_value_ref_eur")
    if re.search(r"\b(?:autres? postes?|postes? secondaires?|peut il jouer|jouer ailleurs|quel est son poste|quels postes)\b", question):
        columns.append("Alternative positions")
    if re.search(r"\b(?:son club|quel club|ou joue t il)\b", question):
        columns.append("Team")
    if re.search(r"\bnote generale\b", question):
        columns.append("OVR")
    if re.search(r"\b(?:note|notes)\b", question):
        columns.extend(mentions(question, RATING_ATTRIBUTES))
    if selector and text == "le moins cher" and not columns:
        columns.append("market_value_ref_eur")
    if selector and text == "le plus jeune" and not columns:
        columns.append("Age")
    if not selector and not columns:
        return None

    candidates = rank_ids or displayed_ids
    ordinal = re.search(r"\b(?:premier(?! controle| appui| pas| metre)|premiere|deuxieme|second|troisieme|quatrieme|cinquieme|sixieme|septieme|huitieme|neuvieme|dixieme|dernier|\d+(?:er|e|eme))\b", text)
    if ordinal and not rank_ids:
        return "Je n'ai pas de joueur à ce rang dans la dernière sélection. Lequel souhaitez-vous consulter ?", [], question
    if named:
        candidates = [i for i in candidates if players.loc[players["player_id"].eq(i), "Name"].iloc[0] in named]
    club_selector = re.search(r"\b(?:celui|celle|le joueur) (?:du|de|d)\b", text)
    if club_selector:
        clubs = catalogue_mentions(text, catalogue[catalogue["player_id"].isin(candidates)], "Team", CLUB_ALIASES)
        if len(clubs) != 1:
            return "Pouvez-vous préciser le club du joueur ?", [], question
        candidates = [i for i in candidates if players.loc[players["player_id"].eq(i), "Team"].iloc[0] == clubs[0]]
    extreme = "market_value_ref_eur" if re.search(r"\ble moins cher\b", text) else "Age" if re.search(r"\ble plus jeune\b", text) else None
    if extreme:
        rows = players.set_index("player_id").loc[candidates].dropna(subset=[extreme])
        if rows.empty:
            return "Cette information est inconnue pour les joueurs évoqués.", [], question
        candidates = rows.index[rows[extreme].eq(rows[extreme].min())].tolist()
    if not (ordinal or named or club_selector or extreme) and state.get("focus_id") is not None:
        candidates = [state["focus_id"]]
    if len(candidates) != 1:
        return "De quel joueur parlez-vous ? Indiquez son rang, son nom ou son club.", [], question

    row = players.set_index("player_id").loc[candidates[0]]
    name = row["Name"]
    facts = []
    for column in dict.fromkeys(columns):
        if column == "Preferred foot":
            facts.append(f"pied fort {FOOT.get(row[column], 'inconnu')}")
        elif column == "Age":
            facts.append(f"{row[column]} ans" if pd.notna(row[column]) else "âge non renseigné")
        elif column == "market_value_ref_eur":
            facts.append(f"valeur estimée {format_value(row[column])}")
        elif column == "Team":
            facts.append(f"club {row[column]}")
        elif column == "Alternative positions":
            alternatives = split_positions(row[column])
            known = [row["Position"], *alternatives]
            requested = mentions(question, POSITIONS)
            if len(requested) == 1:
                position = POSITIONS_FR.get(requested[0], requested[0])
                facts.append(f"le catalogue indique le poste de {position}" if requested[0] in known else
                             f"le poste de {position} n'est pas indiqué dans le catalogue")
            else:
                facts.append(f"poste principal {POSITIONS_FR[row['Position']]}" +
                             (", postes secondaires " + ", ".join(POSITIONS_FR[p] for p in alternatives) if alternatives else ", aucun poste secondaire indiqué"))
        else:
            facts.append(f"{LABELS[column]} {rating(row[column])}")
    reply = f"{name} : " + ", ".join(facts) + "." if facts else f"Vous avez sélectionné {name} ({row['Team']}). Que souhaitez-vous savoir sur lui ?"
    return reply, candidates, ""


def clarification_question(error, request, catalogue):
    if error.field == "players":
        for ref in request.players or []:
            try:
                resolve_player(ref, catalogue)
            except ClarificationNeeded:
                matches = catalogue[catalogue["Name"].map(normalize_text) == normalize_text(ref.name)]
                if len(matches) > 1:
                    clubs = " ou ".join(sorted(matches["Team"].unique()))
                    return f"De quel {ref.name} parlez-vous, celui de {clubs} ?"
                if matches.empty:
                    return f"Je ne trouve pas {ref.name} dans le catalogue EA FC 25. Vérifiez son nom ou choisissez une autre référence."
                return f"Je ne trouve pas {ref.name} dans ce club du catalogue. Pouvez-vous préciser son club ?"
        if request.intent == "compare" and len(request.players or []) == 1:
            return "Avec quel autre joueur souhaitez-vous le comparer ?"
        if len(request.players or []) == 2:
            return "Quels sont les deux joueurs distincts que vous souhaitez comparer ?"
    return QUESTIONS.get(error.field, NOT_UNDERSTOOD)


def exact_clarification(message, text, draft, field, catalogue):
    """Resolve short, explicit answers to a known question without generation."""
    if draft is None or field is None:
        return None
    if field == "players" and draft.players:
        #a club alone can identify an ambiguous name without asking Qwen again
        try:
            club_text = re.sub(r"^(?:celui|celle) (?:de |du |d )", "", text)
            club = resolve_label(club_text, catalogue["Team"], CLUB_ALIASES, "players")
            unresolved = [ref for ref in draft.players if ref.club is None and
                          catalogue["Name"].map(normalize_text).eq(normalize_text(ref.name)).sum() > 1]
            if len(unresolved) == 1:
                reference = PlayerReference(name=unresolved[0].name, club=club)
                resolve_player(reference, catalogue)
                return CriteriaRequest(intent=draft.intent, players=[reference])
        except ClarificationNeeded:
            return None
    if "." not in field:
        return None
    section, key = field.split(".", 1)
    value = None
    if key in ("min_age", "max_age") and re.fullmatch(r"\d{1,2}(?: ans)?", text):
        value = int(text.split()[0])
    elif key == "max_budget_eur" and re.fullmatch(r"(?:\d+(?:[.,]\d+)?|un)\s*(?:millions?(?: d['’]euros?)?|milliers?|euros?|m€?|k€?)", message.strip().lower().rstrip(".!")):
        value = numeric_filters("Budget maximum : " + message, True).get(key)
    elif key == "foot" and text in ("gauche", "droit", "pied gauche", "pied droit", "gaucher", "droitier"):
        value = "Left" if "gauch" in text else "Right"
    elif key in ("club", "league"):
        column, aliases = ("Team", CLUB_ALIASES) if key == "club" else ("League", LEAGUE_ALIASES)
        try:
            value = resolve_label(message, catalogue[column], aliases, field)
        except ClarificationNeeded:
            pass
    if value is not None:
        return CriteriaRequest.model_validate({"intent": "refine", section: {key: value}})
    return None


def qualitative_age_fields(text):
    """Detect qualitative age conditions that require a numerical bound."""
    #optional or explicitly waived age conditions do not require clarification
    text = re.sub(r"\b(?:pas forcement|pas necessairement|pas obligatoirement|pas specialement)\b",
                  "pas besoin de", text)
    if re.search(r"\b(?:peu importe|sans (?:limite|contrainte|exigence)|aucune (?:limite|contrainte|exigence))\s+(?:(?:l|le|son|de|d)\s+)*age\b", text):
        return []
    return mentions(text, {
        "max_age": r"jeunes?|jeunesse|espoirs?|(?:moins|pas(?: trop)?) (?:ages?|agees?|vieux|vieilles?)|debut de carriere",
        "min_age": r"experimente(?:e|s|es)?|veterans?|aguerri(?:e|s|es)?|matures?|vieux|vieilles?|agees?|(?:plus|assez|tres|plutot|joueur|attaquant|defenseur|gardien|milieu) ages?|fin de carriere|(?:moins|pas(?: trop)?) jeunes?|joueurs? d experience",
    })


def explicit_exact_age(text):
    """Recognize an explicitly stated exact age when no inequality was extracted."""
    if len(re.findall(r"\b\d{1,2} ans\b", text)) != 1:
        return None
    match = re.search(r"\b(?:de|qui a|exactement) (\d{1,2}) ans\b", text)
    if match and not re.search(r"\b(?:moins|plus|partir|autour|pres)\s*$", text[:match.start()]) and not re.match(r"\s*(?:environ|a peu pres|ou plus|ou moins)\b", text[match.end():]):
        return int(match[1])
    return None


def incompatible_bounds(message):
    """Detect incompatible explicit age or budget bounds before constructing the schema."""
    ages = numeric_filters(message, False)
    if "min_age" in ages and "max_age" in ages and ages["min_age"] > ages["max_age"]:
        return "age_bounds", ages["min_age"], ages["max_age"]
    budget = budget_bounds(message)
    if "min" in budget and "max" in budget and budget["min"] > budget["max"]:
        return "budget_bounds", budget["min"], budget["max"]
    return None


def without_conflicting_bounds(data, field):
    """Keep the other criteria while the coach resolves the conflicting bounds."""
    keys = ("min_age", "max_age") if field == "age_bounds" else ("max_budget_eur",)
    for key in keys:
        data.get("filters", {}).pop(key, None)
    if data.get("clarify") in {"filters." + key for key in keys}:
        data.pop("clarify")
    return data


def bounds_question(field, lower, upper):
    if field == "age_bounds":
        return (f"Les contraintes d'âge sont incompatibles : au minimum {lower} ans et au maximum {upper} ans. "
                "Quelle borne d'âge souhaitez-vous modifier ?")
    minimum = f"{lower:,} €".replace(",", " ")
    maximum = f"{upper:,} €".replace(",", " ")
    return (f"Les contraintes de budget sont incompatibles : au minimum {minimum} et au maximum {maximum}. "
            "Quel budget maximum souhaitez-vous retenir ?")


def merge_pending(draft, turn, field):
    """Complete an unfinished request, preserving its other conditions."""
    if turn.intent not in (draft.intent, "refine", "recommend"):
        return turn
    data = draft.model_dump(exclude_unset=True, exclude={"clarify"})
    changes = turn.model_dump(exclude_unset=True)
    for section in ("filters", "preferences"):
        for key, value in changes.get(section, {}).items():
            if value is None:
                data.setdefault(section, {}).pop(key, None)
            else:
                data.setdefault(section, {})[key] = value
    if changes.get("filters", {}).get("foot"):
        data.get("preferences", {}).pop("foot", None)
    elif changes.get("preferences", {}).get("foot"):
        data.get("filters", {}).pop("foot", None)
    if "players" in changes:
        refs = changes["players"] or []
        if draft.intent == "compare" and len(refs) == 1:
            previous = data.get("players", [])
            names = [normalize_text(ref["name"]) for ref in previous]
            if normalize_text(refs[0]["name"]) in names:
                previous[names.index(normalize_text(refs[0]["name"]))] = refs[0]
                refs = previous
            elif len(previous) < 2:
                refs = previous + refs
        if refs:
            data["players"] = refs
    if turn.clarify:
        section, _, key = turn.clarify.partition(".")
        if not key or key not in data.get(section, {}):
            data["clarify"] = turn.clarify
    if field and "." in field:
        section, key = field.split(".", 1)
        if key not in changes.get(section, {}) and key not in data.get(section, {}):
            data["clarify"] = field
    return CriteriaRequest.model_validate(data)


@lru_cache(maxsize=1)
def tactical_vocabulary():
    cards = load_cards()
    terms = load_search_terms(cards)
    return {card["id"]: [normalize_text(value) for value in
                         [card["title"], card["role"], *terms[card["id"]].split(";")] if value.strip()]
            for card in cards}


def tactical_objective(text):
    """Distinguish the coach's action from the opponent's tactical context."""
    if re.search(r"\b(?:empecher|bloquer)\b.{0,45}\b(?:sortir|echapper)\b.{0,30}\b(?:pressing|pression)\b", text):
        return ["T22"]
    if re.search(r"\b(?:presser|pressing (?:haut )?sur)\b.{0,25}\b(?:relance|sortie de balle)\b.{0,15}\b(?:adverse|adversaire)\b", text):
        return ["T22"]
    escape = re.search(r"\b(?:ressort\w*|sortir|sortie|echapper|eviter|resister|dejouer|briser|relancer|relance|construction)\b", text)
    if escape and re.search(r"\b(?:pressing|pression|press(?:e|ent|er|es))\b", text) or re.search(r"\bjeu sous pression\b", text):
        return ["T28", "T01", "T02"] if re.search(r"\b(?:gardien|portier|defenseurs?|relance basse|construction basse|depuis l arriere)\b", text) else ["T28"]
    if re.search(r"\b(?:contre attaques?|contre attaquer|transition offensive|jeu de contre|attaquer en contre)\b", text):
        if re.search(r"\b(?:empecher|contrer|defendre contre|defendre face a|subir|eviter)\b.{0,45}\b(?:contre attaques?|jeu de contre)\b", text):
            return ["T30"]
        return ["T27", "T24"] if re.search(r"\b(?:bloc bas|defense basse)\b", text) else ["T27"]
    if re.search(r"\b(?:corners?|coups? de pied de coin)\b", text) and re.search(r"\b(?:defendre|defense|defensifs?|marquage|marquer|conceder)\b", text):
        return ["T31", "T32"] if re.search(r"\b(?:second(?:e)?s? ballons?|deuxieme (?:phase|ballon)|degagement|reprise)\b", text) else ["T31"]
    attack = re.search(r"\b(?:attaquer|attaque|attaques|creer|exploiter|contourner|percer|casser|ouvrir|deborder|desequilibrer)\b", text)
    if re.search(r"\b(?:defendre|empecher|contrer|eviter)\b.{0,55}\b(?:surnombre|inferiorite numerique|debordement)\b", text):
        attack = None
    if attack and re.search(r"\b(?:bloc bas|defense basse)\b", text):
        return ["T12", "T05", "T29"]
    if attack and re.search(r"\b(?:surnombre|superiorite numerique)\b", text) and re.search(r"\b(?:cotes?|couloirs?|ailes?|largeur)\b", text):
        return ["T12", "T05", "T29"]
    if re.search(r"\b(?:perte (?:de |du )?(?:balle|ballon)|perd(?:re|u|ons) (?:le|la) (?:ballon|balle))\b", text):
        if re.search(r"\b(?:reagir|reaction|apres|juste|transition|que faire)\b", text):
            return ["T25", "T26"]
    if re.search(r"\b(?:appels?|courses?|deplacements?|espace)\b.{0,40}\b(?:dans le dos|derriere la defense|profondeur)\b", text):
        if re.search(r"\b(?:defendre|gerer|contrer|empecher|proteger|couvrir)\b", text):
            return ["T03"]
        return ["T16"]
    return []


def topic_ids(text):
    """Identify explicit corpus topics using the existing search vocabulary."""
    topics = {card_id for card_id, terms in tactical_vocabulary().items()
            if any(re.search(r"\b" + re.escape(term) + r"\b", text) for term in terms
                   if len(term.split()) > 1 or term in ("regista", "piston", "gegenpressing", "sentinelle"))}
    if back_three(text):
        #both formations cover a back three; the coach may not have chosen either yet
        formations = topics & {"T19", "T20"}
        topics.update(formations or {"T19", "T20"})
    objective = tactical_objective(text)
    if objective:
        topics = set(objective) | {card for card, formation in FORMATIONS.items()
                                   if re.search(r"\b" + re.escape(normalize_text(formation)) + r"\b", text)}
    return topics


def back_three(text):
    return bool(re.search(r"\b(?:defense a (?:trois|3)|(?:trois|3) (?:defenseurs )?centraux|ligne de (?:trois|3) defenseurs)\b", text))


def tactical_selection(text, topics):
    """Recognize a short choice of a known topic, without another tactical question."""
    terms = [term for card_id in topics for term in tactical_vocabulary()[card_id]]
    remainder = text
    for term in sorted(set(terms), key=len, reverse=True):
        remainder = re.sub(r"\b" + re.escape(term) + r"\b", " ", remainder)
    #only generic clarification wording may remain after removing the recognised topics
    clarification_words = set("et mais donc alors plutot plus precisement precise preciser detaille detailler explique expliquer "
                              "peux pourrais tu vous comment l utiliser lui le la les un une du des de d ce cette systeme formation "
                              "je prefere choisis partirais opte dans en sur pour avec si on jouait joue il me semble mieux "
                              "stp s te plait merci ou".split())
    return remainder != text and set(remainder.split()).issubset(clarification_words)


def contextual_query(subject, ids, players, archetypes, position=None):
    """Express the tactical question in terms of actual positions and profile tendencies."""
    context = []
    for player_id in ids:
        row = players.loc[players["player_id"].eq(player_id)].iloc[0]
        label = POSITIONS_FR.get(row["Position"], row["Position"])
        if archetypes is not None:
            profiles = get_archetypes(player_id, archetypes)
            if len(profiles) > 1 and profiles.iloc[0]["probability"] >= 0.6:
                label += ", " + ARCHETYPES[profiles.iloc[0]["archetype"]]
        if label not in context:
            context.append(label)
    if not context and position:
        context.append(POSITIONS_FR.get(position, position))
    text = normalize_text(subject)
    if context and back_three(text) and not re.search(r"\b(?:3 5 2|3 4 3)\b", text):
        #replace an ordinal with the actual role and keep the coach's original question
        expanded = re.sub(r"\b(?:le|la)\s+(?:premier|première|deuxième|second|troisième|quatrième|cinquième|1er|2e|3e|4e|5e)\b",
                          "un " + " et ".join(context), subject, flags=re.IGNORECASE)
        if expanded == subject:
            expanded += " Poste et profil : " + "; ".join(context)
        return expanded.rstrip(" ?") + " (trois défenseurs centraux, 3-5-2 ou 3-4-3) ?"
    return subject + (". Poste et profil : " + "; ".join(context) if context else "")


FORMATIONS = {"T17": "4-3-3", "T18": "4-2-3-1", "T19": "3-5-2", "T20": "3-4-3", "T21": "4-4-2"}
FORMATION_ROLES = {
    "T17": {
        "Centre-backs": "dans la ligne de quatre", "Full-backs": "sur un côté de la défense à quatre",
        "Central midfielders": "comme pivot pour la circulation ou relayeur plus haut",
        "Wide attackers": "sur un côté du trio offensif pour donner de la largeur",
        "Strikers": "à la pointe du trio offensif, avec des solutions sur les côtés",
    },
    "T18": {
        "Centre-backs": "dans la ligne de quatre", "Full-backs": "sur un côté de la défense",
        "Central midfielders": "dans le double pivot pour protéger l'axe et ressortir le ballon",
        "Wide attackers": "sur un côté pour créer des duels", "Strikers": "en pointe avec le meneur à proximité",
    },
    "T19": {
        "Centre-backs": "parmi les trois centraux", "Full-backs": "comme piston, si la couverture du couloir le permet",
        "Central midfielders": "dans le trio axial pour densifier l'entrejeu",
        "Wide attackers": "dans un rôle de piston, sous réserve de sa couverture défensive",
        "Strikers": "dans le duo d'attaque",
    },
    "T20": {
        "Centre-backs": "parmi les trois centraux, avec la possibilité d'avancer pour ouvrir des angles de passe",
        "Full-backs": "sur un côté des quatre milieux, si la couverture du couloir le permet",
        "Central midfielders": "au milieu, avec la possibilité de décrocher pour faire évoluer la structure",
        "Wide attackers": "sur un côté du trio offensif pour offrir des solutions de passe",
        "Strikers": "dans le trio offensif",
    },
    "T21": {
        "Centre-backs": "dans la ligne de quatre", "Full-backs": "sur un côté de la défense",
        "Central midfielders": "dans le duo axial, en surveillant l'éventuelle infériorité au milieu",
        "Wide attackers": "sur un côté du milieu pour soutenir les deux pointes",
        "Strikers": "dans le duo d'attaque, en coordination avec l'autre pointe",
    },
}


def formation_advice(row, formations, position, archetypes):
    """Relate a retrieved formation to positions and scouting notes in the catalogue."""
    alternatives = split_positions(row["Alternative positions"])
    role_position = position if position in [row["Position"], *alternatives] else row["Position"]
    group = position_group(role_position)
    foot = FOOT.get(row["Preferred foot"])
    intro = f"{row['Name']} : {POSITIONS_FR[row['Position']]}"
    if role_position != row["Position"]:
        intro += f", également {POSITIONS_FR[role_position]}"
    if foot:
        intro += f", pied {foot}"
    lines = [intro + "."]
    for card in formations:
        role = FORMATION_ROLES[card].get(group)
        if card == "T18" and role_position == "CAM":
            role = "en numéro dix pour relier les lignes"
        if role and group == "Wide attackers" and role_position in ("LW", "LM", "RW", "RM"):
            side = "gauche" if role_position in ("LW", "LM") else "droit"
            role = role.replace("sur un côté", f"sur le côté {side}")
        if role:
            lines.append(f"En {FORMATIONS[card]}, vous pourriez le tester {role}.")
    if group == "Goalkeepers":
        lines.append("La fiche décrit l'organisation collective. Précisez le rôle attendu du gardien pour affiner ce conseil.")
    if group == "Centre-backs" and set(formations) & {"T19", "T20"}:
        if foot:
            lines.append(f"En défense à trois, essayez-le comme central axial {foot} pour orienter ses passes vers ce côté. C'est une piste à confirmer selon ses automatismes.")
        attributes = ["Short Passing", "Long Passing", "Def Awareness"]
    elif group == "Strikers":
        attributes = ["PAC", "Finishing", "Ball Control"]
        if row["Position"] in GROUPS["Wide attackers"] or any(p in GROUPS["Wide attackers"] for p in alternatives):
            if ("T17" in formations or "T20" in formations) and pd.notna(row["PAC"]):
                lines.append(f"Sa vitesse ({rating(row['PAC'])}) et ses postes de couloir permettent aussi d'envisager des déplacements vers les espaces latéraux.")
                attributes.remove("PAC")
    elif group == "Wide attackers" and "T19" in formations:
        attributes = ["Stamina", "Crossing", "Def Awareness"]
    else:
        attributes = ROLE_ATTRIBUTES[group][:3]
    qualities = [f"{LABELS[a]} {rating(row[a])}" for a in attributes if pd.notna(row[a])]
    if qualities:
        lines.append("Repères pour ce choix : " + ", ".join(qualities) + ".")
    if archetypes is not None:
        description = profile_description(get_archetypes(int(row.name), archetypes))
        if description:
            lines.append(f"Ses notes suggèrent plutôt {description}.")
    lines.append("À confirmer sur le terrain, selon ses déplacements et les automatismes collectifs.")
    return " ".join(lines)


def tactical_reply(query, subject, ids, players, retrieve, contextual=False, archetypes=None, previous_sources=None,
                   position=None):
    if retrieve is None and previous_sources is None:
        return TACTICAL, []
    text = normalize_text(subject)
    topics = topic_ids(text)
    if re.search(r"\b(?:arbitrage|regle du|reglement|score|vainqueur|resultat|blessure|nutrition|salaire|contrat)\b", text) or ("hors jeu" in text and "T16" not in topics):
        return NO_PASSAGE, []
    if not topics:
        if re.search(r"\b(?:corners?|coups? de pied arretes?|touches?|penalties|coups? francs?)\b", text):
            return "Le corpus tactique ne couvre pas cette situation de jeu. Je ne peux pas fournir de conseil sourcé sur ce sujet.", []
        return NO_PASSAGE, []
    if previous_sources is not None:
        #the coach has selected a topic that was already supported by a retrieved card
        passages = previous_sources
    else:
        try:
            passages = retrieve(query)
        except (OSError, RuntimeError, ImportError, ValueError):
            return TACTICAL, []
    #retrieval scores alone do not establish that a passage answers the coach's question
    sources = [p for p in passages if p["id"] in topics]
    specified = {card for card, formation in FORMATIONS.items()
                 if re.search(r"\b" + re.escape(normalize_text(formation)) + r"\b", text)}
    if specified:
        #shared vocabulary can match another formation, even when the coach names one explicitly
        sources = [p for p in sources if p["id"] not in FORMATIONS or p["id"] in specified]
    if ids and back_three(text) and not re.search(r"\b(?:piston|pistons|couloir)\b", text):
        positions = players.loc[players["player_id"].isin(ids), "Position"]
        if not positions.isin(["LB", "RB", "LM", "RM"]).any():
            sources = [p for p in sources if p["id"] != "T07"]
    #reformulate a missing explicit topic using the existing card vocabulary, with identical retrieval settings
    objectives = tactical_objective(text)
    desired = list(dict.fromkeys([*objectives, *(card for card in FORMATIONS if card in specified)]))
    if previous_sources is None and desired:
        cards = {card["id"]: card for card in load_cards()}
        for target in desired:
            if target in {source["id"] for source in sources}:
                continue
            card = cards[target]
            canonical = card["title"] + ". " + "; ".join(tactical_vocabulary()[target])
            try:
                passages = retrieve(canonical)
            except (OSError, RuntimeError, ImportError, ValueError):
                continue
            sources.extend(p for p in passages if p["id"] == target)
    if objectives:
        sources.sort(key=lambda source: desired.index(source["id"]) if source["id"] in desired else len(desired))
    if not sources:
        if desired:
            titles = ", ".join(card["title"] for card in load_cards() if card["id"] in desired)
            return (f"Je n'ai pas trouvé de fiche suffisamment pertinente sur {titles}. "
                    "Pouvez-vous préciser la situation de jeu ou le rôle du joueur concerné ?"), []
        return NO_PASSAGE, []
    lines = [p["passage"] for p in sources]
    if objectives == ["T12", "T05", "T29"] and {"T12", "T05"}.issubset({source["id"] for source in sources}):
        lines.insert(0, "Pour créer une solution supplémentaire sur un côté, coordonnez la présence de l'ailier "
                        "avec le dédoublement du latéral afin de proposer deux options dans le couloir.")
    if ids:
        rows = players.set_index("player_id").loc[ids]
        formations = [p["id"] for p in sources if p["id"] in FORMATION_ROLES]
        if formations:
            lines.append("**Pistes à tester avec vos joueurs**")
            for _, row in rows.iterrows():
                lines.append(formation_advice(row, formations, position, archetypes))
        attributes = list(dict.fromkeys(a for p in sources for a in TACTICAL_ATTRIBUTES.get(p["id"], [])))
        if attributes:
            lines.append("Pour ce rôle, voici les qualités à examiner :")
            for _, row in rows.iterrows():
                details = [f"{LABELS[a]} {rating(row[a])}" for a in attributes if pd.notna(row[a])]
                if details:
                    lines.append(f"- {row['Name']} : " + ", ".join(details))
            if contextual and len(rows) > 1:
                complete = rows.dropna(subset=attributes)
                if not complete.empty:
                    means = complete[attributes].mean(axis=1)
                    best = complete.loc[means.eq(means.max()), "Name"].tolist()
                    lines.append("Sur ces qualités, les meilleures notes en moyenne reviennent à " + " et ".join(best) + ". Leur coordination en équipe reste à observer.")
        elif not formations and contextual and len(rows) > 1:
            lines.append("Pour départager ces joueurs dans ce rôle, il faudrait des observations complémentaires sur le terrain.")
    if back_three(text) and not re.search(r"\b(?:3 5 2|3 4 3)\b", text):
        lines.append("Vous envisagez plutôt un 3-5-2 ou un 3-4-3 ?")
    return "\n\n".join(lines), sources


def answer(message: str, state: dict, extract: Extractor, players: pd.DataFrame, catalogue: pd.DataFrame,
           top_k: int = 5, *, archetypes=None, retrieve=None) -> dict:
    """Answer one turn in place and expose the data needed by the interface."""
    result = dict(reply=NOT_UNDERSTOOD, request=None, results=None, clarify=None,
                  player_ids=[], player_details=None, archetypes={}, radar=None, sources=[],
                  display_reply=None, explanations={}, reference=None, comparison_attributes=[],
                  comparison_priorities=[], comparison_search=None)

    def finish(reply):
        reply = reply.replace("—", "-").replace("–", "-")
        result["reply"] = reply
        result["display_reply"] = (result["display_reply"] or reply).replace("—", "-").replace("–", "-")
        state["history"].extend([{"role": "user", "content": message}, {"role": "assistant", "content": reply}])
        return result

    def save_conflict(field, lower, upper, safe_draft):
        state["pending"] = safe_draft
        state["pending_field"] = field
        state["pending_text"] = message
        state["conflict_bounds"] = {"min": lower, "max": upper}
        state["compare_draft"] = None
        result["clarify"] = field
        return finish(bounds_question(field, lower, upper))

    if not isinstance(message, str) or not message.strip() or not isinstance(top_k, int) or top_k < 1:
        result["reply"] = "Écrivez une demande de recrutement ou une question tactique."
        return result
    text = normalize_text(message)
    casual = everyday_reply(text)
    if casual:
        return finish(casual)
    independent = bool(re.search(r"\b(?:nouvelle recherche|repars de zero|repartons de zero|autre recrutement)\b", text))
    if independent:
        #an explicit reset starts a new search even if the new criteria are incomplete
        state["search"] = state["pending"] = state["pending_field"] = state["compare_draft"] = None
        state["last_ids"] = state["comparison_ids"] = []
        state["focus_id"] = None
        state["fact_question"] = ""
        state["conflict_bounds"] = {}
        state["messages"] = []
        state["search_text"] = state["pending_text"] = state["tactical_text"] = ""
        state["tactical_pending"] = False
        state["tactical_ids"] = []
        state["tactical_sources"] = []
    draft = None if independent else state["pending"]
    field = None if independent else state["pending_field"]
    compare = re.search(r"\b(?:compare|comparer|comparaison|departage)\b", text)
    similar = re.search(r"\b(?:similaires?|ressembl\w*|profil proche|dans le style d(?:e)?|du style d(?:e)?)\b", text)
    displayed_ids = (state["last_ids"] or state["comparison_ids"]) if compare or similar else (state["comparison_ids"] or state["last_ids"])
    ids = reference_ids(text, displayed_ids)
    if (compare or similar) and not ids and re.search(r"\b(?:premier|premiere|premiers|deuxieme|second|troisieme|quatrieme|cinquieme|dernier|sixieme|septieme|huitieme|neuvieme|dixieme|\d+(?:er|e|eme))\b", text):
        result["clarify"] = "players"
        return finish("Je n'ai pas de joueur à cette position dans la dernière liste. Pouvez-vous préciser son nom ?")
    contextual = bool(re.search(r"\b(?:lequel|laquelle|lesquels|ces joueurs|ces profils|parmi eux|parmi ces|le meilleur)\b", text)) or bool(ids)
    tactical = bool(re.search(r"\b(?:comment|pourquoi|quel role|quel systeme|quelle formation|tactique|lequel|laquelle|lesquels|quelle difference|que penses tu|vaut il mieux)\b", text)) and not compare and not similar
    recruitment = bool(re.search(r"\b(?:je cherche|je recherche|je veux (?:recruter|un|une|des)|je voudrais (?:un|une|des)|il me faut|trouve moi|recommande moi)\b", text))
    general_tactical_question = bool(re.search(r"^(?:quel|quelle|quels|quelles|comment)\b", text) and re.search(r"\b(?:formation|systeme|tactique|pressing|bloc|transition)\b", text))
    mixed = re.split(r"(?:[.!?;]\s*|\s+et\s+)(?=(?:explique|comment|quel role|quelle tactique)\b)", message, maxsplit=1, flags=re.IGNORECASE)
    if len(mixed) > 1 and not recruitment and tactical_objective(text) and re.search(r"\b(?:adversaire|mon equipe|notre equipe|nous)\b", normalize_text(mixed[0])):
        mixed = [message]
    extraction_message = mixed[0].strip()
    topics = topic_ids(text)
    general_tactical_question = general_tactical_question or bool(topics & set(FORMATIONS) and re.search(r"\b(?:points forts|points faibles|avantages|inconvenients|limites)\b", text))
    general_tactical_question = general_tactical_question or bool(tactical and re.search(r"\b(?:corners?|coups? de pied arretes?|touches?|penalties|coups? francs?)\b", text))
    if not compare and not similar and not recruitment and draft is None and not (topics & set(FORMATIONS)):
        fact = player_fact(text, displayed_ids, ids, state, players, catalogue)
        if fact is not None:
            reply, selected, pending_fact = fact
            state["fact_question"] = pending_fact
            if selected:
                state["focus_id"] = selected[0]
                attach_players(result, selected, players, archetypes)
            else:
                result["clarify"] = "players"
            return finish(reply)
    selection = tactical_selection(text, topics)
    tactical_follow_up = bool(topics and (state["tactical_text"] or state["tactical_pending"]) and
                             (selection or re.match(r"^(?:et|mais|plutot|plus precisement|dans ce|pour ce)\b", text)
                              or re.search(r"\b(?:lui|ce joueur|l utiliser|son role)\b", text)
                              or state["tactical_pending"] and topics.intersection(source["id"] for source in state["tactical_sources"])))
    if (state["tactical_pending"] or state["tactical_text"]) and topics and not re.search(r"\b(?:cherche|recrute|recrutement|budget|millions)\b", text):
        tactical = True
    conflict = incompatible_bounds(message)
    if conflict and not (compare or tactical and not recruitment):
        bound_field, lower, upper = conflict
        #parse the other explicit criteria with the existing hybrid vocabulary, without validating incompatible bounds
        history = [] if independent or state["search"] is None else state["messages"][-12:]
        parsed = json.loads(hybrid_output([*history, {"role": "user", "content": message}], "{}", catalogue, use_model=False))
        safe = without_conflicting_bounds(parsed, bound_field)
        if safe["intent"] == "refine" and state["search"] is not None:
            base = CriteriaRequest.model_validate(without_conflicting_bounds(state["search"].model_dump(exclude_unset=True), bound_field))
            turn = CriteriaRequest.model_validate(safe)
            safe_draft = merge_pending(base, turn, None)
        else:
            safe["intent"] = "recommend" if safe["intent"] not in ("recommend", "similar") else safe["intent"]
            safe_draft = CriteriaRequest.model_validate(safe)
        return save_conflict(bound_field, lower, upper, safe_draft)
    if draft is not None and field == "filters.max_budget_eur" and re.fullmatch(r"\d+(?:[,.]\d+)?", message.strip()):
        return finish("Précisez l'unité du budget, par exemple 15 millions d'euros.")
    try:
        request = None
        if draft is not None and field in ("age_bounds", "budget_bounds") and not tactical:
            values = numeric_filters(message, True)
            keys = ("min_age", "max_age") if field == "age_bounds" else ("max_budget_eur",)
            values = {key: value for key, value in values.items() if key in keys}
            previous = state["conflict_bounds"]
            if not values and re.search(r"\b(?:peu importe|sans limite|aucune contrainte)\b", text):
                values = dict.fromkeys(keys)
            elif not values and re.search(r"\b(?:garde|conserve|retiens|maintiens)\b", text):
                if field == "age_bounds" and re.search(r"\b(?:minimum|borne basse)\b", text):
                    values = {"min_age": previous["min"]}
                elif re.search(r"\b(?:maximum|plafond|borne haute)\b", text):
                    values = {keys[-1]: previous["max"]}
            if not values:
                result["clarify"] = field
                return finish(bounds_question(field, previous["min"], previous["max"]))
            request = CriteriaRequest.model_validate({"intent": "refine", "filters": values})
        if request is None:
            request = exact_clarification(message, text, draft, field, catalogue)
        if draft is not None and field and "." in field and re.fullmatch(r"(?:peu importe(?: le pied| le poste| le club| le championnat| l age)?|n importe lequel|sans limite(?: de budget| d age)?|budget libre|aucune preference|aucune contrainte)", text):
            section, key = field.split(".", 1)
            request = CriteriaRequest.model_validate({"intent": "refine", section: {key: None}})
        elif request is None and compare and ids:
            refs = references_from_ids(ids, players)
            for name in catalogue_mentions(text, catalogue, "Name", PLAYER_ALIASES):
                if name not in [ref.name for ref in refs]:
                    clubs = catalogue_mentions(text, catalogue[catalogue["Name"].eq(name)], "Team", CLUB_ALIASES)
                    refs.append(PlayerReference(name=name, club=clubs[0] if len(clubs) == 1 else None))
            if len(refs) > 2:
                return finish("Quels deux joueurs souhaitez-vous comparer ?")
            request = CriteriaRequest(intent="compare", players=refs)
        elif request is None and similar and len(ids) == 1:
            ref = references_from_ids(ids, players)[0]
            extraction_message = f"Profil similaire à {ref.name} ({ref.club}). {extraction_message}"
            #an ordinal reference identifies the player without another model generation
            data = json.loads(hybrid_output([{"role": "user", "content": extraction_message}], "{}", catalogue, use_model=False))
            data["players"] = [ref.model_dump(exclude_none=True)]
            if data.get("clarify") == "players":
                data.pop("clarify")
            request = CriteriaRequest.model_validate(data)
        elif request is None and not recruitment and len(mixed) == 1 and (general_tactical_question or tactical_objective(text) and re.match(r"^(?:comment|que|quel|quelle)\b", text) or tactical and (topics or contextual or state["tactical_pending"] or state["tactical_text"])):
            request = CriteriaRequest(intent="tactical_advice")
        if request is None:
            if draft is not None and field in ("filters.min_age", "filters.max_age") and re.fullmatch(r"\d{1,2}(?: ans)?", text):
                extraction_message = ("Au moins " if field.endswith("min_age") else "Au maximum ") + text.split()[0] + " ans"
            elif draft is not None and field == "filters.max_budget_eur" and re.match(r"^(?:\d|un million)", text):
                extraction_message = "Budget maximum : " + extraction_message
            elif draft is not None and field in ("filters.foot", "preferences.foot") and text in ("gauche", "droit", "pied gauche", "pied droit", "gaucher", "droitier"):
                foot = "gauche" if "gauch" in text else "droit"
                extraction_message = ("Je préfère le " if field == "preferences.foot" else "Je veux le ") + "pied " + foot
            #resolve homonyms from an explicit club answer, preserving previous references
            if draft is not None and field == "players" and draft.players:
                try:
                    club_text = re.sub(r"^(?:celui|celle) (?:de |du |d )", "", text)
                    club = resolve_label(club_text, catalogue["Team"], CLUB_ALIASES, "players")
                    unresolved = [ref for ref in draft.players if ref.club is None and len(catalogue[catalogue["Name"].map(normalize_text).eq(normalize_text(ref.name))]) > 1]
                    if len(unresolved) == 1:
                        extraction_message = f"{'Compare' if draft.intent == 'compare' else 'Profil similaire à'} {unresolved[0].name} ({club})"
                except ClarificationNeeded:
                    pass
            if draft is not None and field == "players" and catalogue_mentions(text, catalogue, "Name", PLAYER_ALIASES) and not re.search(r"\b(?:compare|similaire)\b", normalize_text(extraction_message)):
                extraction_message = ("Compare avec " if draft.intent == "compare" else "Profil similaire à ") + extraction_message
            history = [] if independent else state["messages"][-12:]
            if state["search"] is not None and state["search"].model_dump_json(exclude_unset=True) not in [item["content"] for item in history]:
                #keep the active search available after several comparison turns
                history = [{"role": "user", "content": state["search_text"]},
                           {"role": "assistant", "content": state["search"].model_dump_json(exclude_unset=True)}, *history]
            prompt = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": extraction_message}]
            try:
                output = extract(prompt)
            except (OSError, RuntimeError, ImportError, ValueError):
                return finish("Le modèle d'extraction est indisponible. Réessayez après avoir vérifié son chargement.")
            request = CriteriaRequest.model_validate_json(output)
            if request.intent == "out_of_scope" and draft is not None and field and field.startswith("preferences."):
                #an unrecognized answer to an optional preference question still continues the pending search
                request = CriteriaRequest(intent="refine")
            if request.intent == "out_of_scope" and draft is not None and field in ("filters.max_budget_eur", "filters.min_age", "filters.max_age", "filters.position"):
                #a short factual answer can be recovered with the same vocabulary as the hybrid extractor
                values = numeric_filters(extraction_message, True)
                positions = mentions(normalize_text(extraction_message), POSITIONS)
                if len(positions) == 1:
                    values["position"] = positions[0]
                if field.split(".")[1] in values:
                    request = CriteriaRequest.model_validate({"intent": "refine", "filters": values})
            if request.intent == "out_of_scope" and draft is not None and field in ("filters.club", "filters.league"):
                column, aliases = ("Team", CLUB_ALIASES) if field.endswith("club") else ("League", LEAGUE_ALIASES)
                try:
                    label = resolve_label(message, catalogue[column], aliases, field)
                    request = CriteriaRequest.model_validate({"intent": "refine", "filters": {field.split(".")[1]: label}})
                except ClarificationNeeded:
                    pass
            if request.intent == "recommend" and state["search"] is not None and not independent and not recruitment and re.search(r"^(?:et |avec |plutot |finalement |plus |moins |je prefere |je peux )", text):
                request = CriteriaRequest.model_validate({**request.model_dump(exclude_unset=True), "intent": "refine"})
            if request.intent in ("recommend", "refine", "similar"):
                #explicit mandatory foot wording takes precedence over unrelated preference cues
                feet = mentions(text, FOOT_PATTERNS)
                strict = re.search(STRICT_FOOT, text)
                if len(feet) == 1 and strict:
                    data = request.model_dump(exclude_unset=True)
                    data.setdefault("filters", {})["foot"] = feet[0]
                    data.get("preferences", {}).pop("foot", None)
                    if data.get("clarify") in ("filters.foot", "preferences.foot"):
                        data.pop("clarify")
                    request = CriteriaRequest.model_validate(data)
                age_fields = qualitative_age_fields(text)
                if request.filters.min_age is None and request.filters.max_age is None:
                    exact_age = explicit_exact_age(text)
                    if exact_age is not None and request.clarify in (None, "filters.min_age", "filters.max_age"):
                        data = request.model_dump(exclude_unset=True, exclude={"clarify"})
                        data.setdefault("filters", {}).update(min_age=exact_age, max_age=exact_age)
                        request = CriteriaRequest.model_validate(data)
                if not request.clarify:
                    #never forward an explicit but unresolved numeric or catalogue condition
                    data = request.model_dump(exclude_unset=True)
                    filters = data.get("filters", {})
                    #never discard a qualitative age constraint or invent a cutoff
                    for age_field in age_fields:
                        if age_field not in filters:
                            data["clarify"] = "filters." + age_field
                            break
                    unlimited = re.search(r"\b(?:peu importe|sans limite|sans contrainte|oublie|retire|enleve|supprime|illimite|libre|n importe)\b", text)
                    if not unlimited and not data.get("clarify"):
                        if "max_budget_eur" not in filters and re.search(r"\b(?:budget|millions?|milliers?|euros?)\b", text):
                            data["clarify"] = "filters.max_budget_eur"
                        elif not {"min_age", "max_age"}.intersection(filters) and re.search(r"\b\d{1,2} ans\b", text):
                            data["clarify"] = "filters.max_age"
                        elif "league" not in filters and re.search(r"\bchampionnat\b", text):
                            data["clarify"] = "filters.league"
                        elif "club" not in filters and request.intent != "similar" and re.search(r"\bclub\b", text):
                            data["clarify"] = "filters.club"
                    request = CriteriaRequest.model_validate(data)
        result["request"] = request
    except (ValidationError, TypeError, ValueError):
        return finish(NOT_UNDERSTOOD)
    if request.intent == "out_of_scope":
        return finish(OUT_OF_SCOPE)
    if request.intent == "tactical_advice":
        subject = message
        if not topics and contextual:
            subject = state["tactical_text"] or state["search_text"]
        selected = ids or (state["comparison_ids"] or state["last_ids"] if contextual else [])
        #a follow-up keeps the player being discussed unless another player is named
        if not selected and tactical_follow_up:
            selected = state["tactical_ids"]
        names = catalogue_mentions(text, catalogue, "Name", PLAYER_ALIASES)
        if names:
            selected = []
            for name in names:
                clubs = catalogue_mentions(text, catalogue[catalogue["Name"].eq(name)], "Team", CLUB_ALIASES)
                ref = PlayerReference(name=name, club=clubs[0] if len(clubs) == 1 else None)
                try:
                    selected.append(resolve_player(ref, catalogue))
                except ClarificationNeeded as error:
                    result["clarify"] = error.field
                    return finish(clarification_question(error, CriteriaRequest(intent="similar", players=[ref]), catalogue))
        if not topics and selected and re.search(r"\b(?:plus|moins)\b", text):
            reply = player_question(text, selected, players)
            if reply:
                attach_players(result, selected, players, archetypes)
                return finish(reply)
        position = state["search"].filters.position if state["search"] and contextual else None
        #keep already retrieved evidence in the same tactical exchange
        previous = state["tactical_sources"] if tactical_follow_up and selected == state["tactical_ids"] else []
        reuse = selection and topics.issubset({source["id"] for source in previous})
        query_subject = subject
        if tactical_follow_up and selection and not reuse:
            titles = [card["title"] for card in load_cards() if card["id"] in topics]
            query_subject = "Comment utiliser ce joueur dans ce contexte tactique : " + ", ".join(titles) + " ?" if selected else "Comment appliquer " + ", ".join(titles) + " ?"
        query = (contextual_query(query_subject, selected, players, archetypes, position) if len(selected) == 1
                 else query_subject + (" " + POSITION_LABELS.get(position, position) if position else ""))
        advice_position = position if set(selected).issubset(state["last_ids"]) else None
        reply, result["sources"] = tactical_reply(query, subject, selected, players, retrieve, contextual,
                                                  archetypes, previous if reuse else None, advice_position)
        if result["sources"] and contextual and not selected:
            reply += "\nPour choisir un joueur, décrivez d'abord le profil que vous recherchez."
        if result["sources"]:
            state["tactical_text"] = subject
        state["tactical_ids"] = selected
        if len(selected) == 1:
            state["focus_id"] = selected[0]
        #retain both options when the coach subsequently selects one of them
        state["tactical_sources"] = list({source["id"]: source for source in previous + result["sources"]}.values())
        state["tactical_pending"] = reply.startswith("Je n'ai pas trouvé de fiche suffisamment pertinente") or bool(result["sources"] and back_three(normalize_text(subject)) and not re.search(r"\b(?:3 5 2|3 4 3)\b", normalize_text(subject)))
        attach_players(result, selected, players, archetypes)
        return finish(reply)

    candidate = request
    skipped_preference = False
    try:
        if draft is not None and recruitment and request.intent == "recommend" and (draft.intent != "recommend" or draft.filters.position and request.filters.position and draft.filters.position != request.filters.position):
            draft = None
        base = draft if draft is not None else state["search"] if request.intent == "refine" else None
        if base is not None:
            ages = base.filters.model_dump(exclude_none=True)
            ages.update(request.filters.model_dump(exclude_unset=True))
            lower, upper = ages.get("min_age"), ages.get("max_age")
            if lower is not None and upper is not None and lower > upper:
                safe_base = CriteriaRequest.model_validate(without_conflicting_bounds(base.model_dump(exclude_unset=True), "age_bounds"))
                safe_turn = CriteriaRequest.model_validate(without_conflicting_bounds(request.model_dump(exclude_unset=True), "age_bounds"))
                return save_conflict("age_bounds", lower, upper, merge_pending(safe_base, safe_turn, None))
        if draft is not None:
            candidate = merge_pending(draft, request, field)
            #a preference is optional: asking the same question again would block the coach
            if field and field.startswith("preferences.") and candidate.clarify == field:
                candidate = CriteriaRequest.model_validate(candidate.model_dump(exclude_unset=True, exclude={"clarify"}))
                skipped_preference = True
        elif request.intent == "refine":
            active = state["search"] if not independent else None
            if active is not None and request.clarify:
                changes = request.model_dump(exclude_unset=True, exclude={"clarify"})
                candidate = update_search(active, CriteriaRequest.model_validate(changes)) if changes.keys() - {"intent"} else active
                data = candidate.model_dump(exclude_unset=True)
                section, _, key = request.clarify.partition(".")
                if key:
                    data.get(section, {}).pop(key, None)
                elif request.clarify == "players":
                    data.pop("players", None)
                candidate = CriteriaRequest.model_validate({**data, "clarify": request.clarify})
            else:
                candidate = update_search(active, request)
        if request.intent == "similar" and ids and state["search"] is not None and not independent and draft is None:
            active = state["search"]
            data = active.model_dump(exclude_unset=True, exclude={"clarify", "players"})
            data["intent"] = "similar"
            if request.clarify and "." in request.clarify:
                section, key = request.clarify.split(".", 1)
                data.get(section, {}).pop(key, None)
            candidate = merge_pending(CriteriaRequest.model_validate(data), request, request.clarify)
        if candidate.intent in ("recommend", "similar") and not candidate.filters.position and not candidate.clarify and re.search(r"\b(?:milieu|defenseur|lateral|ailier|meneur de jeu)\b", text):
            candidate = CriteriaRequest.model_validate({**candidate.model_dump(exclude_unset=True), "clarify": "filters.position"})
        if draft is not None and candidate.intent in ("recommend", "similar") and not candidate.clarify:
            #a different clarification may have been answered before the age question
            for age_field in qualitative_age_fields(normalize_text(state["pending_text"])):
                if getattr(candidate.filters, age_field) is None and age_field not in request.filters.model_fields_set:
                    candidate = CriteriaRequest.model_validate({**candidate.model_dump(exclude_unset=True), "clarify": "filters." + age_field})
                    break
        if candidate.intent == "similar" and candidate.players and candidate.filters.position and not candidate.players[0].club:
            reference = candidate.players[0]
            key = normalize_text(PLAYER_ALIASES.get(normalize_text(reference.name), reference.name))
            matches = players.loc[players["Name"].map(normalize_text).eq(key)]
            if len(matches) > 1:
                position = candidate.filters.position
                eligible = matches.loc[can_play(matches, position)]
                if len(eligible) == 1:
                    row = eligible.iloc[0]
                    data = candidate.model_dump(exclude_unset=True)
                    data["players"] = [{"name": row["Name"], "club": row["Team"]}]
                    candidate = CriteriaRequest.model_validate(data)
        checked, player_ids = validate_catalogue(candidate, catalogue)
    except ClarificationNeeded as error:
        state["pending"] = candidate if candidate.intent != "refine" else None
        state["pending_text"] = (state["pending_text"] + " " + message).strip() if draft is not None else message
        state["pending_field"] = error.field
        state["compare_draft"] = candidate if candidate.intent == "compare" else None
        result["clarify"] = error.field
        reply = clarification_question(error, candidate, catalogue)
        if error.field == "players" and candidate.players:
            #keep valid or ambiguous references; an absent player must not appear in the recruitment card
            known = {normalize_text(name) for name in catalogue["Name"].dropna()}
            remaining = [ref for ref in candidate.players if normalize_text(PLAYER_ALIASES.get(normalize_text(ref.name), ref.name)) in known]
            if len(remaining) != len(candidate.players):
                data = candidate.model_dump(exclude_unset=True, exclude={"players", "clarify"})
                if remaining:
                    data["players"] = [ref.model_dump(exclude_none=True) for ref in remaining]
                data["clarify"] = "players"
                state["pending"] = CriteriaRequest.model_validate(data)
                state["compare_draft"] = state["pending"] if candidate.intent == "compare" else None
        state["messages"].extend([{"role": "user", "content": extraction_message},
                                  {"role": "assistant", "content": candidate.model_dump_json(exclude_unset=True) + "\nRelance visible : " + reply}])
        return finish(reply)
    except (ValidationError, ValueError):
        return finish(INCONSISTENT)

    if checked.intent == "compare":
        results = compare_players(player_ids, players)
        state["comparison_ids"] = player_ids
        comparison_text = " ".join([state["pending_text"] if draft is not None else "", message])
        positions = players.loc[players["player_id"].isin(player_ids), "Position"]
        comparison_position = "GK" if positions.eq("GK").all() else "outfield" if positions.ne("GK").all() else None
        requested_attributes = attribute_mentions(normalize_text(comparison_text), comparison_position, RATING_ATTRIBUTES)
    else:
        results = (recommend_players(checked, players, top_k) if checked.intent == "recommend"
                   else similar_players(checked, player_ids[0], players, top_k))
        reference = players.set_index("player_id").loc[player_ids[0]] if player_ids else None
        player_ids = results["player_id"].astype(int).tolist()
        state["last_ids"] = player_ids
        state["comparison_ids"] = []
        state["search"] = checked
        if draft is not None:
            state["search_text"] = (state["pending_text"] + " " + message).strip()
        elif request.intent == "refine":
            state["search_text"] = (state["search_text"] + " " + message).strip()
        else:
            state["search_text"] = message
            state["tactical_text"] = ""
    state["pending"] = state["pending_field"] = state["compare_draft"] = None
    state["focus_id"] = None
    state["fact_question"] = ""
    state["conflict_bounds"] = {}
    state["pending_text"] = ""
    state["tactical_pending"] = False
    state["tactical_ids"] = []
    state["tactical_sources"] = []
    if independent:
        state["messages"] = []
    state["messages"].extend([{"role": "user", "content": extraction_message},
                              {"role": "assistant", "content": checked.model_dump_json(exclude_unset=True)}])
    result.update(request=checked, results=results)
    attach_players(result, player_ids, players, archetypes)
    details = result["player_details"]
    if checked.intent == "compare":
        attrs = list(GK_ATTRIBUTES if details["Position"].eq("GK").all() else SUMMARY_ATTRIBUTES)
        active = state["search"] if set(player_ids).issubset(state["last_ids"]) else None
        priorities = requested_attributes or (active.preferences.attributes or [] if active else [])
        conclusion, relevant = comparison_summary(details, active, state["last_ids"] if active else None, requested_attributes)
        for attribute in dict.fromkeys([*priorities, *relevant]):
            if attribute not in results.index:
                results.loc[attribute] = details[attribute].tolist()
        attrs = list(dict.fromkeys([*priorities, *relevant, *attrs]))
        result["comparison_attributes"] = attrs
        result["comparison_priorities"] = priorities
        result["comparison_search"] = active
        result["display_reply"] = conclusion
        reply = compare_reply(results, result["archetypes"], player_ids, attrs) + "\n\n" + conclusion
    else:
        result["reference"] = reference
        result["explanations"] = recommendation_explanations(results, checked, result["archetypes"], reference, details)
        result["display_reply"] = recommendation_summary(results, checked, reference)
        reply = recommendation_reply(results, checked, result["archetypes"], reference, details, result["explanations"])
        if skipped_preference:
            reply = PREFERENCE_SKIPPED + "\n\n" + reply
            result["display_reply"] = PREFERENCE_SKIPPED + "\n\n" + result["display_reply"]
    subject = mixed[1] if len(mixed) > 1 else state["search_text"] if draft is not None else message
    subject_text = normalize_text(subject)
    specific_role = re.search(r"\b(?:piston|regista|faux neuf|box to box|lateral inverse|lateral rentrant|gardien relanceur|attaquant pivot|ailier rentrant)\b", subject_text)
    if len(mixed) > 1 or request.preferences.tactical_role or specific_role or topic_ids(subject_text) and re.search(r"\b(?:role|systeme|formation|pressing|defense a trois|dans un [345] )\b", subject_text):
        advice, result["sources"] = tactical_reply(subject, subject, player_ids, players, retrieve, archetypes=archetypes,
                                                   position=checked.filters.position)
        reply += "\n\n" + advice
        result["display_reply"] += "\n\n" + advice
        if result["sources"]:
            state["tactical_text"] = subject
            state["tactical_ids"] = player_ids
            state["tactical_sources"] = result["sources"]
            state["tactical_pending"] = back_three(subject_text) and not re.search(r"\b(?:3 5 2|3 4 3)\b", subject_text)
    return finish(reply)


def main():
    """Run the actual local chatbot in a terminal; load resources once."""
    import sys

    from src.criteria_schema import load_catalogue
    from src.extraction_model import load_extractor
    from src.recommender import load_players
    from src.tactical_rag import load_index, load_reranker, retrieve

    #bitsandbytes probes native commands on import; their console output must match UTF-8 mode
    previous_codepage = None
    if sys.platform == "win32" and sys.flags.utf8_mode:
        import ctypes

        console = ctypes.windll.kernel32
        codepage = console.GetConsoleOutputCP()
        if codepage and codepage != 65001 and console.SetConsoleOutputCP(65001):
            previous_codepage = codepage

    try:
        players = load_players()
        catalogue = load_catalogue()
        archetypes = load_archetypes()
        print("Chargement du modèle ScoutBot…", flush=True)
        extract = load_extractor(catalogue)
        print("Préparation des connaissances tactiques…", flush=True)
        try:
            load_index()
            load_reranker()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            print(f"Conseils tactiques indisponibles : {error}")
            retrieve = None
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Impossible de charger ScoutBot : {error}")
        return 1
    finally:
        if previous_codepage is not None:
            console.SetConsoleOutputCP(previous_codepage)
    state = new_state()
    print("ScoutBot : Bonjour coach ! Quel joueur recherchez-vous ? (/quit pour quitter)")
    while True:
        try:
            message = input("\nCoach : ")
        except (EOFError, KeyboardInterrupt):
            break
        if message.strip().lower() == "/quit":
            break
        result = answer(message, state, extract, players, catalogue, archetypes=archetypes, retrieve=retrieve)
        print("ScoutBot : " + result["reply"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
