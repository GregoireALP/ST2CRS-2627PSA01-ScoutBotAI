"""Combine the learned extractor with explicit football vocabulary and catalogue checks."""

import json
import re
from decimal import Decimal
from typing import get_args

from unidecode import unidecode
from pydantic import ValidationError

from src.criteria_schema import (
    AMBIGUOUS_CLUB_ALIASES, CLUB_ALIASES, LEAGUE_ALIASES, PLAYER_ALIASES, ClarificationNeeded,
    CriteriaRequest, Intent, missing_information, split_play_styles, update_search, validate_catalogue,
)
from src.data.join_players import normalize_text
from src.extraction_optimization import generate_batch, normalize_output, set_system_prompt


POSITIONS = {
    "GK": r"gardien|portier|goal", "CB": r"defenseur central|defense centrale|centrale de defense|central|stoppeur|charniere|defenseur de l axe",
    "LB": r"(?:arriere|lateral) gauche", "RB": r"(?:arriere|lateral) droit",
    "CDM": r"milieu defensif|sentinelle|numero 6|mdc", "CM": r"milieu central|milieu axial|numero 8|relayeur|mc",
    "CAM": r"milieu offensif(?: axial)?|numero 10|meneur de jeu(?: avance| offensif)?(?! (?:recule|bas|en retrait))", "LM": r"milieu gauche", "RM": r"milieu droit",
    "LW": r"ailier gauche|a gauche un ailier", "RW": r"ailier droit|a droite un ailier", "ST": r"avant centre|buteur|(?<!vitesse de )pointe|numero 9|numero neuf|attaquant central|attaquant",
}

#explicit meanings; distinguish global ratings from individual skills
ATTRIBUTES = {
    "PAC": r"vitesse globale|note (?:globale|generale) (?:de|en) vitesse|rapide|rapidite|vitesse|du rythme",
    "SHO": r"note (?:globale|generale) (?:de|en) tir|tir global|note de tir tous types confondus|tirs?",
    "PAS": r"passe globale|note (?:globale|generale) (?:de|en) passe|qualite (?:de )?passe globale",
    "DRI": r"dribble global|note (?:globale|generale) (?:de|en) dribble",
    "DEF": r"defense globale|note (?:globale|generale) (?:de|en) defense",
    "PHY": r"physique global|note (?:globale|generale) (?:du|de|en) physique|note physique(?: dans son ensemble| generale)?",
    "Acceleration": r"acceleration|demarrage|premiers metres|premiers appuis|demarre vite|rapide au demarrage",
    "Sprint Speed": r"vitesse de pointe|pleine vitesse|vitesse maximale|sprint rapide|sprints?",
    "Positioning": r"placement offensif|se placer (?:devant le but|dans la surface)|bien place devant le but",
    "Finishing": r"finition|finisseurs?|finisseuses?|finit bien|sait finir|conclure (?:ses|les) occasions|convertir (?:ses|les) occasions|realiste devant le but",
    "Shot Power": r"puissance (?:de frappe|de tir)|frappes puissantes|frapper (?:avec puissance|fort)|puissant dans ses frappes",
    "Long Shots": r"tirs? de loin|frappes? de loin|tirer de loin|frapper de loin|tirs? a distance",
    "Volleys": r"volees?|reprises? de volee",
    "Penalties": r"penalt(?:y|ies)",
    "Vision": r"vision(?: du jeu)?|voit des solutions de passe|voir les solutions de passe",
    "Crossing": r"centrer|centreur|centres|un centre|ballons centres",
    "Free Kick Accuracy": r"coups? francs?(?: directs?)?",
    "Short Passing": r"passes? courtes?",
    "Long Passing": r"passes? longues?|(?<=passes courtes et )longues|jeu long|transmissions? longues?",
    "Curve": r"effet (?:au ballon|du ballon)|rotation (?:du ballon|dans ses ballons)|enrouler le ballon",
    "Dribbling": r"dribbles?|dribblant|dribbleur|elimination balle au pied|un contre un",
    "Agility": r"agilite|agile|changements? de direction|change vite de direction",
    "Balance": r"equilibre|stabilite (?:du corps|apres un contact)|rester sur ses appuis",
    "Reactions": r"reactions?|reactif aux changements|reactivite",
    "Ball Control": r"controle(?:r)? (?:bien )?le ballon|controle de balle|premier controle|toucher de balle",
    "Composure": r"sang froid|garder son calme|garde son calme|calme sous pression",
    "Interceptions": r"interceptions?|intercepter|couper les trajectoires",
    "Heading Accuracy": r"jeu de tete|tetes? precises?|precision (?:de la|des) tete|(?:bon|fort|excellent|efficace|adroit) (?:de la tete|au jeu de tete|dans le jeu aerien|dans les airs)|jeu aerien",
    "Def Awareness": r"placement defensif|sens du marquage|lecture defensive",
    "Standing Tackle": r"tacles? debout|tacler debout",
    "Sliding Tackle": r"tacles? glisses?|tacler au sol",
    "Jumping": r"detente|sauter haut|saute haut|hauteur de saut",
    "Stamina": r"endurance|endurant|repeter les efforts|tenir tout le match",
    "Strength": r"force(?: physique)?|costauds?|costaudes?|fort(?:e)? physiquement|solide au contact|tenir les contacts",
    "Aggression": r"agressivite|agressif dans les duels",
    "GK Diving": r"plongeons?|plonger|se detendre sur le cote",
    "GK Handling": r"prises? de balle|retenir les tirs|bloquer les tirs",
    "GK Kicking": r"degagements? au pied|relances? au pied|relance bien au pied",
    "GK Positioning": r"se placer dans (?:sa cage|son but)|placement du gardien",
    "GK Reflexes": r"reflexes(?: du gardien)?|arrets reflexes",
}

FOOT_PATTERNS = {"Left": r"gauchers?|gaucheres?|pied gauche", "Right": r"droitiers?|droitieres?|pied droit"}
STRICT_FOOT = (r"\b(?:obligatoirement|imperativement|exclusivement|uniquement|seulement|rien que|doit etre|doivent etre)\b"
               r".{0,30}\b(?:gauchers?|gaucheres?|droitiers?|droitieres?|pied gauche|pied droit)\b|"
               r"\b(?:gauchers?|gaucheres?|droitiers?|droitieres?|pied gauche|pied droit)\b"
               r".{0,15}\b(?:obligatoires?|imperatifs?|exiges?|uniquement|exclusivement|seulement)\b")
#weaker evidence is used only when qwen identifies the corresponding quality
SEMANTIC_CUES = {
    "Acceleration": r"premiers pas|explosif|explosivite",
    "Sprint Speed": r"courses longues|en pleine course",
    "Stamina": r"fatigue|efforts repetes|encha[iî]ner les courses|revenir defendre",
    "Strength": r"resister aux contacts|resister au duel|proteger le ballon",
    "Vision": r"voir les partenaires|voir les espaces|solutions de passe",
    "Positioning": r"se rendre disponible devant|se deplacer dans la surface",
    "Finishing": r"transformer ses occasions|transformer les occasions|ne pas gacher",
    "Dribbling": r"eliminer son adversaire|passer son adversaire|percutant balle au pied",
    "Ball Control": r"recevoir proprement|maitriser la reception|dompter le ballon",
    "Composure": r"ne pas paniquer|lucide sous pression",
    "Interceptions": r"anticiper les transmissions|couper les lignes de passe",
    "Heading Accuracy": r"diriger ses tetes|orienter ses tetes|jeu aerien|duels aeriens",
    "Def Awareness": r"lire les appels|suivre le marquage|anticiper defensivement",
    "GK Handling": r"ne pas relacher le ballon|bloquer la frappe",
    "GK Reflexes": r"arreter a bout portant|reagir a bout portant",
    "PAS": r"qualite des transmissions|bon passeur|qualite de passe",
}


def mentions(text, vocabulary):
    """Return matches in text order, preferring the longest overlapping expression."""
    spans = []
    for label, pattern in vocabulary.items():
        for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
            if re.search(r"\b(?:sans|sans conserver|pas de|pas besoin d?e?|oublie|retire|ne conserve pas|sauf|exclus|evite|hors)\s+(?:(?:la|le|les|l|un|une|d|de|du|des|au|aux|joueurs?|bon|bonne|excellent|excellente)\s+){0,5}$", text[max(0, match.start()-65):match.start()]):
                continue
            spans.append((match.start(), match.end(), label))
    selected = []
    for start, end, label in sorted(spans, key=lambda span: (span[0], -(span[1]-span[0]))):
        if not any(start < right and end > left for left, right, _ in selected):
            selected.append((start, end, label))
    return list(dict.fromkeys(label for _, _, label in selected))


def attribute_mentions(text, position=None, vocabulary=None):
    """Use the role to interpret broad ball distribution terms."""
    vocabulary = dict(ATTRIBUTES if vocabulary is None else vocabulary)
    if position == "GK":
        vocabulary["GK Kicking"] += r"|jeu au pied|relances?|relanceur"
    attributes = mentions(text, vocabulary)
    if position and position != "GK":
        attributes = [label for label in attributes if not label.startswith("GK ")]
        if mentions(text, {"distribution": r"(?:bon|bonne|fort|excellent|a l aise) (?:a la|en) relance|qualite (?:de|a la) relance|relanceur|jeu au pied"}):
            attributes = list(dict.fromkeys([*attributes, "Short Passing", "Long Passing"]))
    return attributes


def removed_filters(text):
    """Recognise explicit releases of constraints, including generic age limits."""
    values = {}
    release = r"(?:retire|enleve|supprime|oublie|abandonne|leve|peu importe|indifferent|sans|pas de|plus de|aucune?|ne (?:veux|souhaite) plus)"
    connector = r"(?:\s+(?:la|le|les|l|d|de|du|des|sur|pour|concernant|enfin|cette|mon|ma|tout|toute|limites?|limiter|contraintes?|preferences?|exigences?|filtres?|bornes?|conditions?)){0,7}\s+"
    terms = {"max_budget_eur": r"budget|plafond (?:financier|budgetaire)", "league": r"championnats?|ligues?",
             "club": r"clubs?", "foot": r"pied(?: fort)?", "position": r"postes?"}
    for field, term in terms.items():
        if re.search(r"\b" + release + connector + r"(?:" + term + r")\b", text) or re.search(r"\b(?:" + term + r")\s+(?:libre|illimite|indifferent|peu importe|retire|enleve|supprime)\b", text):
            values[field] = None
    if re.search(r"\b(?:tous|toutes) (?:les )?(?:championnats|ligues)\b", text):
        values["league"] = None
    if re.search(r"\btous (?:les )?clubs\b", text):
        values["club"] = None
    if re.search(r"\b" + release + connector + r"(?:age|(?:borne|limite) (?:minimale|maximale|basse|haute)|(?:minimum|maximum) d age)\b", text):
        minimum = re.search(r"\b(?:age minimum|borne basse|borne minimale|limite basse|minimum d age)\b", text)
        maximum = re.search(r"\b(?:age maximum|borne haute|borne maximale|limite haute|maximum d age)\b", text)
        if minimum or not maximum:
            values["min_age"] = None
        if maximum or not minimum:
            values["max_age"] = None
    return values


def budget_amounts(question):
    """Return each explicit amount in euros with its surrounding wording."""
    text = unidecode(question).lower().replace("\u202f", " ").replace("\xa0", " ")
    #a shared currency unit applies to both explicitly qualified amounts
    qualifier = r"(?:pas moins de|pas plus de|au moins|au plus|au maximum|minimum|maximum|moins de|plus de)"
    number = r"\d+(?:[,.]\d+)?"
    text = re.sub(rf"({qualifier}\s+{number})\s+(et|mais)\s+({qualifier}\s+{number})\s+(millions?|milliers?|euros?|m\s*eur|k\s*eur)\b",
                  r"\1 \4 \2 \3 \4", text)
    amount = r"(\d{1,3}(?:[ .]\d{3})+(?:,\d+)?|\d+(?:[,.]\d+)?|un)"
    budgets = list(re.finditer(amount + r"\s*(millions?\b(?:\s*d[' ]?euros?)?|m\s*eur(?:os?)?\b|k\s*(?:eur(?:os?)?)?\b|milliers?\b(?:\s*d[' ]?euros?)?|eur(?:os?)?\b|m\b)", text))
    budgets = [match for match in budgets if match[2] != "m" or re.search(r"\b(?:budget|max|maximum|plafond|cout|euros|millions)\b", text)]
    amounts = []
    for match in budgets:
        number = match[1].replace(" ", "")
        if number == "un":
            number = "1"
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", number):
            number = number.replace(".", "")
        unit = match[2]
        factor = 1000000 if unit.startswith("m") and not unit.startswith("millier") else 1000 if unit.startswith(("k", "millier")) else 1
        budget = int(Decimal(number.replace(",", ".")) * factor)
        before = text[max(0, match.start()-35):match.start()]
        after = text[match.end():match.end()+30]
        amounts.append((budget, before, after))
    return amounts


def budget_bounds(question):
    """Inspect explicit lower and upper budget bounds without adding a ranking filter."""
    bounds = {}
    amounts = budget_amounts(question)
    for budget, before, after in amounts:
        if re.search(r"(?:pas moins de|au moins|minimum|a partir de)\s*$", before):
            bounds["min"] = budget
        elif re.search(r"(?:pas plus de|au maximum|maximum|au plus|plafond de)\s*$", before):
            bounds["max"] = budget
        elif re.search(r"(?:plus de|plus d'|superieur a)\s*$", before):
            bounds["min"] = budget + 1
        elif re.search(r"(?:moins de|moins d'|inferieur a|en dessous de)\s*$", before):
            bounds["max"] = budget - 1
        elif re.match(r"\s*(?:minimum|au moins|ou plus)\b", after):
            bounds["min"] = budget
        elif re.match(r"\s*(?:maximum|max|au plus|ou moins)\b", after):
            bounds["max"] = budget
        elif len(amounts) == 1:
            bounds["max"] = budget
    return bounds


def numeric_filters(question, refine):
    """Read explicit euro amounts and integer age bounds, with strict inequalities."""
    text = unidecode(question).lower().replace("\u202f", " ").replace("\xa0", " ")
    qualifier = r"(?:pas moins de|pas plus de|au moins|au plus|au maximum|minimum|maximum|moins de|plus de)"
    text = re.sub(rf"({qualifier}\s+\d{{1,2}})\s+(et|mais)\s+({qualifier}\s+\d{{1,2}}\s+ans)\b",
                  r"\1 ans \2 \3", text)
    values = {}
    budgets = budget_amounts(question)
    if len(budgets) == 1:
        bounds = budget_bounds(question)
        if bounds.get("max", -1) >= 0:
            values["max_budget_eur"] = bounds["max"]
    age_range = re.search(r"\b(?:entre\s+|de\s+)?(\d{1,2})\s*(?:a|et|-)\s*(\d{1,2})\s*ans\b", text)
    if age_range:
        values["min_age"], values["max_age"] = map(int, age_range.groups())
    else:
        for match in re.finditer(r"\b(\d{1,2})\s*ans\b", text):
            age = int(match[1])
            before, after = text[max(0, match.start()-45):match.start()], text[match.end():match.end()+30]
            if re.search(r"(?:pas plus de|pas au dela de)\s*$", before):
                values["max_age"] = age
            elif re.search(r"(?:pas moins de|au moins|minimum|a partir de)\s*$", before) or re.match(r"\s*(?:au moins|minimum|ou plus)", after):
                values["min_age"] = age
            elif re.search(r"(?:moins de|inferieur a)\s*$", before):
                values["max_age"] = age - 1
            elif re.search(r"(?:plus de|superieur a)\s*$", before):
                values["min_age"] = age + 1
            elif re.search(r"(?:max(?:imum)?|au plus|jusqu.a|limite a|pas plus de)\s*$", before) or re.match(r"\s*(?:max(?:imum)?|au plus|ou moins)", after):
                values["max_age"] = age
            elif re.match(r"\s*(?:exactement|tout juste)", after):
                values.update(min_age=age, max_age=age)
    return {**removed_filters(normalize_text(question)), **values} if refine else values


def catalogue_mentions(text, catalogue, column, aliases, raw_labels=()):
    """Match complete catalogue labels or documented aliases, without fuzzy guesses."""
    labels = {normalize_text(label): label for label in catalogue[column].dropna().unique()}
    labels.update({normalize_text(alias): label for alias, label in aliases.items() if label in labels.values()})
    #short player names are allowed only when the model identified them or a full label is present
    if column == "Name":
        supported = {normalize_text(label) for label in raw_labels}
        labels = {key: label for key, label in labels.items() if len(key) >= 4 or key in supported}
    patterns = {}
    for key, label in labels.items():
        patterns.setdefault(label, []).append(re.escape(key))
    found = mentions(text, {label: "|".join(keys) for label, keys in patterns.items()})
    if column == "Team":
        #short names shared by several clubs must not resolve to the model's guess
        for alias, clubs in AMBIGUOUS_CLUB_ALIASES.items():
            if text != alias and not re.search(r"\b(?:du|de|d|a|au|chez|club)\s+" + re.escape(alias) + r"\b", text):
                continue
            complete = any(key != alias and re.search(r"\b" + re.escape(alias) + r"\b", key)
                           and re.search(r"\b" + re.escape(key) + r"\b", text)
                           and label in found for key, label in labels.items())
            if not complete:
                found.extend(club for club in clubs if club in labels.values())
    return list(dict.fromkeys(found))


def parse_object(raw, catalogue):
    try:
        value = json.loads(normalize_output(raw, catalogue))
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def previous_search(messages):
    """Rebuild the active search from earlier structured turns when a list is amended."""
    active = None
    for message in messages[:-1]:
        if message["role"] != "assistant":
            continue
        try:
            request = CriteriaRequest.model_validate_json(message["content"].split("\nRelance visible :", 1)[0])
            active = update_search(active, request)
        except (ValidationError, ClarificationNeeded, ValueError):
            continue
    return active


def hybrid_output(messages, raw, catalogue, use_model=True):
    """Ground explicit constraints and keep the model's semantic interpretation where supported."""
    question = messages[-1]["content"]
    text = normalize_text(question)
    data = parse_object(raw, catalogue) if use_model else {}
    model_intent = data.get("intent")
    if model_intent not in get_args(Intent):
        model_intent = None
    history = any(message["role"] == "assistant" for message in messages[:-1])
    raw_players = data.get("players") if isinstance(data.get("players"), list) else []
    raw_names = [p.get("name", "") for p in raw_players if isinstance(p, dict)]
    compare = re.search(r"\b(?:compar(?:e|er|aison|atif)|cote a cote|departager|opposer|differences entre|entre .+ et .+ (?:profils|qui|lequel|laquelle))\b", text)
    similar = re.search(r"\b(?:similaires?|ressembl\w*|proches?|alternative|alternatives|meme (?:type|style)|profil du type|comparable a|dans le style d(?:e)?|du style d(?:e)?|a la facon d(?:e)?)\b", text)
    foot_amendment = (mentions(text, FOOT_PATTERNS) and not mentions(text, POSITIONS)
                      and not re.search(r"\b(?:je cherche|je recherche|nouvelle recherche|recrute)\b", text)
                      and (re.search(STRICT_FOOT, text) or re.match(r"^(?:et|avec|je prefere)\b", text)))
    new_search = re.search(r"\b(?:je cherche|je recherche|je veux un|je voudrais un|nouvelle recherche|recrute)\b", text)
    refine = history and (re.search(r"\b(?:finalement|plutot|desormais|retire|enleve|oublie|supprime|remplace|ajoute|ne .*plus|reduit|reduis|maintenant|limite|descendre)\b", text)
                          or foot_amendment or (removed_filters(text) and not new_search))
    if compare:
        intent = "compare"
    elif similar:
        intent = "similar"
    elif history and re.search(r"\b(?:nouvelle recherche|repars de zero|autre recrutement)\b", text):
        intent = "recommend"
    elif refine:
        intent = "refine"
    elif (new_search or re.match(r"^(?:un|une|des|cherche|recherche)\b", text)) and re.search(r"\b(?:meneur de jeu|meneur recule)\b", text):
        intent = "recommend"
    elif model_intent and (model_intent != "refine" or history):
        intent = model_intent
    elif re.search(r"\b(?:regle du|arbitrage|var|resultat du|vainqueur du)\b", text):
        intent = "out_of_scope"
    elif re.search(r"^(?:comment|quels? (?:sont|deplacements)|quelle difference tactique)", text):
        intent = "tactical_advice"
    elif mentions(text, POSITIONS) or numeric_filters(question, False) or re.search(r"\b(?:recrue|recruter|joueur|budget|millions)\b", text):
        intent = "recommend"
    else:
        intent = "out_of_scope"
    result = {"intent": intent}
    #the contract only accepts intent for these two requests
    if intent in ("tactical_advice", "out_of_scope"):
        return json.dumps(result, ensure_ascii=False)

    if intent in ("compare", "similar"):
        names = catalogue_mentions(text, catalogue, "Name", PLAYER_ALIASES, raw_names)
        references = []
        for name in names:
            ref = {"name": name}
            clubs = catalogue.loc[catalogue["Name"].eq(name), "Team"].unique()
            supplied = catalogue_mentions(text, catalogue[catalogue["Team"].isin(clubs)], "Team", CLUB_ALIASES)
            if len(supplied) == 1:
                ref["club"] = supplied[0]
            references.append(ref)
        #retain the model's explicit name if the exact catalogue lookup cannot resolve it yet
        if not references:
            for ref in raw_players:
                if isinstance(ref, dict) and isinstance(ref.get("name"), str) and normalize_text(ref["name"]) and re.search(r"\b" + re.escape(normalize_text(ref["name"])) + r"\b", text):
                    references.append({"name": ref["name"], **({"club": ref["club"]} if isinstance(ref.get("club"), str) and normalize_text(ref["club"]) in text else {})})
        maximum = 2 if intent == "compare" else 1
        if len(references) <= maximum and references:
            result["players"] = references
        if len(references) != maximum:
            result["clarify"] = "players"
        if intent == "compare":
            return checked_output(result, catalogue)

    filters = numeric_filters(question, intent == "refine")
    preferences = {}
    positions = mentions(text, POSITIONS)
    if "CAM" in positions and "meneur de jeu" in text and len(positions) > 1 and not re.search(r"\b(?:milieu offensif|numero 10)\b", text):
        positions.remove("CAM")
    if len(positions) == 1:
        filters["position"] = positions[0]
    elif len(positions) > 1:
        result.setdefault("clarify", "filters.position")
    #an attribute phrase is evidence of a preference, even if the model omitted it
    model_preferences = data.get("preferences") if isinstance(data.get("preferences"), dict) else {}
    vocabulary = ATTRIBUTES.copy()
    if isinstance(model_preferences.get("attributes"), list):
        for label, cue in SEMANTIC_CUES.items():
            if label in model_preferences["attributes"]:
                vocabulary[label] += "|" + cue
    active = previous_search(messages) if intent == "refine" else None
    position = filters.get("position") or (active.filters.position if active else None)
    attributes = attribute_mentions(text, position, vocabulary)
    if attributes:
        preferences["attributes"] = attributes
    if intent == "refine" and re.search(r"(?:oublie|retire|supprime|enleve).{0,30}(?:qualites|attributs)", text):
        preferences["attributes"] = None
    if intent == "refine" and re.search(r"\bremplace\b.*\bpar\b", text):
        replacement = text.split(" par ", 1)[-1]
        selected = mentions(replacement, ATTRIBUTES)
        if selected:
            preferences["attributes"] = selected
    elif intent == "refine" and re.search(r"\b(?:ajoute|en plus|egalement)\b", text) and attributes:
        active = previous_search(messages)
        if active is not None:
            preferences["attributes"] = list(dict.fromkeys((active.preferences.attributes or []) + attributes))
        else:
            result.setdefault("clarify", "preferences.attributes")
            preferences.pop("attributes", None)
    feet = mentions(text, FOOT_PATTERNS)
    if intent == "refine" and "foot" in filters and filters["foot"] is None:
        preferences["foot"] = None
    if len(feet) == 1 and not re.search(r"(?:peu importe|indifferent|sans exigence|pas besoin|ne filtre pas|sans preference).{0,25}pied", text):
        section = preferences if not re.search(STRICT_FOOT, text) and re.search(r"\b(?:prefer\w*|si possible|plutot|sans obligation)\b", text) else filters
        section["foot"] = feet[0]
    elif len(feet) > 1 and intent == "refine" and "foot" in filters and filters["foot"] is None and re.search(r"\b(?:prefer\w*|sans obligation)\b", text):
        preferences["foot"] = feet[-1]
    elif len(feet) > 1:
        result.setdefault("clarify", "filters.foot")

    for field, column, aliases in [("club", "Team", CLUB_ALIASES), ("league", "League", {**LEAGUE_ALIASES, "championnat espagnol": "LALIGA EA SPORTS", "championnat italien": "Serie A Enilive", "liga": "LALIGA EA SPORTS"})]:
        if field in filters or (intent == "similar" and field == "club"):
            continue
        labels = catalogue_mentions(text, catalogue, column, aliases)
        if len(labels) == 1:
            filters[field] = labels[0]
        elif len(labels) > 1:
            result.setdefault("clarify", "filters." + field)
    #roles express open-ended tactical meaning; keep them when the request actually describes a role
    role = model_preferences.get("tactical_role")
    if isinstance(role, str) and re.search(r"\b(?:role|tactique|pressing|repique|rentre dans|relance|box to box|pivot|fixe|fixer|profondeur|couverture|meneur de jeu|lateral offensif)\b", text):
        preferences["tactical_role"] = role
    if "playstyle" in text or "style de jeu" in text:
        styles = {label for cell in catalogue["play style"].dropna().unique() for label in split_play_styles(cell)}
        found = []
        for style in sorted({label.removesuffix("+") for label in styles}):
            match = re.search(r"\b" + re.escape(normalize_text(style)) + r"\b", text)
            if match:
                explicit_plus = re.search(re.escape(style) + r"\s*\+", question, re.IGNORECASE)
                found.append(style + "+" if explicit_plus else style)
        if found:
            preferences["play_styles"] = sorted(found)
    #keep explicit ambiguity identified by the model only if the corresponding value is absent
    clarify = data.get("clarify")
    if isinstance(clarify, str) and re.search(r"\b(?:hesit\w*|pas encore|pas decide|ne sais pas|a determiner|reste a|tranch\w*|ambigu\w*)\b", text):
        if clarify in ("players", "filters.position", "filters.min_age", "filters.max_age", "filters.max_budget_eur", "preferences.attributes"):
            section, _, key = clarify.partition(".")
            if section != "players" and key not in (filters if section == "filters" else preferences):
                result.setdefault("clarify", clarify)
    if re.search(r"\b(?:pas encore|ne sais pas|pas decide|reste a|tranch\w*)\b", text):
        for field, term in [("max_budget_eur", "budget"), ("min_age", "age minimum"), ("max_age", "age maximum|limite d age")]:
            if field not in filters and re.search(r"\b(?:" + term + r")\b", text):
                result.setdefault("clarify", "filters." + field)
    if filters:
        result["filters"] = filters
    if preferences:
        result["preferences"] = preferences
    if intent == "recommend" and not filters and not preferences:
        result.setdefault("clarify", "filters.position")
    #never broaden a search when the model found a constraint but its explicit value is unresolved
    model_filters = data.get("filters") if isinstance(data.get("filters"), dict) else {}
    age_unlimited = bool({"min_age", "max_age"}.intersection(removed_filters(text)))
    budget_unlimited = "max_budget_eur" in removed_filters(text)
    if not position and re.search(r"\b(?:meneur de jeu (?:recule|bas|en retrait)|meneur recule|jeu au pied|a la relance)\b", text):
        result.setdefault("clarify", "filters.position")
    if not budget_unlimited and "max_budget_eur" not in filters and re.search(r"\b(?:budget|plafond financier|millions?|euros?|meur|keur)\b", text):
        if "max_budget_eur" in model_filters or re.search(r"\b(?:budget|plafond financier)\b", text):
            result.setdefault("clarify", "filters.max_budget_eur")
    if not age_unlimited and not ({"min_age", "max_age"} & filters.keys()) and re.search(r"\b(?:age|ans)\b", text):
        for field in ("min_age", "max_age"):
            if field in model_filters and model_filters[field] is not None:
                result.setdefault("clarify", "filters." + field)
    if "position" not in filters and "position" in model_filters and re.search(r"\b(?:lateral|arriere|ailier|milieu|defenseur)\b", text):
        result.setdefault("clarify", "filters.position")
    for field in ("club", "league"):
        label = model_filters.get(field)
        if field not in filters and isinstance(label, str) and normalize_text(label) and re.search(r"\b" + re.escape(normalize_text(label)) + r"\b", text):
            if intent != "similar" or field != "club":
                result.setdefault("clarify", "filters." + field)
    #the current contract cannot represent an exclusion of a position, club or league
    if re.search(r"\b(?:sauf|exclus|evite|hors|pas de joueur de)\b", text):
        for field, column, aliases in [("club", "Team", CLUB_ALIASES), ("league", "League", LEAGUE_ALIASES)]:
            if field not in filters and field not in result.get("clarify", ""):
                names = catalogue_mentions(text, catalogue, column, aliases)
                positive_text = re.sub(r"\b(?:sauf|exclus|evite|hors|pas de joueur de)\b", "", text)
                if not names and catalogue_mentions(positive_text, catalogue, column, aliases):
                    result.setdefault("clarify", "filters." + field)
    #an unsupported quality label is never silently forwarded to the ranker
    if model_preferences.get("attributes") and not attributes and re.search(r"\b(?:qualites?|capacite|capable|bon|excellent|priorite)\b", text):
        result.setdefault("clarify", "preferences.attributes")
    return checked_output(result, catalogue)


def checked_output(data, catalogue):
    """Use the shared schema; leave contextual refinement validation to the dialogue."""
    try:
        request = CriteriaRequest.model_validate(data)
        if request.intent != "refine" and not missing_information(request):
            request, _ = validate_catalogue(request, catalogue)
        return request.model_dump_json(exclude_unset=True)
    except ClarificationNeeded:
        #the existing dialogue displays the exact catalogue clarification
        return json.dumps(data, ensure_ascii=False)
    except ValidationError:
        return json.dumps(data, ensure_ascii=False)


def extract_hybrid(model, tokenizer, messages, config, catalogue, device, compute_dtype):
    """Drop-in callback for dialogue.answer, with one greedy generation and no repair retry."""
    raw = generate_batch(model, tokenizer, [set_system_prompt(messages, config)], device, compute_dtype)[0]
    return hybrid_output(messages, raw, catalogue)
