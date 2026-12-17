"""Run one ScoutBot dialogue turn: extract criteria, check them, search and answer."""

from typing import Callable

import pandas as pd
from pydantic import ValidationError

from src.criteria_schema import (
    ClarificationNeeded,
    CriteriaRequest,
    add_comparison_player,
    update_search,
    validate_catalogue,
)
from src.data.join_players import normalize_text
from src.extraction_pilot import SYSTEM_PROMPT
from src.recommender import SUMMARY_ATTRIBUTES, compare_players, recommend_players, similar_players

#the extractor receives the chat messages and returns the JSON text of the current turn
Extractor = Callable[[list[dict]], str]

QUESTIONS = {
    "filters.position": "À quel poste cherchez-vous un joueur ?",
    "filters.min_age": "Quel âge minimum souhaitez-vous ?",
    "filters.max_age": "Quel âge maximum souhaitez-vous ?",
    "filters.max_budget_eur": "Quel est votre budget maximum, en euros ?",
    "filters.foot": "Quel pied fort exigez-vous, gauche ou droit ?",
    "filters.league": "Je ne reconnais pas ce championnat. Pouvez-vous le préciser ?",
    "filters.club": "Je ne reconnais pas ce club. Pouvez-vous le préciser ?",
    "preferences.foot": "Quel pied fort préférez-vous, gauche ou droit ?",
    "preferences.attributes": "Quelles qualités du joueur sont prioritaires pour vous ?",
    "preferences.play_styles": "Je ne reconnais pas ce style de jeu. Pouvez-vous le reformuler ?",
    "preferences.tactical_role": "Quel rôle tactique envisagez-vous pour ce joueur ?",
    "players": "Quel joueur souhaitez-vous utiliser comme référence ?",
    "search": "Quelle recherche souhaitez-vous modifier ? Commencez par décrire le joueur recherché.",
}
NOT_UNDERSTOOD = "Je n'ai pas bien compris votre demande. Pouvez-vous la reformuler ?"
OUT_OF_SCOPE = "Je suis un assistant de recrutement : je peux recommander, comparer ou trouver des joueurs similaires."
TACTICAL = "Les conseils tactiques arrivent bientôt. Pour l'instant, je peux recommander ou comparer des joueurs."
INCONSISTENT = "Cette demande est incohérente avec la recherche en cours. Pouvez-vous préciser ce que vous voulez changer ?"
NO_RESULT ="Aucun joueur ne correspond à ces critères. Vous pouvez élargir l'âge, le budget ou le poste."
VALUE_NOTE = "Valeurs marchandes : estimations Transfermarkt au 27 septembre 2024."


def new_state() -> dict:
    """Start an empty conversation."""
    return {"messages": [], "search": None, "compare_draft": None}


def format_value(value) -> str:
    """Write a market value in millions of euros."""
    if pd.isna(value):
        return "valeur inconnue"
    return f"{value / 1_000_000:.1f} M€".replace(".0 M€", " M€")


def player_line(row: pd.Series) -> str:
    """Describe a player with the figures of the database."""
    return f"{row['Name']} ({row['Team']}, {row['Position']}, {row['Age']} ans, OVR {row['OVR']}, {format_value(row['market_value_ref_eur'])})"


def recommendation_reply(results: pd.DataFrame, request: CriteriaRequest) -> str:
    """Write the ranked players with the ratings that explain their score."""
    lines = ["Voici les joueurs que je vous propose :"]
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        line = f"{rank}. {player_line(row)}, score {row['score']}"
        details = []
        for attribute in request.preferences.attributes or []:
            details.append(f"{attribute} {row[attribute]:.0f} ({row[attribute + ' pct']:.0f}e centile au poste)")
        if details:
            line += " : " + ", ".join(details)
        if row["warning"]:
            line += " [budget non vérifiable, valeur marchande inconnue]"
        lines.append(line)
    lines.append(VALUE_NOTE)
    return "\n".join(lines)


def similar_reply(results: pd.DataFrame, reference: pd.Series) -> str:
    """Write the players closest to the reference player."""
    lines = [f"Profils les plus proches de {reference['Name']} ({reference['Team']}) :"]
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        line = f"{rank}. {player_line(row)}, similarité {row['similarity']} %"
        if row["warning"]:
            line += " [budget non vérifiable, valeur marchande inconnue]"
        lines.append(line)
    lines.append(VALUE_NOTE)
    return "\n".join(lines)


def compare_reply(table: pd.DataFrame) -> str:
    """Write the main ratings of two players side by side."""
    first, second = table.columns
    lines = [f"Comparaison : {first} contre {second}"]
    for label in ["Position", "Age", "OVR"] + SUMMARY_ATTRIBUTES:
        lines.append(f"- {label} : {table.loc[label, first]} / {table.loc[label, second]}")
    lines.append(f"- Valeur : {format_value(table.loc['market_value_ref_eur', first])} / "
                 f"{format_value(table.loc['market_value_ref_eur', second])}")
    lines.append(VALUE_NOTE)
    return "\n".join(lines)


def clarification_question(error: ClarificationNeeded, request: CriteriaRequest, catalogue: pd.DataFrame) -> str:
    """Ask the coach for the missing or ambiguous field."""
    if error.field == "players":
        #list the clubs when a player name matches several players
        for reference in request.players or []:
            matches = catalogue[catalogue["Name"].map(normalize_text) == normalize_text(reference.name)]
            if len(matches) > 1:
                clubs = " ou ".join(sorted(matches["Team"].unique()))
                return f"Plusieurs joueurs s'appellent {reference.name} : vous parlez de celui de {clubs} ?"
            if matches.empty and reference.club is None:
                return f"Je ne trouve pas {reference.name} dans la base. Pouvez-vous préciser son nom complet ou son club ?"
        if request.intent == "compare" and len(request.players or []) == 1:
            return "Avec quel joueur souhaitez-vous le comparer ?"
    return QUESTIONS.get(error.field, NOT_UNDERSTOOD)


def run_search(request: CriteriaRequest, player_ids: list[int], players: pd.DataFrame, top_k: int):
    """Call the recommender for a checked search request."""
    if request.intent == "recommend":
        results = recommend_players(request, players, top_k)
        if results.empty:
            return NO_RESULT, results
        return recommendation_reply(results, request), results
    results = similar_players(request, player_ids[0], players, top_k)
    if results.empty:
        return NO_RESULT, results
    reference = players[players["player_id"] == player_ids[0]].iloc[0]
    return similar_reply(results, reference), results


def answer(message: str, state: dict, extract: Extractor, players: pd.DataFrame, catalogue: pd.DataFrame,
           top_k: int = 5) -> dict:
    """Answer one coach message and update the conversation state in place."""
    #the extractor sees the same prompt format as during fine-tuning
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
    messages.append({"role": "user", "content": message})
    output = extract(messages)

    try:
        request = CriteriaRequest.model_validate_json(output)
    except ValidationError:
        state["messages"] += [{"role": "user", "content": message}, {"role": "assistant", "content": output}]
        return {"reply": NOT_UNDERSTOOD, "request": None, "results": None, "clarify": None}

    reply, results, clarify = "", None, None
    try:
        if request.intent == "out_of_scope":
            reply = OUT_OF_SCOPE
        elif request.intent == "tactical_advice":
            reply = TACTICAL
        elif request.intent == "compare":
            #a comparison can be completed with a second player in the next turn
            draft = state["compare_draft"]
            if draft is not None and request.clarify is None and len(request.players) == 1:
                request = add_comparison_player(draft, request.players[0])
            _, player_ids = validate_catalogue(request, catalogue)
            state["compare_draft"] = None
            results = compare_players(player_ids, players)
            reply = compare_reply(results)
        else:
            #a refinement is merged with the active search before any check
            candidate = update_search(state["search"], request)
            checked, player_ids = validate_catalogue(candidate, catalogue)
            reply, results = run_search(checked, player_ids, players, top_k)
            #the search state only changes after a successful check
            state["search"] = checked
    except ClarificationNeeded as error:
        clarify = error.field
        if request.intent == "compare" and len(request.players or []) == 1:
            state["compare_draft"] = request
        reply = clarification_question(error, request, catalogue)
    except ValueError:
        #for example a minimum age above the maximum age after a refinement
        reply = INCONSISTENT

    #a visible clarification stays in the context, as in the training dialogues
    history = request.model_dump_json(exclude_unset=True)
    if clarify is not None:
        history += "\nRelance visible : " + reply
    state["messages"] += [{"role": "user", "content": message}, {"role": "assistant", "content": history}]
    return {"reply": reply, "request": request, "results": results, "clarify": clarify}
