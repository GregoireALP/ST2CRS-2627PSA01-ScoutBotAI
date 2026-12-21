"""Streamlit interface for ScoutBot: chat with the coach and show players, radar, profiles and sources."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.archetypes import load_archetypes
from src.criteria_schema import load_catalogue
from src.dialogue import ARCHETYPES, DATA_NOTES, FOOT, LABELS, POSITIONS_FR, answer, format_value, new_state
from src.recommender import GK_ATTRIBUTES, SUMMARY_ATTRIBUTES, load_players

EXAMPLES = [
    "Je cherche un milieu défensif de moins de 25 ans à 20 millions maximum",
    "Un profil similaire à Rodri pour 45 millions",
    "Compare Hiroki Ito et William Saliba",
    "Comment jouer un pressing haut ?",
]
CRITERIA_LABELS = {
    "position": "Poste", "min_age": "Âge minimum", "max_age": "Âge maximum", "max_budget_eur": "Budget maximum",
    "foot": "Pied fort", "league": "Championnat", "club": "Club", "attributes": "Qualités",
    "play_styles": "PlayStyles", "tactical_role": "Rôle tactique",
}


@st.cache_resource(show_spinner="Chargement de ScoutBot (modèle, données et fiches tactiques)…")
def load_resources():
    """Load the data, the fine-tuned extractor and the tactical index once for all sessions."""
    from src.extraction_model import load_extractor
    from src.tactical_rag import load_index, load_reranker, retrieve

    players = load_players()
    catalogue = load_catalogue()
    archetypes = load_archetypes()
    extract = load_extractor(catalogue)
    #the chatbot still answers recruitment requests if the tactical models cannot be loaded
    try:
        load_index()
        load_reranker()
    except (ImportError, OSError, RuntimeError, ValueError):
        retrieve = None
    return players, catalogue, archetypes, extract, retrieve


def player_table(result):
    """Build a readable table of the players shown in one answer."""
    details = result["player_details"]
    if details is None or details.empty:
        return None
    table = pd.DataFrame({
        "Joueur": details["Name"],
        "Club": details["Team"],
        "Poste": [POSITIONS_FR.get(position, position) for position in details["Position"]],
        "Âge": details["Age"],
        "Note générale": details["OVR"],
        "Valeur estimée": [format_value(value) for value in details["market_value_ref_eur"]],
        "Pied": [FOOT.get(foot, "inconnu") for foot in details["Preferred foot"]],
    })
    #add the ranking score or the similarity computed by the recommender
    results = result["results"]
    for column, label in [("score", "Score /100"), ("similarity", "Similarité %")]:
        if isinstance(results, pd.DataFrame) and column in results.columns:
            scores = dict(zip(results["player_id"], results[column]))
            table.insert(0, label, [scores.get(player_id) for player_id in details["player_id"]])
    return table


def radar_table(result):
    """Keep the EA FC ratings to draw, with one row per player."""
    details = result["player_details"]
    if details is None or details.empty:
        return None
    #goalkeepers are compared on their own ratings
    attributes = GK_ATTRIBUTES if details["Position"].eq("GK").all() else SUMMARY_ATTRIBUTES
    table = details.set_index("Name")[attributes].astype(float)
    table.columns = [LABELS[attribute] for attribute in attributes]
    return table


def profile_table(result, players):
    """List the GMM archetype probabilities of each player."""
    rows = []
    for player_id, profiles in result["archetypes"].items():
        name = players.loc[players["player_id"].eq(player_id), "Name"].iloc[0]
        for _, profile in profiles.iterrows():
            rows.append({"Joueur": name, "Profil": ARCHETYPES.get(profile["archetype"], profile["archetype"]),
                         "Probabilité %": round(100 * profile["probability"], 1)})
    return pd.DataFrame(rows) if rows else None


def draw_radar(table):
    """Draw one polygon per player on a 0-100 polar chart."""
    angles = np.linspace(0, 2 * np.pi, len(table.columns), endpoint=False).tolist()
    angles.append(angles[0])
    figure, axis = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
    for name, row in table.iterrows():
        values = row.fillna(0).tolist()
        values.append(values[0])
        axis.plot(angles, values, label=name)
        axis.fill(angles, values, alpha=0.1)
    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(table.columns)
    axis.set_ylim(0, 100)
    axis.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    return figure


def show_turn(turn):
    """Display a stored message with its tabs; the history is redrawn at every Streamlit rerun."""
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        tabs = []
        if turn.get("players") is not None:
            tabs.append("Joueurs")
        if turn.get("radar") is not None:
            tabs.append("Radar")
        if turn.get("profiles") is not None:
            tabs.append("Profils GMM")
        if tabs:
            for name, tab in zip(tabs, st.tabs(tabs)):
                with tab:
                    if name == "Joueurs":
                        st.dataframe(turn["players"], hide_index=True)
                    elif name == "Radar":
                        figure = draw_radar(turn["radar"])
                        st.pyplot(figure)
                        plt.close(figure)
                        st.caption("Notes EA FC sur 100 : évaluations de scouting, pas des statistiques de match.")
                    else:
                        st.dataframe(turn["profiles"], hide_index=True)
                        st.caption("Probabilités d'appartenance du modèle GMM, utilisées comme description du profil.")
        if turn.get("sources"):
            with st.expander("Sources"):
                for source in turn["sources"]:
                    st.markdown(f"- [{source['title']} — {source['source']}]({source['url']})")


def show_search(search):
    """Show the criteria that ScoutBot currently keeps for the coach."""
    if search is None:
        st.write("Aucune recherche en cours.")
        return
    criteria = {**search.filters.model_dump(exclude_none=True), **search.preferences.model_dump(exclude_none=True)}
    for key, value in criteria.items():
        if key == "max_budget_eur":
            value = format_value(value)
        elif key == "position":
            value = POSITIONS_FR.get(value, value)
        elif key == "foot":
            value = FOOT.get(value, value)
        elif key == "attributes":
            value = ", ".join(LABELS.get(attribute, attribute) for attribute in value)
        elif isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        st.write(f"**{CRITERIA_LABELS.get(key, key)}** : {value}")
    if search.players:
        st.write("**Référence** : " + ", ".join(player.name for player in search.players))


st.set_page_config(page_title="ScoutBot", layout="wide")
st.title("ScoutBot")
st.caption("Assistant de recrutement : décrivez le joueur recherché, comparez des profils ou posez une question tactique.")

#each browser session keeps its own conversation
if "state" not in st.session_state:
    st.session_state.state = new_state()
    st.session_state.turns = []

try:
    players, catalogue, archetypes, extract, retrieve = load_resources()
except (ImportError, OSError, RuntimeError, ValueError) as error:
    st.error(f"Impossible de charger ScoutBot : {error}")
    st.stop()

prompt = st.chat_input("Votre demande…")
with st.sidebar:
    if st.button("Nouvelle conversation"):
        st.session_state.state = new_state()
        st.session_state.turns = []
    st.subheader("Recherche active")
    show_search(st.session_state.state["search"])
    if st.session_state.state["pending_field"]:
        st.info("ScoutBot attend une précision pour compléter la demande.")
    st.subheader("Exemples")
    for example in EXAMPLES:
        if st.button(example):
            prompt = example
    if retrieve is None:
        st.warning("Conseils tactiques indisponibles : le RAG n'a pas pu être chargé.")
    with st.expander("À propos des données"):
        for note in DATA_NOTES:
            st.write(note)

if not st.session_state.turns:
    with st.chat_message("assistant"):
        st.markdown("Bonjour coach ! Quel joueur recherchez-vous ?")
for turn in st.session_state.turns:
    show_turn(turn)

if prompt:
    user_turn = {"role": "user", "content": prompt}
    st.session_state.turns.append(user_turn)
    show_turn(user_turn)
    with st.spinner("ScoutBot analyse votre demande…"):
        result = answer(prompt, st.session_state.state, extract, players, catalogue,
                        archetypes=archetypes, retrieve=retrieve)
    #store the tables with the reply so that earlier answers keep their details
    assistant_turn = {"role": "assistant", "content": result["reply"], "players": player_table(result),
                      "radar": radar_table(result), "profiles": profile_table(result, players),
                      "sources": result["sources"]}
    st.session_state.turns.append(assistant_turn)
    #redraw the page so that the answer and the sidebar show the updated search
    st.rerun()
