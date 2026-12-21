"""Streamlit interface for ScoutBot: chat with the coach and show players on a pitch, radars, profiles and sources."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import Radar, VerticalPitch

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
#one colour per player, shared by the pitch and the radar
COLORS = ["#e63946", "#1d4ed8", "#f59e0b", "#7c3aed", "#0f766e"]
#usual place of each EA FC position on an opta pitch (x towards the opponent goal, y from right to left)
POSITION_XY = {
    "GK": (6, 50), "CB": (20, 50), "LB": (26, 86), "RB": (26, 14), "CDM": (38, 50), "CM": (50, 50),
    "CAM": (63, 50), "LM": (58, 86), "RM": (58, 14), "LW": (76, 84), "RW": (76, 16), "ST": (88, 50),
}
GREEN = "#1b5e20"


@st.cache_resource(show_spinner="Échauffement de ScoutBot (modèle, données et fiches tactiques)…")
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
        "Poste": details["Position"],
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
    table.columns = [LABELS[attribute].capitalize() for attribute in attributes]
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


def draw_pitch(table):
    """Place each proposed player at his main position on a vertical pitch."""
    pitch = VerticalPitch(pitch_type="opta", pitch_color="grass", line_color="white", stripe=True, pad_bottom=2)
    figure, axis = pitch.draw(figsize=(5, 7))
    #players sharing a position are spread across the width
    positions = table["Poste"].tolist()
    for rank, (name, position) in enumerate(zip(table["Joueur"], positions)):
        x, y = POSITION_XY.get(position, (50, 50))
        same = [index for index, other in enumerate(positions) if other == position]
        y = y + (same.index(rank) - (len(same) - 1) / 2) * 28
        pitch.scatter(x, y, s=700, color=COLORS[rank % len(COLORS)], edgecolors="white", linewidth=2, ax=axis, zorder=3)
        pitch.annotate(str(rank + 1), (x, y), ax=axis, ha="center", va="center", color="white",
                       fontsize=12, fontweight="bold", zorder=4)
        pitch.annotate(f"{name}\n{position}", (x - 6, y), ax=axis, ha="center", va="top", color="white",
                       fontsize=7, fontweight="bold", zorder=4)
    return figure


def draw_radar(table):
    """Draw a football radar for one or two players with mplsoccer."""
    count = len(table.columns)
    radar = Radar(list(table.columns), min_range=[20] * count, max_range=[100] * count, round_int=[True] * count,
                  num_rings=4, ring_width=1, center_circle_radius=1)
    figure, axis = radar.setup_axis(figsize=(6, 6))
    radar.draw_circles(ax=axis, facecolor="#e8f5e9", edgecolor="#a5d6a7")
    values = table.fillna(20).values.tolist()
    if len(values) == 1:
        radar.draw_radar(values[0], ax=axis, kwargs_radar={"facecolor": COLORS[0], "alpha": 0.6},
                         kwargs_rings={"facecolor": COLORS[0], "alpha": 0.3})
    else:
        radar.draw_radar_compare(values[0], values[1], ax=axis,
                                 kwargs_radar={"facecolor": COLORS[0], "alpha": 0.6},
                                 kwargs_compare={"facecolor": COLORS[1], "alpha": 0.6})
    radar.draw_range_labels(ax=axis, fontsize=9, color="#555555")
    radar.draw_param_labels(ax=axis, fontsize=11, color=GREEN)
    #write each name in the colour of its polygon
    for rank, name in enumerate(table.index):
        axis.text(0.02 if rank == 0 else 0.98, 1.04, name, transform=axis.transAxes, ha="left" if rank == 0 else "right",
                  fontsize=12, fontweight="bold", color=COLORS[rank])
    return figure


def show_radar(table, key):
    """Let the coach choose the one or two players to compare on the radar."""
    names = table.index.tolist()
    selected = names
    if len(names) > 2:
        selected = st.multiselect("Joueurs à comparer (deux au maximum)", names, default=names[:2],
                                  max_selections=2, key=key)
    if not selected:
        st.info("Choisissez au moins un joueur.")
        return
    #keep the order of the list so that each player keeps his colour
    figure = draw_radar(table.loc[[name for name in names if name in selected]])
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Notes EA FC (échelle 20-100) : évaluations de scouting, pas des statistiques de match.")


def show_turn(turn, index):
    """Display a stored message with its tabs; the history is redrawn at every Streamlit rerun."""
    avatar = "⚽" if turn["role"] == "assistant" else "📋"
    with st.chat_message(turn["role"], avatar=avatar):
        st.markdown(turn["content"])
        tabs = []
        if turn.get("players") is not None:
            tabs.extend(["Joueurs", "Terrain"])
        if turn.get("radar") is not None:
            tabs.append("Radar")
        if turn.get("profiles") is not None:
            tabs.append("Profils GMM")
        if tabs:
            for name, tab in zip(tabs, st.tabs(tabs)):
                with tab:
                    if name == "Joueurs":
                        table = turn["players"].copy()
                        table["Poste"] = [POSITIONS_FR.get(position, position) for position in table["Poste"]]
                        st.dataframe(table, hide_index=True)
                    elif name == "Terrain":
                        figure = draw_pitch(turn["players"])
                        st.pyplot(figure)
                        plt.close(figure)
                        st.caption("Poste principal EA FC de chaque joueur, numéroté selon l'ordre de la réponse.")
                    elif name == "Radar":
                        show_radar(turn["radar"], key=f"radar_{index}")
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


st.set_page_config(page_title="ScoutBot", page_icon="⚽", layout="wide")
st.title("⚽ ScoutBot")
st.caption("Votre cellule de recrutement : décrivez le joueur recherché, comparez des profils ou posez une question tactique.")

#each browser session keeps its own conversation
if "state" not in st.session_state:
    st.session_state.state = new_state()
    st.session_state.turns = []

try:
    players, catalogue, archetypes, extract, retrieve = load_resources()
except (ImportError, OSError, RuntimeError, ValueError) as error:
    st.error(f"Impossible de charger ScoutBot : {error}")
    st.stop()

prompt = st.chat_input("Votre demande, coach…")
with st.sidebar:
    st.header("Banc de touche")
    if st.button("Nouvelle conversation"):
        st.session_state.state = new_state()
        st.session_state.turns = []
    st.subheader("Fiche de recrutement")
    show_search(st.session_state.state["search"])
    if st.session_state.state["pending_field"]:
        st.info("ScoutBot attend une précision pour compléter la demande.")
    st.subheader("Idées de demandes")
    for example in EXAMPLES:
        if st.button(example):
            prompt = example
    if retrieve is None:
        st.warning("Conseils tactiques indisponibles : le RAG n'a pas pu être chargé.")
    with st.expander("À propos des données"):
        for note in DATA_NOTES:
            st.write(note)

if not st.session_state.turns:
    with st.chat_message("assistant", avatar="⚽"):
        st.markdown("Bonjour coach ! Quel joueur recherchez-vous ?")
for index, turn in enumerate(st.session_state.turns):
    show_turn(turn, index)

if prompt:
    user_turn = {"role": "user", "content": prompt}
    st.session_state.turns.append(user_turn)
    show_turn(user_turn, len(st.session_state.turns) - 1)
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
