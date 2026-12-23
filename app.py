"""Streamlit interface for ScoutBot: chat with the coach and show players on a pitch, radars, profiles and sources."""

from html import escape
from io import StringIO

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import pandas as pd
import streamlit as st
from mplsoccer import Radar, VerticalPitch

from src.archetypes import load_archetypes
from src.criteria_schema import load_catalogue
from src.dialogue import ARCHETYPES, DATA_NOTES, FOOT, LABELS, POSITIONS_FR, answer, format_value, new_state
from src.recommender import GK_ATTRIBUTES, SUMMARY_ATTRIBUTES, load_players, split_positions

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
COLORS = ["#b42336", "#2458b5", "#b66b09", "#7448a6", "#087e75", "#52616b"]
PROFILE_COLORS = dict(zip(ARCHETYPES, ["#527c93", "#699c79", "#2463a5", "#a47b28",
                                      "#208259", "#d18139", "#7755a6", "#516477"]))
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
        "ID": details["player_id"],
        "Joueur": details["Name"],
        "Club": details["Team"],
        "Poste": details["Position"],
        "Postes secondaires": details["Alternative positions"],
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
    table = details[["player_id", "Name", "Team", "Position", *SUMMARY_ATTRIBUTES, *GK_ATTRIBUTES]].copy()
    reference = result.get("reference")
    if reference is not None:
        row = reference.to_dict()
        row["player_id"] = reference.name
        table = pd.concat([table, pd.DataFrame([row])[table.columns]], ignore_index=True)
    return table.set_index("player_id")


def profile_table(result, players):
    """List the GMM archetype probabilities of each player."""
    rows = []
    for player_id, profiles in result["archetypes"].items():
        name = players.loc[players["player_id"].eq(player_id), "Name"].iloc[0]
        for _, profile in profiles.iterrows():
            rows.append({"ID": player_id, "Joueur": name, "Profil": profile["archetype"],
                         "Probabilité %": 100 * profile["probability"]})
    return pd.DataFrame(rows) if rows else None


def draw_pitch(table):
    """Place each proposed player at his main position on a vertical pitch."""
    pitch = VerticalPitch(pitch_type="opta", pitch_color="#487d38", stripe_color="#538b42",
                          line_color="white", stripe=True, pad_bottom=2)
    figure, axis = pitch.draw(figsize=(3.1, 4))
    #players sharing a position are spread across the width
    positions = table["Poste"].tolist()
    occupied = []
    for rank, position in enumerate(positions):
        x, y = POSITION_XY.get(position, (50, 50))
        same = [index for index, other in enumerate(positions) if other == position]
        if len(same) > 1:
            span = min(80, (len(same) - 1) * 19)
            left = max(10, min(y - span / 2, 90 - span))
            y = left + same.index(rank) * span / (len(same) - 1)
        #avoid nearby markers from different positions as well
        candidates = [(x, y)] + [(x, other) for other in range(10, 91, 10)]
        candidates.sort(key=lambda point: abs(point[1] - y))
        for point in candidates:
            if all((point[0] - a)**2 + (point[1] - b)**2 >= 13**2 for a, b in occupied):
                x, y = point
                break
        occupied.append((x, y))
        pitch.scatter(x, y, s=155, color=COLORS[rank % len(COLORS)], edgecolors="white", linewidth=1.2, ax=axis, zorder=3)
        pitch.annotate(str(rank + 1), (x, y), ax=axis, ha="center", va="center", color="white",
                       fontsize=9, fontweight="bold", zorder=4)
    return figure


def draw_radar(table, colors=None):
    """Draw a football radar for one or two players with mplsoccer."""
    count = len(table.columns)
    colors = colors or COLORS
    radar = Radar(list(table.columns), min_range=[0] * count, max_range=[100] * count, round_int=[True] * count,
                  num_rings=5, ring_width=1, center_circle_radius=1)
    figure, axis = radar.setup_axis(figsize=(4.2, 4.2))
    radar.draw_circles(ax=axis, facecolor="#e8f5e9", edgecolor="#a5d6a7")
    values = table.values.tolist()
    if len(values) == 1:
        radar.draw_radar_solid(values[0], ax=axis, kwargs={"facecolor": to_rgba(colors[0], 0.25),
                                                        "edgecolor": colors[0], "linewidth": 1.8})
    else:
        radar.draw_radar_compare(values[0], values[1], ax=axis,
                                 kwargs_radar={"facecolor": to_rgba(colors[0], 0.25), "edgecolor": colors[0], "linewidth": 1.8},
                                 kwargs_compare={"facecolor": to_rgba(colors[1], 0.25), "edgecolor": colors[1],
                                                 "linewidth": 1.8, "linestyle": "--"})
    radar.draw_range_labels(ax=axis, fontsize=8, color="#555555")
    radar.draw_param_labels(ax=axis, fontsize=9, color=GREEN)
    axis.text(0, 0, "0", ha="center", va="center", fontsize=8, color="#555555")
    return figure


def show_figure(figure, width, alt):
    """Keep vector paths and text sharp at the intended display size."""
    try:
        with StringIO() as buffer:
            figure.savefig(buffer, format="svg", bbox_inches="tight", pad_inches=0.1)
            st.image(buffer.getvalue(), width=width, alt=alt)
    finally:
        plt.close(figure)


def show_radar(table, key, reference_id=None):
    """Let the coach choose the one or two players to compare on the radar."""
    ids = table.index.tolist()
    #keep ids as widget values to distinguish homonyms
    labels = {i: f"{table.loc[i, 'Name']} ({table.loc[i, 'Team']})" for i in ids}
    if reference_id in ids:
        labels[reference_id] += " (référence)"
    default = [ids[0], reference_id] if reference_id in ids else ids[:2]
    default = st.session_state.get(key + "_saved", default)
    selected = st.multiselect("Joueurs à comparer (deux au maximum)", ids, default=default,
                              format_func=labels.get, max_selections=2, key=key)
    st.session_state[key + "_saved"] = selected
    if not selected:
        st.info("Choisissez au moins un joueur.")
        return
    rows = table.loc[[i for i in ids if i in selected]]
    if rows["Position"].eq("GK").any() and not rows["Position"].eq("GK").all():
        st.info("Choisissez des joueurs du même type : gardiens ou joueurs de champ.")
        return
    attributes = GK_ATTRIBUTES if rows["Position"].eq("GK").all() else SUMMARY_ATTRIBUTES
    values = rows[attributes].astype(float)
    if values.isna().any().any():
        st.info("Certaines notes sont manquantes. Le radar ne peut pas représenter ce choix.")
        return
    values.columns = [LABELS[a].capitalize() for a in attributes]
    colors = [COLORS[-1] if i == reference_id else COLORS[ids.index(i) % len(COLORS)] for i in rows.index]
    legend = [f"<span style='color:{color}'>●</span> {escape(labels[i])}" for i, color in zip(rows.index, colors)]
    st.markdown(" &nbsp; ".join(legend), unsafe_allow_html=True)
    figure = draw_radar(values, colors)
    show_figure(figure, width=380, alt="Radar des notes EA FC des joueurs sélectionnés")
    st.caption("Notes de scouting EA FC, échelle de 0 à 100.")


def position_text(position):
    return POSITIONS_FR.get(position, position)


def show_players(turn):
    table = turn["players"]
    request = turn.get("request")
    wanted = request.filters.position if request else None
    position_label = "poste recherché"
    reference_name = None
    if turn.get("reference_id") is not None:
        reference = turn["radar"].loc[turn["reference_id"]]
        reference_name = reference["Name"]
        if wanted is None:
            wanted = reference["Position"]
            position_label = "poste de référence"
    for rank, (_, row) in enumerate(table.iterrows(), 1):
        color = COLORS[(rank - 1) % len(COLORS)]
        info = turn["explanations"].get(int(row["ID"]), {})
        score_label, score = "", ""
        if "Score /100" in row:
            score_label = "Score de recommandation"
            score = f"{row['Score /100']:g}/100".replace(".", ",")
        elif "Similarité %" in row:
            score_label = f"Similarité avec {reference_name}" if reference_name else "Similarité"
            score = f"{row['Similarité %']:g} %".replace(".", ",")
        alternatives = split_positions(row["Postes secondaires"])
        secondary = []
        if wanted in alternatives and wanted != row["Poste"]:
            secondary.append(f"<strong class='scout-secondary'>{escape(position_text(wanted))} "
                             f"({position_label})</strong>")
        secondary.extend(escape(position_text(p)) for p in alternatives if p != wanted or wanted == row["Poste"])
        fields = [
            ("Âge", f"{row['Âge']} ans"),
            ("Valeur marchande estimée", row["Valeur estimée"]),
            ("Pied fort", row["Pied"]),
            ("Note EA FC", f"{row['Note générale']}/100"),
            ("Poste principal", position_text(row["Poste"])),
        ]
        facts = "".join(f"<div class='scout-field'><span>{label}</span><b>{escape(str(value))}</b></div>"
                        for label, value in fields)
        facts += f"<div class='scout-field'><span>Postes secondaires</span><b>{', '.join(secondary) or 'Aucun indiqué'}</b></div>"
        requested_qualities, qualities = [], []
        play_styles = info.get("play_styles", [])
        for attribute in info.get("attribute_ratings", []):
            value = "non renseigné" if pd.isna(attribute["value"]) else f"{attribute['value']:.0f}"
            comparison = ""
            if reference_name and pd.notna(attribute["reference"]):
                comparison = f"<span class='scout-reference'>{escape(reference_name)} {attribute['reference']:.0f}</span>"
            label = escape(attribute["label"].capitalize())
            if reference_name is None and attribute.get("requested", True):
                requested_qualities.append(f"<span class='scout-quality scout-quality-priority'><b>{label} {value}</b></span>")
            else:
                qualities.append(f"<span class='scout-quality'><b>{label} {value}</b>{comparison}</span>")
        #older messages may still contain only the original formatted explanation
        if "attribute_ratings" not in info:
            play_styles = [q for q in info.get("qualities", []) if q.startswith("PlayStyle ")]
            for quality in info.get("qualities", []):
                if quality.startswith(("PlayStyle ", "note générale ")):
                    continue
                quality = quality.replace("/100", "")
                if reference_name:
                    quality = quality.replace("réf. ", f"{reference_name} ")
                if reference_name:
                    qualities.append(f"<span class='scout-quality'>{escape(quality)}</span>")
                else:
                    requested_qualities.append(f"<span class='scout-quality scout-quality-priority'>{escape(quality)}</span>")
        ratings = ""
        if requested_qualities or qualities:
            ratings = "<div class='scout-ratings'><div class='scout-section-label'>Notes des attributs EA FC (sur 100)</div>"
            if requested_qualities:
                ratings += ("<div class='scout-qualities'><span class='scout-section-label'>Recherchées</span>"
                            + "".join(requested_qualities) + "</div>")
            if qualities:
                heading = "" if reference_name else "<span class='scout-section-label'>Repères du poste</span>"
                ratings += "<div class='scout-qualities'>" + heading + "".join(qualities) + "</div>"
            ratings += "</div>"
        styles = " ".join(f"<span class='scout-quality'>{escape(style)}</span>" for style in play_styles)
        notes = " ".join(info.get("notes", []))
        score_badge = (f"<div class='scout-score'><span>{escape(score_label)}</span><b>{escape(score)}</b></div>"
                       if score else "")
        st.markdown(
            f"<div class='scout-card'><div class='scout-card-top'>"
            f"<div><span class='scout-rank' style='background:{color}'>{rank}</span>"
            f"<strong>{escape(row['Joueur'])}</strong><div class='scout-club'>{escape(row['Club'])}</div></div>"
            + score_badge + "</div>"
            f"<div class='scout-meta'>{facts}</div>"
            f"{ratings}"
            f"{styles}"
            f"<div class='scout-note'>{escape(notes)}</div></div>",
            unsafe_allow_html=True,
        )


def show_comparison(turn):
    table = turn["comparison"].copy()
    request = turn.get("comparison_search")
    wanted = turn.get("comparison_priorities", request.preferences.attributes or [] if request else [])
    attributes = list(dict.fromkeys([*wanted, *turn["comparison_attributes"]]))
    rows = ["Team", "Position", "Alternative positions", "Age", "Preferred foot", "market_value_ref_eur", "OVR", *attributes]
    labels = {"Team": "Club", "Position": "Poste principal", "Alternative positions": "Autres postes", "OVR": "Note EA FC",
              "Age": "Âge", "Preferred foot": "Pied fort", "market_value_ref_eur": "Valeur estimée"}
    display = {}
    for label in rows:
        values = table.loc[label].tolist()
        if label == "Position":
            values = [position_text(v) for v in values]
        elif label == "Alternative positions":
            values = [", ".join(position_text(p) for p in split_positions(v)) or "Aucun indiqué" for v in values]
        elif label == "Preferred foot":
            values = [FOOT.get(v, "inconnu") for v in values]
        elif label == "market_value_ref_eur":
            values = [format_value(v) for v in values]
        elif label != "Team":
            values = ["Non renseignée" if pd.isna(v) else f"{v:g}" for v in values]
        name = labels.get(label, LABELS.get(label, label).capitalize())
        display[name] = values
    names = table.loc["Name"].tolist()
    if len(set(names)) != len(names):
        names = table.columns.tolist()
    formatted = pd.DataFrame(display, index=names).T
    priorities = [labels.get(a, LABELS[a].capitalize()) for a in wanted]
    styled = formatted.style
    if priorities:
        styled = styled.set_properties(subset=pd.IndexSlice[priorities, :], **{"background-color": "#e2f1e5", "font-weight": "bold"})
    st.table(styled)
    st.caption("Les qualités prioritaires de votre recherche apparaissent en premier parmi les notes." if wanted else
               "Notes de scouting sur 100.")


def show_pitch(table):
    figure = draw_pitch(table)
    left, right = st.columns([1, 1], width=650)
    with left:
        show_figure(figure, width=290, alt="Terrain schématique des postes principaux EA FC")
    with right:
        for rank, (_, row) in enumerate(table.iterrows(), 1):
            st.markdown(f"<span style='color:{COLORS[(rank - 1) % len(COLORS)]}'><b>{rank} ●</b></span> "
                        f"<b>{escape(row['Joueur'])}</b><br><small>{escape(position_text(row['Poste']))}</small>",
                        unsafe_allow_html=True)
    st.caption("Le terrain illustre uniquement les postes principaux EA FC par des repères schématiques. Les postes secondaires sont indiqués dans les fiches.")


def draw_profiles(table):
    #keep one bar per player and the exact stored component probabilities
    ids = table["ID"].unique().tolist()
    names = [table.loc[table["ID"].eq(i), "Joueur"].iloc[0] for i in ids]
    figure, axis = plt.subplots(figsize=(6, max(1.7, 0.53 * len(ids) + 0.7)))
    left = [0.0] * len(ids)
    for profile in table["Profil"].unique():
        probabilities = table[table["Profil"].eq(profile)].set_index("ID")["Probabilité %"]
        values = [probabilities.get(i, 0.0) for i in ids]
        axis.barh(range(len(ids)), values, left=left, color=PROFILE_COLORS[profile], height=0.56)
        for index, value in enumerate(values):
            label = f"{value:.1f} %".replace(".", ",")
            if value >= 9:
                axis.text(left[index] + value / 2, index, label, ha="center", va="center",
                          fontsize=8, color="white", fontweight="bold")
            elif label != "0,0 %":
                axis.text(101, index, label, ha="left", va="center",
                          fontsize=8, color=PROFILE_COLORS[profile], fontweight="bold")
            left[index] += value
    axis.set_yticks(range(len(ids)), names, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, 114)
    axis.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="both", length=0, labelsize=8)
    figure.tight_layout(pad=0.6)
    return figure


def show_profiles(table):
    figure = draw_profiles(table)
    show_figure(figure, width=550, alt="Probabilités GMM par joueur et profil")
    visible_profiles = table.loc[table["Probabilité %"].gt(0), "Profil"].unique()
    legend = [f"<span><span style='color:{PROFILE_COLORS[profile]}'>●</span> {escape(ARCHETYPES[profile])}</span>"
              for profile in visible_profiles]
    st.markdown("<div class='scout-legend'>" + "".join(legend) + "</div>", unsafe_allow_html=True)
    st.caption("Profils statistiques par famille de postes. Une famille à un seul profil affiche 100 % par construction.")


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
            name = st.segmented_control("Vue", tabs, default=tabs[0], key=f"views_{index}", label_visibility="collapsed")
            if name is None or name == "Joueurs":
                if turn.get("comparison") is not None:
                    show_comparison(turn)
                else:
                    show_players(turn)
            elif name == "Terrain":
                show_pitch(turn["players"])
            elif name == "Radar":
                show_radar(turn["radar"], key=f"radar_{index}", reference_id=turn.get("reference_id"))
            else:
                show_profiles(turn["profiles"])
        if turn.get("sources"):
            with st.expander("Sources"):
                for source in turn["sources"]:
                    st.markdown(f"- [{source['title']} ({source['source']})]({source['url']})")


def show_search(search):
    """Show the criteria that ScoutBot currently keeps for the coach."""
    if search is None:
        st.write("Aucune recherche en cours.")
        return
    for title, section in [("Contraintes", search.filters), ("Préférences", search.preferences)]:
        criteria = section.model_dump(exclude_none=True)
        if not criteria:
            continue
        st.markdown(f"**{title}**")
        for key, value in criteria.items():
            show_criterion(key, value)
    if search.players:
        st.write("**Référence** : " + ", ".join(player.name for player in search.players))


def show_criterion(key, value):
    if key == "max_budget_eur":
        if (value + 1) % 1_000_000 == 0:
            value = "moins de " + format_value(value + 1)
        else:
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


st.set_page_config(page_title="ScoutBot", page_icon="⚽", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer {padding-top: 2rem; padding-bottom: 5rem;}
[data-testid="stChatMessage"] {border: 1px solid #dce8df; border-radius: 14px; padding: 0.75rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {width: 100%; text-align: left;}
.scout-card {border: 1px solid #d6e5d9; border-radius: 10px; background: #ffffff;
             padding: 9px 14px; margin: 0 0 8px; color: #183527;}
.scout-card-top {display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 8px;}
.scout-rank {display: inline-block; color: white; font-weight: 700; font-size: .79rem;
             border-radius: 5px; padding: 2px 7px; margin-right: 7px;}
.scout-club {font-size: .83rem; color: #52675a; margin: 2px 0;}
.scout-score {background: #e6f4e9; color: #17613a; border-radius: 7px; padding: 3px 10px;
              text-align: right; max-width: 100%; overflow-wrap: anywhere;}
.scout-score span {display: block; font-size: .75rem; font-weight: 600;}
.scout-score b {display: block; font-size: 1.05rem;}
.scout-meta {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.5rem), 1fr));
             gap: .45rem 1rem; margin: 5px 0; padding: 5px 0; border-top: 1px solid #e6eee8;
             border-bottom: 1px solid #e6eee8;}
.scout-field {min-width: 0; overflow-wrap: anywhere;}
.scout-field span, .scout-section-label {display: block; color: #52675a; font-size: .8rem; font-weight: 600;}
.scout-field b {display: block; color: #183527; font-size: .9rem; font-weight: 500;}
.scout-secondary {color: #17613a; font-size: .85rem;}
.scout-ratings, .scout-qualities, .scout-legend {display: flex; flex-wrap: wrap; gap: .3rem .6rem; align-items: baseline;}
.scout-ratings {margin: 4px 0;}
.scout-quality {display: inline-flex; flex-wrap: wrap; align-items: baseline; gap: .4rem; background: #edf5ef;
                border-radius: 5px; padding: 3px 8px; font-size: .8rem; overflow-wrap: anywhere;}
.scout-quality-priority {background: #17613a; color: white;}
.scout-reference {color: #52675a; border-left: 1px solid #cadbce; padding-left: .4rem;}
.scout-note {font-size: .83rem; color: #40574a; margin-top: 4px;}
.scout-legend {font-size: .8rem; color: #40574a; gap: .3rem 1rem;}
[data-testid="stTable"] table {width: 100%; table-layout: fixed; overflow-wrap: anywhere; font-size: .85rem;}
[data-testid="stTable"] td, [data-testid="stTable"] th {padding: 5px 8px;}
</style>
""", unsafe_allow_html=True)
st.title("⚽ ScoutBot")
st.caption("Votre assistant de recrutement et de tactique footballistique.")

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
        for key in list(st.session_state):
            if key.startswith("radar_") or key.startswith("views_"):
                del st.session_state[key]
    st.subheader("Fiche de recrutement")
    show_search(st.session_state.state["pending"] or st.session_state.state["search"])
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
        st.markdown(
            "**Score de recommandation (/100)** : combinaison pondérée des notes relatives aux joueurs du même poste, "
            "de la note générale et des préférences. Un score faible peut correspondre au meilleur joueur admissible. "
            "Le poste principal départage les joueurs à score égal.\n\n"
            "**Note EA FC (/100)** : évaluation générale du joueur.\n\n"
            "**Similarité (%)** : proximité cosinus des notes détaillées standardisées avec le joueur de référence. "
            "100 % indique des directions de profil identiques, 0 % une absence d'alignement. "
            "Le score peut être négatif et ne représente pas une probabilité.\n\n"
            "**Notes des attributs (/100)** : évaluations EA FC des qualités individuelles."
        )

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
    has_results = result["results"] is not None
    assistant_turn = {"role": "assistant", "content": result["display_reply"] or result["reply"],
                      "players": player_table(result) if has_results else None,
                      "radar": radar_table(result) if has_results else None,
                      "profiles": profile_table(result, players) if has_results else None,
                      "sources": result["sources"], "request": result["request"], "explanations": result["explanations"],
                      "reference_id": result["reference"].name if result["reference"] is not None else None,
                      "comparison": result["results"] if result["comparison_attributes"] else None,
                      "comparison_attributes": result["comparison_attributes"],
                      "comparison_priorities": result["comparison_priorities"], "comparison_search": result["comparison_search"]}
    st.session_state.turns.append(assistant_turn)
    #redraw the page so that the answer and the sidebar show the updated search
    st.rerun()
