"""Recommend, find similar and compare players from the EA FC 25 catalogue."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.criteria_schema import PLAYERS_PATH, CriteriaRequest, Filters, matches_play_style


OUTFIELD_ATTRIBUTES = [
    "Acceleration", "Sprint Speed", "Positioning", "Finishing", "Shot Power", "Long Shots", "Volleys",
    "Penalties", "Vision", "Crossing", "Free Kick Accuracy", "Short Passing", "Long Passing", "Curve",
    "Dribbling", "Agility", "Balance", "Reactions", "Ball Control", "Composure", "Interceptions",
    "Heading Accuracy", "Def Awareness", "Standing Tackle", "Sliding Tackle", "Jumping", "Stamina",
    "Strength", "Aggression",
]
GK_ATTRIBUTES = ["GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes"]
SUMMARY_ATTRIBUTES = ["PAC", "SHO", "PAS", "DRI", "DEF", "PHY"]
PLAYER_COLUMNS = [
    "player_id", "Name", "Team", "League", "Position", "Alternative positions", "Age", "OVR",
    "Preferred foot", "market_value_ref_eur",
]

#relative weight of each part of the recommendation score
WEIGHTS = {"attributes": 2, "overall": 1, "play_styles": 1, "foot": 1}


def load_players(path: Path = PLAYERS_PATH) -> pd.DataFrame:
    """Read the joined EA FC 25 and Transfermarkt players."""
    return pd.read_parquet(path)


def split_positions(text) -> list[str]:
    """Split the comma-separated alternative positions of a player."""
    if not isinstance(text, str):
        return []
    positions = []
    for position in text.split(","):
        if position.strip():
            positions.append(position.strip())
    return positions


def can_play(players: pd.DataFrame, position: str) -> pd.Series:
    """Keep players whose main or alternative position is the requested one."""
    playable = []
    for main_position, alternatives in zip(players["Position"], players["Alternative positions"]):
        playable.append(main_position == position or position in split_positions(alternatives))
    return pd.Series(playable, index=players.index, dtype=bool)


def apply_filters(players: pd.DataFrame, filters: Filters) -> pd.DataFrame:
    """Apply the strict filters of the coach."""
    selected = players
    if filters.position is not None:
        selected = selected[can_play(selected, filters.position)]
    if filters.min_age is not None:
        selected = selected[selected["Age"] >= filters.min_age]
    if filters.max_age is not None:
        selected = selected[selected["Age"] <= filters.max_age]
    if filters.max_budget_eur is not None:
        #a player without a known market value is kept and flagged later
        value = selected["market_value_ref_eur"]
        selected = selected[value.isna() | (value <= filters.max_budget_eur)]
    if filters.foot is not None:
        selected = selected[selected["Preferred foot"] == filters.foot]
    if filters.league is not None:
        selected = selected[selected["League"] == filters.league]
    if filters.club is not None:
        selected = selected[selected["Team"] == filters.club]
    return selected


def add_percentiles(pool: pd.DataFrame, columns: list[str], position: str | None) -> pd.DataFrame:
    """Add a 0-100 percentile for each column, compared with players of the same position."""
    table = pool.copy()
    for column in columns:
        if position is None:
            #without a requested position, each player is compared with his main position
            table[column + " pct"] = table.groupby("Position")[column].rank(pct=True) * 100
        else:
            table[column + " pct"] = table[column].rank(pct=True) * 100
    return table


def flag_unknown_values(table: pd.DataFrame, filters: Filters) -> pd.DataFrame:
    """Warn when a budget is set but the market value of a player is unknown."""
    table = table.copy()
    table["warning"] = ""
    if filters.max_budget_eur is not None:
        table.loc[table["market_value_ref_eur"].isna(), "warning"] = "market value unknown"
    return table


def recommend_players(request: CriteriaRequest, players: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Rank the players that match a recommend request."""
    if request.intent != "recommend":
        raise ValueError("recommend_players expects a recommend request")
    filters = request.filters
    preferences = request.preferences
    attributes = preferences.attributes or []

    #percentiles are computed on every player of the position, before the other filters
    pool = players
    if filters.position is not None:
        pool = players[can_play(players, filters.position)]
    pool = add_percentiles(pool, attributes + ["OVR"], filters.position)
    candidates = apply_filters(pool, filters)
    if candidates.empty:
        return candidates

    score = candidates["OVR pct"] * WEIGHTS["overall"]
    total_weight = WEIGHTS["overall"]
    if attributes:
        #a missing goalkeeper rating counts as the lowest percentile
        attribute_columns = [attribute + " pct" for attribute in attributes]
        attribute_score = candidates[attribute_columns].fillna(0).mean(axis=1)
        score = score + attribute_score * WEIGHTS["attributes"]
        total_weight += WEIGHTS["attributes"]
    if preferences.play_styles:
        style_scores = []
        for available in candidates["play style"]:
            matched = 0
            for style in preferences.play_styles:
                if matches_play_style(style, available):
                    matched += 1
            style_scores.append(100 * matched / len(preferences.play_styles))
        score = score + pd.Series(style_scores, index=candidates.index) * WEIGHTS["play_styles"]
        total_weight += WEIGHTS["play_styles"]
    if preferences.foot is not None:
        foot_score = (candidates["Preferred foot"] == preferences.foot) * 100
        score = score + foot_score * WEIGHTS["foot"]
        total_weight += WEIGHTS["foot"]

    candidates = candidates.copy()
    candidates["score"] = (score / total_weight).round(1)
    #at equal score, a player whose main position is the requested one comes first
    candidates["main_position"] = True
    if filters.position is not None:
        candidates["main_position"] = candidates["Position"] == filters.position
    candidates = candidates.sort_values(["score", "main_position", "OVR"], ascending=False)
    candidates = flag_unknown_values(candidates, filters)

    columns = PLAYER_COLUMNS + ["score", "OVR pct"]
    for attribute in attributes:
        columns += [attribute, attribute + " pct"]
    if preferences.play_styles:
        columns.append("play style")
    columns.append("warning")
    return candidates[columns].head(top_k)


def similar_players(request: CriteriaRequest, reference_id: int, players: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Rank players by cosine similarity of their detailed attributes with a reference player."""
    if request.intent != "similar":
        raise ValueError("similar_players expects a similar request")
    reference = players[players["player_id"] == reference_id]
    if len(reference) != 1:
        raise ValueError(f"Unknown reference player ID: {reference_id}")
    reference = reference.iloc[0]

    #goalkeepers are compared on goalkeeper ratings, other players on outfield ratings
    if reference["Position"] == "GK":
        features = GK_ATTRIBUTES
        group = players[players["Position"] == "GK"]
    else:
        features = OUTFIELD_ATTRIBUTES
        group = players[players["Position"] != "GK"]

    position = request.filters.position or reference["Position"]
    pool = players[can_play(players, position)]
    pool = pool[pool["player_id"] != reference_id]
    pool = pool.dropna(subset=features)
    pool = apply_filters(pool, request.filters)
    if pool.empty:
        return pool

    #standardize each rating so that every attribute has the same importance
    mean = group[features].mean()
    std = group[features].std()
    pool_values = ((pool[features] - mean) / std).to_numpy(dtype=float)
    reference_values = ((reference[features] - mean) / std).to_numpy(dtype=float)
    norms = np.linalg.norm(pool_values, axis=1) * np.linalg.norm(reference_values)
    similarity = pool_values @ reference_values / norms

    candidates = pool.copy()
    candidates["similarity"] = (similarity * 100).round(1)
    if request.preferences.foot is not None:
        #a preferred foot only breaks ties, the similarity stays the main criterion
        candidates["same_foot"] = candidates["Preferred foot"] == request.preferences.foot
        candidates = candidates.sort_values(["similarity", "same_foot"], ascending=False)
    else:
        candidates = candidates.sort_values("similarity", ascending=False)
    candidates = flag_unknown_values(candidates, request.filters)
    return candidates[PLAYER_COLUMNS + ["similarity", "warning"]].head(top_k)


def compare_players(player_ids: list[int], players: pd.DataFrame) -> pd.DataFrame:
    """Put two players side by side with their main ratings."""
    rows = players[players["player_id"].isin(player_ids)]
    if len(rows) != len(player_ids):
        raise ValueError(f"Unknown player IDs: {player_ids}")
    rows = rows.set_index("player_id").loc[player_ids]
    columns = PLAYER_COLUMNS[1:] + SUMMARY_ATTRIBUTES
    if (rows["Position"] == "GK").any():
        columns += GK_ATTRIBUTES
    table = rows[columns].T
    names = []
    for name, team in zip(rows["Name"], rows["Team"]):
        names.append(f"{name} ({team})")
    table.columns = names
    return table
