"""Validate recruitment requests, catalogue references and search updates."""

from pathlib import Path
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, field_validator, model_validator

from src.data.join_players import normalize_text


PLAYERS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "players.parquet"
CATALOGUE_COLUMNS = ["player_id", "Name", "Team", "League", "play style"]
SEARCH_INTENTS = ("recommend", "similar")
CLUB_ALIASES = {
    "psg": "Paris SG", "paris saint germain": "Paris SG",
    "bayern": "FC Bayern München", "bayern munich": "FC Bayern München",
    "bayern munchen": "FC Bayern München", "fc bayern": "FC Bayern München",
    "fc bayern munich": "FC Bayern München", "barca": "FC Barcelona",
    "barcelone": "FC Barcelona", "fc barcelone": "FC Barcelona",
    "dortmund": "Borussia Dortmund", "bayer leverkusen": "Leverkusen",
    "manchester united": "Man Utd", "man united": "Man Utd",
    "newcastle united": "Newcastle Utd", "tottenham": "Spurs", "tottenham hotspur": "Spurs",
    "lazio": "Latium", "ac milan": "Milano FC", "milan ac": "Milano FC",
    "inter milan": "Lombardia FC", "inter de milan": "Lombardia FC",
    "atalanta": "Bergamo Calcio", "atalanta bergame": "Bergamo Calcio",
    "napoli": "SSC Napoli", "naples": "SSC Napoli",
    "atletico madrid": "Atlético de Madrid", "olympique lyonnais": "OL",
    "olympique de marseille": "OM", "lille": "LOSC Lille", "rennes": "Stade Rennais FC",
}
AMBIGUOUS_CLUB_ALIASES = {
    "manchester": ("Man Utd", "Manchester City"),
    "milan": ("Milano FC", "Lombardia FC"),
    "inter": ("Lombardia FC", "Inter Miami CF"),
    "fcb": ("FC Barcelona", "FC Bayern München"),
    "real": ("Real Madrid", "Real Sociedad", "Real Betis", "Real Salt Lake"),
}
LEAGUE_ALIASES = {"ligue 1": "Ligue 1 McDonald's", "la liga": "LALIGA EA SPORTS", "serie a": "Serie A Enilive"}
PLAYER_ALIASES = {
    "vinicius junior": "Vini Jr.",
    "frank anguissa": "André-Franck Zambo Anguissa",
    "chimy avila": "Ezequiel Ávila",
    "taty castellanos": "Valentin Castellanos",
}

Intent = Literal["recommend", "similar", "compare", "refine", "out_of_scope", "tactical_advice"]
Position = Literal["GK", "CB", "LB", "RB", "CDM", "CM", "CAM", "LM", "RM", "LW", "RW", "ST"]
Foot = Literal["Left", "Right"]
Attribute = Literal[
    "PAC", "SHO", "PAS", "DRI", "DEF", "PHY", "Acceleration", "Sprint Speed", "Positioning",
    "Finishing", "Shot Power", "Long Shots", "Volleys", "Penalties", "Vision", "Crossing",
    "Free Kick Accuracy", "Short Passing", "Long Passing", "Curve", "Dribbling", "Agility", "Balance",
    "Reactions", "Ball Control", "Composure", "Interceptions", "Heading Accuracy", "Def Awareness",
    "Standing Tackle", "Sliding Tackle", "Jumping", "Stamina", "Strength", "Aggression",
    "GK Diving", "GK Handling", "GK Kicking", "GK Positioning", "GK Reflexes",
]
ClarifyField = Literal[
    "filters.position", "filters.min_age", "filters.max_age", "filters.max_budget_eur", "filters.foot",
    "filters.league", "filters.club", "preferences.foot", "preferences.attributes",
    "preferences.play_styles", "preferences.tactical_role", "players",
]
NonEmptyText = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class Filters(StrictModel):
    """Mandatory conditions when specified by the coach."""

    position: Position | None = None
    min_age: PositiveInt | None = None
    max_age: PositiveInt | None = None
    max_budget_eur: NonNegativeInt | None = None
    foot: Foot | None = None
    league: NonEmptyText | None = None
    club: NonEmptyText | None = None

    @model_validator(mode="after")
    def check_age_range(self) -> Self:
        if self.min_age is not None and self.max_age is not None and self.min_age > self.max_age:
            raise ValueError("min_age must not exceed max_age")
        return self


class Preferences(StrictModel):
    """Ranking preferences and tactical context from the coach."""

    foot: Foot | None = None
    attributes: Annotated[list[Attribute], Field(min_length=1)] | None = None
    play_styles: Annotated[list[NonEmptyText], Field(min_length=1)] | None = None
    tactical_role: NonEmptyText | None = None

    @field_validator("attributes")
    @classmethod
    def unique_attributes(cls, value: list[Attribute] | None) -> list[Attribute] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("attributes must be distinct")
        return value

    @field_validator("play_styles")
    @classmethod
    def unique_play_styles(cls, value: list[str] | None) -> list[str] | None:
        if value is not None:
            bases = {label.casefold().removesuffix("+") for label in value}
            if len(bases) != len(value):
                raise ValueError("play styles and their + variants must not repeat the same base style")
        return value


class PlayerReference(StrictModel):
    """A spoken name with an optional club to resolve homonyms."""

    name: NonEmptyText
    club: NonEmptyText | None = None


class CriteriaRequest(StrictModel):
    """The five fields of a recruitment request, including incomplete turns."""

    intent: Intent
    filters: Filters = Field(default_factory=Filters)
    preferences: Preferences = Field(default_factory=Preferences)
    players: Annotated[list[PlayerReference], Field(min_length=1, max_length=2)] | None = None
    clarify: ClarifyField | None = None

    @model_validator(mode="after")
    def check_request(self) -> Self:
        supplied = self.model_dump(exclude_unset=True)
        if self.intent in ("out_of_scope", "tactical_advice") and supplied.keys() - {"intent"}:
            raise ValueError("out-of-scope and tactical requests only accept intent")
        if self.intent == "compare" and supplied.keys() & {"filters", "preferences"}:
            raise ValueError("comparison only accepts player references and their clarification")
        if self.intent == "compare" and self.clarify not in (None, "players"):
            raise ValueError("comparison can only ask for a player reference")
        if self.intent == "recommend" and ("players" in supplied or self.clarify == "players"):
            raise ValueError("recommend does not accept a player reference")
        if self.intent in ("similar", "refine") and self.players is not None and len(self.players) != 1:
            raise ValueError("similarity takes one reference player")

        if self.intent != "refine":
            for section in ("filters", "preferences"):
                if None in supplied.get(section, {}).values():
                    raise ValueError("explicit null in criteria is reserved for refine")
            if "players" in supplied and self.players is None:
                raise ValueError("explicit null for players is reserved for refine")

        if self.clarify == "players" and len(self.players or []) >= (2 if self.intent == "compare" else 1):
            raise ValueError("a complete list of player references cannot also request a missing player")
        if self.clarify is not None and "." in self.clarify:
            section, field = self.clarify.split(".")
            if field in supplied.get(section, {}):
                raise ValueError("a field cannot be changed and asked for in the same request")

        if self.filters.foot and self.preferences.foot and self.filters.foot != self.preferences.foot:
            raise ValueError("required and preferred foot disagree")
        if self.filters.position not in (None, "GK"):
            if any(attribute.startswith("GK ") for attribute in self.preferences.attributes or []):
                raise ValueError("goalkeeper attributes require a goalkeeper position")
        return self


class ClarificationNeeded(ValueError):
    """A missing or ambiguous field that the caller can ask the coach about."""

    def __init__(self, field: str, message: str):
        self.field = field
        super().__init__(message)


def load_catalogue(path: Path = PLAYERS_PATH) -> pd.DataFrame:
    """Read only the columns needed to validate a request."""
    return pd.read_parquet(path, columns=CATALOGUE_COLUMNS)


def resolve_label(value: str, labels: pd.Series, aliases: dict[str, str], field: str) -> str:
    """Resolve a catalogue label without selecting an arbitrary fuzzy match."""
    key = normalize_text(value)
    key = normalize_text(aliases.get(key, value))
    matches = labels.loc[labels.map(normalize_text).eq(key)].dropna().unique()
    if len(matches) != 1:
        raise ClarificationNeeded(field, f"Label {value!r} is unknown or ambiguous for {field}.")
    return str(matches[0])


def resolve_player(reference: PlayerReference, catalogue: pd.DataFrame) -> int:
    """Resolve a name and optional club to a single catalogue player ID."""
    name = PLAYER_ALIASES.get(normalize_text(reference.name), reference.name)
    matches = catalogue.loc[catalogue["Name"].map(normalize_text).eq(normalize_text(name))]
    if reference.club is not None:
        club = resolve_label(reference.club, catalogue["Team"], CLUB_ALIASES, "players")
        matches = matches.loc[matches["Team"].eq(club)]
    if matches.empty:
        raise ClarificationNeeded("players", f"Player {reference.name!r} was not found in the catalogue.")
    if len(matches) > 1:
        clubs = ", ".join(sorted(matches["Team"].unique()))
        raise ClarificationNeeded("players", f"Player {reference.name!r} is ambiguous. Clubs: {clubs}.")
    return int(matches["player_id"].iloc[0])


def split_play_styles(value: str) -> list[str]:
    """Split the comma-separated EA FC catalogue field."""
    return [label.strip() for label in value.split(",") if label.strip()]


def matches_play_style(requested: str, available: str | None) -> bool:
    """Match one base style or an explicitly requested + variant."""
    if not isinstance(available, str):
        return False
    labels = {label.casefold() for label in split_play_styles(available)}
    requested = requested.strip().casefold()
    return requested in labels or (not requested.endswith("+") and requested + "+" in labels)


def missing_information(request: CriteriaRequest) -> str | None:
    """Report a needed field without filling in a value for the coach."""
    if request.clarify is not None:
        return request.clarify
    player_count = len(request.players or [])
    if request.intent == "similar" and player_count == 0:
        return "players"
    if request.intent == "compare" and player_count < 2:
        return "players"
    if request.intent == "recommend":
        actionable = request.preferences.model_dump(exclude_none=True, exclude={"tactical_role"})
        if not request.filters.model_dump(exclude_none=True) and not actionable:
            return "filters.position"
    return None


def validate_catalogue(request: CriteriaRequest, catalogue: pd.DataFrame) -> tuple[CriteriaRequest, list[int]]:
    """Return canonical criteria and player IDs for a complete catalogue request."""
    if request.intent == "refine":
        raise ValueError("apply the refinement to a search before checking the catalogue")
    field = missing_information(request)
    if field is not None:
        raise ClarificationNeeded(field, f"More information is needed for {field}.")
    if request.intent in ("tactical_advice", "out_of_scope"):
        return request, []

    data = request.model_dump(exclude_unset=True)
    if request.filters.league is not None:
        data["filters"]["league"] = resolve_label(request.filters.league, catalogue["League"], LEAGUE_ALIASES, "filters.league")
    if request.filters.club is not None:
        data["filters"]["club"] = resolve_label(request.filters.club, catalogue["Team"], CLUB_ALIASES, "filters.club")
    if request.filters.club is not None and request.filters.league is not None:
        filters = data["filters"]
        pair = catalogue["Team"].eq(filters["club"]) & catalogue["League"].eq(filters["league"])
        if not pair.any():
            raise ClarificationNeeded("filters.league", "The club and league do not match in the EA FC catalogue.")

    if request.preferences.play_styles is not None:
        styles = catalogue["play style"].dropna().str.split(",").explode().str.strip()
        #accept a base style even if only its improved variant is in the catalogue
        labels = {label.casefold(): label for label in styles if label}
        labels.update({label.removesuffix("+").casefold(): label.removesuffix("+") for label in styles if label})
        selected = []
        for style in request.preferences.play_styles:
            if style.casefold() not in labels:
                raise ClarificationNeeded("preferences.play_styles", f"Unknown EA FC play style: {style!r}.")
            selected.append(labels[style.casefold()])
        data["preferences"]["play_styles"] = selected

    player_ids = [resolve_player(reference, catalogue) for reference in request.players or []]
    if len(set(player_ids)) != len(player_ids):
        raise ClarificationNeeded("players", "Choose two different players to compare.")
    return CriteriaRequest.model_validate(data), player_ids


def update_search(active: CriteriaRequest | None, turn: CriteriaRequest) -> CriteriaRequest | None:
    """Build a candidate search state without changing the previous state."""
    if turn.intent in SEARCH_INTENTS:
        return turn
    if turn.intent != "refine":
        return active
    if active is None or active.intent not in SEARCH_INTENTS:
        raise ClarificationNeeded("search", "Start a search before refining it.")
    if turn.clarify is not None:
        raise ClarificationNeeded(turn.clarify, f"More information is needed for {turn.clarify}.")

    data = active.model_dump(exclude_unset=True)
    changes = turn.model_dump(exclude_unset=True)
    if not changes.get("filters") and not changes.get("preferences") and "players" not in changes:
        raise ClarificationNeeded("search", "Specify which search criterion to change.")

    #keep omitted fields and remove only fields set to null in the new turn
    for section in ("filters", "preferences"):
        values = data.setdefault(section, {})
        for field, value in changes.get(section, {}).items():
            if value is None:
                values.pop(field, None)
            else:
                values[field] = value
    #a newly required foot replaces the soft preference for that same criterion
    if changes.get("filters", {}).get("foot"):
        data.get("preferences", {}).pop("foot", None)
    elif changes.get("preferences", {}).get("foot"):
        data.get("filters", {}).pop("foot", None)

    if "players" in changes:
        if turn.players is None:
            data.pop("players", None)
            data["intent"] = "recommend"
        elif active.intent == "similar":
            data["players"] = changes["players"]
        else:
            raise ValueError("start a similarity search to add its reference player")

    return CriteriaRequest.model_validate(data)


def add_comparison_player(draft: CriteriaRequest, player: PlayerReference) -> CriteriaRequest:
    """Complete a pending comparison while keeping its first reference."""
    if draft.intent != "compare" or len(draft.players or []) == 2:
        raise ValueError("a pending comparison is required")
    return CriteriaRequest(intent="compare", players=[*(draft.players or []), player])


def tactical_query(request: CriteriaRequest, original_text: str) -> str | None:
    """Pass the original coach message to the future tactical module."""
    if request.intent == "tactical_advice":
        return original_text
    return None
