"""Join EA FC 25 player ratings with Transfermarkt market data."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from unidecode import unidecode

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANUAL_PATH = ROOT / "data" / "manual" / "manual_matches.csv"
OUTPUT_PATH = PROCESSED_DIR / "players.parquet"
REVIEW_PATH = PROCESSED_DIR / "to_review.csv"

MIN_OVR = 78
MIN_LAST_SEASON = 2023
REF_DATE = pd.Timestamp("2024-09-27")
MAX_AGE_GAP = 1
MIN_CANDIDATE_SCORE = 70
MIN_SCORE = 90
MIN_SCORE_GAP = 5
INCLUSION_WEIGHT = 0.9
HEIGHT_TOLERANCE_CM = 2
HEIGHT_BONUS = 5
CLUB_BONUS = 5
NATION_BONUS = 5
CLUB_MIN_SIMILARITY = 80
N_CANDIDATES = 3
N_SAMPLES = 20
SEED = 42
NAME_SUFFIXES = {"jr", "junior", "filho", "neto"}
NATION_ALIASES = {"holland": "netherlands", "turkey": "turkiye"}
MATCHED_STATUSES = ["exact", "fuzzy", "manual"]
TM_COLUMNS = [
    "player_id",
    "date_of_birth",
    "foot",
    "height_in_cm",
    "sub_position",
    "contract_expiration_date",
    "current_club_name",
    "market_value_ref_eur",
    "market_value_latest_eur",
    "domestic_competition_id",
]


def load_raw(raw_dir=RAW_DIR):
    """Load the four raw source files.

    Parameters
    ----------
    raw_dir : Path
        Directory containing the raw CSV files.

    Returns
    -------
    tuple of pandas.DataFrame
        FC 25 players, Transfermarkt players, valuations and clubs.
    """
    names = ["male_players", "players", "player_valuations", "clubs"]
    return tuple(pd.read_csv(raw_dir / f"{name}.csv", low_memory=False) for name in names)


def normalize_text(text):
    """Transliterate, lowercase and strip punctuation from a string.

    Parameters
    ----------
    text : str or None
        Raw text.

    Returns
    -------
    str
        Normalized text, empty when the input is missing.
    """
    if not isinstance(text, str):
        return ""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", unidecode(text).lower()).split())


def normalize_name(name):
    """Normalize a player name and drop common suffixes.

    Parameters
    ----------
    name : str or None
        Raw player name.

    Returns
    -------
    str
        Normalized name; suffixes are kept when they are the whole name.
    """
    tokens = normalize_text(name).split()
    kept = [token for token in tokens if token not in NAME_SUFFIXES]
    return " ".join(kept or tokens)


def age_at(dates, ref=REF_DATE):
    """Compute ages in full years at a reference date.

    Parameters
    ----------
    dates : pandas.Series
        Birth dates.
    ref : pandas.Timestamp
        Reference date.

    Returns
    -------
    pandas.Series
        Age in years.
    """
    later = (dates.dt.month > ref.month) | ((dates.dt.month == ref.month) & (dates.dt.day > ref.day))
    return ref.year - dates.dt.year - later.astype(int)


def prepare_fc(fc, min_ovr=MIN_OVR):
    """Filter FC 25 players and add matching keys.

    Parameters
    ----------
    fc : pandas.DataFrame
        Raw FC 25 players.
    min_ovr : int
        Minimum overall rating kept.

    Returns
    -------
    pandas.DataFrame
        Filtered players with normalized name, team and height.
    """
    fc = fc.drop(columns=[c for c in fc.columns if c.startswith("Unnamed")])
    fc = fc[fc["OVR"] >= min_ovr].reset_index(drop=True)
    return fc.assign(
        name_norm=fc["Name"].map(normalize_name),
        team_norm=fc["Team"].map(normalize_text),
        nation_norm=fc["Nation"].map(normalize_text).replace(NATION_ALIASES),
        height_cm=fc["Height"].str.extract(r"(\d+)\s*cm", expand=False).astype(float),
    )


def add_reference_values(tm, valuations, ref=REF_DATE):
    """Attach the last valuation and club known at the reference date.

    Parameters
    ----------
    tm : pandas.DataFrame
        Transfermarkt players.
    valuations : pandas.DataFrame
        Transfermarkt valuation history.
    ref : pandas.Timestamp
        Reference date.

    Returns
    -------
    pandas.DataFrame
        Players with ``market_value_ref_eur`` and ``club_ref_name``.
    """
    right = (
        valuations.assign(date=pd.to_datetime(valuations["date"]).astype("datetime64[ns]"))
        .rename(columns={"market_value_in_eur": "market_value_ref_eur", "current_club_name": "club_ref_name"})
        .sort_values("date")[["date", "player_id", "market_value_ref_eur", "club_ref_name"]]
    )
    left = tm[["player_id"]].assign(date=pd.Timestamp(ref)).astype({"date": "datetime64[ns]"})
    ref_values = pd.merge_asof(left, right, on="date", by="player_id", direction="backward")
    return tm.merge(ref_values.drop(columns="date"), on="player_id", how="left")


def prepare_tm(players, valuations):
    """Keep Transfermarkt players with a birth date and add matching keys.

    Parameters
    ----------
    players : pandas.DataFrame
        Raw Transfermarkt players.
    valuations : pandas.DataFrame
        Transfermarkt valuation history.

    Returns
    -------
    pandas.DataFrame
        Players with age at reference date, normalized names, clubs and nationality.
    """
    tm = players[players["date_of_birth"].notna()].copy()
    tm["date_of_birth"] = pd.to_datetime(tm["date_of_birth"])
    tm["contract_expiration_date"] = pd.to_datetime(tm["contract_expiration_date"])
    tm = add_reference_values(tm.rename(columns={"market_value_in_eur": "market_value_latest_eur"}), valuations)
    name_norm = tm["name"].map(normalize_name)
    return tm.assign(
        age_ref=age_at(tm["date_of_birth"]),
        name_norm=name_norm,
        n_tokens=name_norm.str.count(" ") + 1,
        first_name_norm=tm["first_name"].map(normalize_name),
        last_name_norm=tm["last_name"].map(normalize_name),
        club_norm=tm["current_club_name"].map(normalize_text),
        club_ref_norm=tm["club_ref_name"].map(normalize_text),
        nation_norm=tm["country_of_citizenship"].map(normalize_text),
    ).reset_index(drop=True)


def candidate_pool(tm, min_last_season=MIN_LAST_SEASON):
    """Restrict Transfermarkt players to recently active ones.

    Parameters
    ----------
    tm : pandas.DataFrame
        Prepared Transfermarkt players.
    min_last_season : int
        Minimum last season kept.

    Returns
    -------
    pandas.DataFrame
        Players eligible for automatic matching.
    """
    return tm[tm["last_season"] >= min_last_season].reset_index(drop=True)


def similarity(query, choices, scorer):
    """Score one string against many with a rapidfuzz scorer.

    Parameters
    ----------
    query : str
        String to compare.
    choices : array-like of str
        Candidate strings.
    scorer : callable
        Rapidfuzz scorer.

    Returns
    -------
    numpy.ndarray
        Scores between 0 and 100.
    """
    return process.cdist([query], list(choices), scorer=scorer, workers=-1)[0]


def score_candidates(fc_row, cand):
    """Score Transfermarkt candidates for one FC 25 player.

    Parameters
    ----------
    fc_row : pandas.Series
        FC 25 player.
    cand : pandas.DataFrame
        Age-compatible Transfermarkt players.

    Returns
    -------
    tuple of numpy.ndarray
        Name score and total score including height, club and nationality bonuses.
    """
    name = fc_row["name_norm"]
    single = " " not in name
    partial = similarity(name, cand["name_norm"], fuzz.partial_ratio) * (single | (cand["n_tokens"] == 1)).to_numpy()
    inclusion = np.maximum(similarity(name, cand["name_norm"], fuzz.token_set_ratio), partial)
    name_score = np.maximum(similarity(name, cand["name_norm"], fuzz.token_sort_ratio), INCLUSION_WEIGHT * inclusion)
    if single:
        name_score = np.maximum.reduce([
            name_score,
            similarity(name, cand["last_name_norm"], fuzz.ratio),
            similarity(name, cand["first_name_norm"], fuzz.ratio),
        ])
    height_ok = ((cand["height_in_cm"] - fc_row["height_cm"]).abs() <= HEIGHT_TOLERANCE_CM).to_numpy()
    club_score = np.maximum(
        similarity(fc_row["team_norm"], cand["club_norm"], fuzz.token_set_ratio),
        similarity(fc_row["team_norm"], cand["club_ref_norm"], fuzz.token_set_ratio),
    )
    nation_score = similarity(fc_row["nation_norm"], cand["nation_norm"], fuzz.token_set_ratio)
    total = (
        name_score
        + HEIGHT_BONUS * height_ok
        + CLUB_BONUS * (club_score >= CLUB_MIN_SIMILARITY)
        + NATION_BONUS * (nation_score >= CLUB_MIN_SIMILARITY)
    )
    return name_score, np.round(total, 1)


def match_player(fc_row, tm):
    """Match one FC 25 player to Transfermarkt.

    Parameters
    ----------
    fc_row : pandas.Series
        FC 25 player.
    tm : pandas.DataFrame
        Prepared Transfermarkt players.

    Returns
    -------
    dict
        ``match_status``, ``player_id``, ``match_score`` and ``candidates``.
    """
    cand = tm[(tm["age_ref"] - fc_row["Age"]).abs() <= MAX_AGE_GAP]
    exact = cand[cand["name_norm"] == fc_row["name_norm"]]
    name_score, total = score_candidates(fc_row, cand)
    ranked = cand.assign(score=total, name_score=name_score).nlargest(N_CANDIDATES, "score")
    candidates = ranked[["player_id", "name", "current_club_name", "age_ref", "score"]].to_dict("records")
    if len(exact) == 1:
        return {"match_status": "exact", "player_id": exact["player_id"].iloc[0], "match_score": 100.0, "candidates": candidates}
    top = ranked[ranked["name_score"] >= MIN_CANDIDATE_SCORE]
    if top.empty:
        return {"match_status": "not_found", "player_id": pd.NA, "match_score": np.nan, "candidates": candidates}
    scores = top["score"].to_numpy()
    gap = scores[0] - (scores[1] if len(scores) > 1 else 0)
    accepted = scores[0] >= MIN_SCORE and gap >= MIN_SCORE_GAP
    return {
        "match_status": "fuzzy" if accepted else "review",
        "player_id": top["player_id"].iloc[0] if accepted else pd.NA,
        "match_score": float(scores[0]),
        "candidates": candidates,
    }


def match_all(fc, tm):
    """Run automatic matching for every FC 25 player.

    Parameters
    ----------
    fc : pandas.DataFrame
        Prepared FC 25 players.
    tm : pandas.DataFrame
        Prepared Transfermarkt players.

    Returns
    -------
    pandas.DataFrame
        FC 25 players with match columns.
    """
    results = pd.DataFrame([match_player(row, tm) for _, row in fc.iterrows()], index=fc.index)
    return fc.join(results.astype({"player_id": "Int64"}))


def load_manual_matches(fc, tm, path=MANUAL_PATH):
    """Read and validate the manual matches before matching players.

    Parameters
    ----------
    fc : pandas.DataFrame
        FC 25 players retained for matching.
    tm : pandas.DataFrame
        Prepared Transfermarkt players available for export.
    path : Path
        CSV with ``fc_name``, ``fc_team`` and ``player_id``.

    Returns
    -------
    pandas.DataFrame
        Validated manual matches, empty if the file is absent.
    """
    columns = ["fc_name", "fc_team", "player_id"]
    if not path.exists():
        return pd.DataFrame(columns=columns)

    try:
        manual = pd.read_csv(path, dtype="string")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Invalid manual matches CSV: {path}\n{error}") from error

    missing_columns = [column for column in columns if column not in manual.columns]
    if missing_columns:
        raise ValueError(f"Invalid manual matches in {path}: missing columns {', '.join(missing_columns)}")
    if not isinstance(manual.index, pd.RangeIndex):
        raise ValueError(f"Invalid manual matches in {path}: more fields than CSV headers")

    manual = manual[columns].copy()
    manual["player_id"] = pd.to_numeric(manual["player_id"], errors="coerce")

    #count fc keys to reject missing or ambiguous players
    fc_counts = fc.value_counts(["Name", "Team"]).reset_index(name="fc_count")
    checked = manual.merge(fc_counts, left_on=["fc_name", "fc_team"], right_on=["Name", "Team"], how="left")
    checks = [
        (checked["fc_count"].isna(), "FC 25 player and team not found among retained players"),
        (checked["fc_count"].gt(1), "ambiguous FC 25 player and team"),
        (~checked["player_id"].isin(tm["player_id"]), "invalid or unknown Transfermarkt player_id in prepared data"),
        (checked.duplicated(["fc_name", "fc_team"], keep=False), "duplicate manual FC 25 player and team"),
        (checked["player_id"].notna() & checked["player_id"].duplicated(keep=False), "duplicate manual Transfermarkt player_id"),
    ]
    errors = []
    for invalid_rows, reason in checks:
        if invalid_rows.any():
            entries = ", ".join(str(index + 1) for index in checked.index[invalid_rows])
            errors.append(f"data entries {entries}: {reason}")
    if errors:
        raise ValueError(f"Invalid manual matches in {path}\n" + "\n".join(errors))

    manual["player_id"] = manual["player_id"].astype("Int64")
    return manual


def apply_manual(fc, manual):
    """Override automatic matches with validated manual correspondences.

    Parameters
    ----------
    fc : pandas.DataFrame
        Matched FC 25 players.
    manual : pandas.DataFrame
        Validated manual matches from ``load_manual_matches``.

    Returns
    -------
    pandas.DataFrame
        Players with manual matches applied.
    """
    if manual.empty:
        return fc
    keys = fc[["Name", "Team"]].merge(manual, left_on=["Name", "Team"], right_on=["fc_name", "fc_team"], how="left")
    hit = keys["player_id"].notna().to_numpy()
    fc = fc.copy()
    fc.loc[hit, "player_id"] = keys.loc[hit, "player_id"].to_numpy()
    fc.loc[hit, "match_status"] = "manual"
    fc.loc[hit, "match_score"] = np.nan
    return fc


def flag_duplicates(fc):
    """Send players sharing a Transfermarkt id back to review.

    Parameters
    ----------
    fc : pandas.DataFrame
        Matched FC 25 players.

    Returns
    -------
    tuple
        Updated players and the list of duplicated ``player_id``.
    """
    matched = fc["match_status"].isin(MATCHED_STATUSES)
    dup = matched & fc["player_id"].duplicated(keep=False)
    manual = fc["match_status"] == "manual"
    manual_dup = manual & fc["player_id"].where(manual).duplicated(keep=False)
    demote = dup & (~manual | manual_dup)
    fc = fc.copy()
    fc.loc[demote, "match_status"] = "review"
    return fc, sorted(fc.loc[dup, "player_id"].unique().tolist())


def build_output(fc, tm, clubs):
    """Assemble the final player table.

    Parameters
    ----------
    fc : pandas.DataFrame
        Matched FC 25 players.
    tm : pandas.DataFrame
        Prepared Transfermarkt players.
    clubs : pandas.DataFrame
        Transfermarkt clubs.

    Returns
    -------
    pandas.DataFrame
        Matched players with FC 25 and Transfermarkt columns.
    """
    tm = tm.merge(
        clubs[["club_id", "domestic_competition_id"]], left_on="current_club_id", right_on="club_id", how="left"
    )
    matched = fc[fc["match_status"].isin(MATCHED_STATUSES)].drop(columns=["name_norm", "team_norm", "nation_norm", "height_cm", "candidates"])
    return matched.merge(tm[TM_COLUMNS], on="player_id", how="left")


def build_review(fc):
    """List unresolved players with their best candidates.

    Parameters
    ----------
    fc : pandas.DataFrame
        Matched FC 25 players.

    Returns
    -------
    pandas.DataFrame
        One row per ``review`` or ``not_found`` player, candidates in wide format.
    """
    todo = fc[fc["match_status"].isin(["review", "not_found"])]
    rows = []
    for _, row in todo.iterrows():
        record = {"fc_name": row["Name"], "fc_team": row["Team"], "fc_age": row["Age"], "OVR": row["OVR"], "match_status": row["match_status"]}
        for i, cand in enumerate(row["candidates"], 1):
            record.update({f"cand{i}_{k}": v for k, v in cand.items()})
        rows.append(record)
    return pd.DataFrame(rows)


def print_summary(fc, duplicates, tm):
    """Print the matching summary and a random sample of fuzzy matches.

    Parameters
    ----------
    fc : pandas.DataFrame
        Matched FC 25 players.
    duplicates : list
        Duplicated Transfermarkt ids.
    tm : pandas.DataFrame
        Prepared Transfermarkt players.
    """
    counts = fc["match_status"].value_counts()
    stats = pd.DataFrame({"n": counts, "pct": (100 * counts / len(fc)).round(1)})
    automatic_rate = fc["match_status"].isin(["exact", "fuzzy"]).mean()
    coverage = fc["match_status"].isin(MATCHED_STATUSES).mean()
    print(f"FC 25 players (OVR >= {MIN_OVR}): {len(fc)}")
    print(stats.to_string())
    print(f"Automatic match rate: {automatic_rate:.2%}")
    print(f"Total match rate: {coverage:.2%}")
    print(f"Duplicated player_id: {len(duplicates)} {duplicates}")
    fuzzy = fc[fc["match_status"] == "fuzzy"]
    sample = fuzzy.sample(min(N_SAMPLES, len(fuzzy)), random_state=SEED).merge(
        tm[["player_id", "name", "current_club_name"]], on="player_id"
    )
    print(sample[["Name", "Team", "name", "current_club_name", "match_score"]].to_string(index=False))


def main():
    """Run the full join and write the outputs."""
    fc_raw, players, valuations, clubs = load_raw()
    fc = prepare_fc(fc_raw)
    tm = prepare_tm(players, valuations)
    manual = load_manual_matches(fc, tm)
    fc = apply_manual(match_all(fc, candidate_pool(tm)), manual)
    fc, duplicates = flag_duplicates(fc)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MANUAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    build_output(fc, tm, clubs).to_parquet(OUTPUT_PATH, index=False)
    build_review(fc).to_csv(REVIEW_PATH, index=False)
    print_summary(fc, duplicates, tm)


if __name__ == "__main__":
    main()
