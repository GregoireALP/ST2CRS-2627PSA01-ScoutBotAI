"""Discover player profiles within groups of primary EA FC positions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.recommender import GK_ATTRIBUTES, load_players


GROUPS = {
    "Centre-backs": ["CB"],
    "Full-backs": ["LB", "RB"],
    "Central midfielders": ["CDM", "CM", "CAM"],
    "Wide attackers": ["LM", "RM", "LW", "RW"],
    "Strikers": ["ST"],
    "Goalkeepers": ["GK"],
}
FEATURES = {
    "Centre-backs": ["PAC", "Long Passing", "Heading Accuracy", "Standing Tackle", "Strength"],
    "Full-backs": ["PAC", "Crossing", "Standing Tackle", "Stamina", "Dribbling"],
    "Central midfielders": ["Vision", "Long Passing", "Interceptions", "Dribbling", "Stamina"],
    "Wide attackers": ["PAC", "Crossing", "Finishing", "Dribbling"],
    "Strikers": ["PAC", "Finishing", "Heading Accuracy", "Strength", "Short Passing"],
    "Goalkeepers": GK_ATTRIBUTES,
}
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data/processed/archetypes.parquet"
SEED = 42


def wide_style_features(rows):
    """Describe the balance between attacking, crossing and defensive support."""
    return pd.DataFrame({
        "Crossing vs finishing": rows["Crossing"] - rows["Finishing"],
        "Defensive support vs finishing": rows[["Interceptions", "Standing Tackle"]].mean(axis=1, skipna=False) - rows["Finishing"],
        "Pace vs dribbling": rows["PAC"] - rows["Dribbling"],
    }, index=rows.index)


def select_gmm(scaled):
    """Select the lowest BIC among converged candidates with sufficient members."""
    candidates = []
    best_model = None
    best_bic = np.inf
    #compare covariance structures as well as the number of components
    with threadpool_limits(limits=1):
        for covariance in ("tied", "diag", "full"):
            for k in range(1, 6):
                model = GaussianMixture(n_components=k, covariance_type=covariance, n_init=10,
                                        max_iter=500, reg_covar=1e-5, random_state=SEED)
                model.fit(scaled)
                counts = np.bincount(model.predict(scaled), minlength=k)
                bic = model.bic(scaled)
                eligible = model.converged_ and counts.min() >= 10
                candidates.append({"covariance": covariance, "k": k, "bic": bic, "converged": model.converged_,
                                   "min_size": counts.min(), "eligible": eligible})
                if eligible and bic < best_bic:
                    best_model = model
                    best_bic = bic
    if best_model is None:
        raise ValueError("No converged GMM with sufficient members")
    return best_model, pd.DataFrame(candidates)


def fit_groups(players, use_wide_contrasts=True):
    """Fit GMMs by primary position family, with the published reference available for comparison."""
    if players["player_id"].isna().any() or players["player_id"].duplicated().any():
        raise ValueError("Player IDs must be unique and present")
    positions = [position for group in GROUPS.values() for position in group]
    if not players["Position"].isin(positions).all():
        raise ValueError("Unknown primary position")

    results = {}
    for group, positions in GROUPS.items():
        rows = players[players["Position"].isin(positions)].sort_values("player_id").reset_index(drop=True)
        features = FEATURES[group]
        #compare each rating with the player's overall rating to focus on relative strengths
        values = rows[features].subtract(rows["OVR"], axis=0)
        if group == "Wide attackers" and use_wide_contrasts:
            #skill contrasts describe the two-way wide profile more reliably
            values = wide_style_features(rows)
            features = features + ["Interceptions", "Standing Tackle"]
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or invalid ratings in {group}")
        scaled = StandardScaler().fit_transform(values)

        best_model, candidates = select_gmm(scaled)
        probabilities = best_model.predict_proba(scaled)
        labels = probabilities.argmax(axis=1)
        results[group] = {"players": rows, "features": features, "scaled": scaled,
                          "model": best_model, "probabilities": probabilities, "labels": labels,
                          "candidates": candidates, "model_features": list(values.columns)}
    return results


#names follow the observed component means, in increasing order of the chosen rating
ARCHETYPE_NAMES = {
    "Centre-backs": (None, ["General centre-back"]),
    "Full-backs": (None, ["General full-back"]),
    "Central midfielders": ("Interceptions", ["Creative midfielder", "Defensive midfielder"]),
    "Wide attackers": ("Defensive support vs finishing", ["Attack-oriented wide player", "Defensive-support wide player"]),
    "Strikers": (None, ["General striker"]),
    "Goalkeepers": (None, ["General goalkeeper"]),
}


def component_names(group, result):
    """Associate components with names reviewed on the current catalogue."""
    attribute, names = ARCHETYPE_NAMES[group]
    if group == "Wide attackers" and "Defensive support vs finishing" not in result["model_features"]:
        attribute = "Crossing"
        names = ["Finishing-oriented winger", "Crossing-oriented winger"]
    model = result["model"]
    if model.n_components != len(names):
        raise ValueError(f"Review archetype names for the new {group} model")
    order = np.arange(model.n_components)
    if attribute is not None:
        column = result["model_features"].index(attribute)
        order = np.argsort(model.means_[:, column])
    return dict(zip(order, names))


def build_archetypes(results):
    """Create one row per player and component of the player's position group."""
    tables = []
    for group, result in results.items():
        names = component_names(group, result)
        for cluster, (component, name) in enumerate(names.items()):
            table = pd.DataFrame({
                "player_id": result["players"]["player_id"],
                "position_group": group,
                "cluster": cluster,
                "archetype": name,
                "probability": result["probabilities"][:, component],
                "is_primary": result["labels"] == component,
            })
            tables.append(table)
    return pd.concat(tables, ignore_index=True).sort_values(["player_id", "cluster"]).reset_index(drop=True)


def load_archetypes(path=OUTPUT_PATH):
    """Load the precomputed profile probabilities."""
    return pd.read_parquet(path)


def get_archetypes(player_id, archetypes):
    """Return a player's component probabilities, highest first."""
    rows = archetypes[archetypes["player_id"] == player_id]
    if rows.empty:
        raise ValueError(f"Unknown player ID: {player_id}")
    return rows.sort_values("probability", ascending=False).reset_index(drop=True)


def plot_archetypes(results):
    """Project the standardized features into two dimensions for visualization."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    for ax, (group, result) in zip(axes.flat, results.items()):
        pca = PCA(n_components=2)
        points = pca.fit_transform(result["scaled"])
        centres = pca.transform(result["model"].means_)
        variance = pca.explained_variance_ratio_ * 100
        for component, name in component_names(group, result).items():
            mask = result["labels"] == component
            dots = ax.scatter(points[mask, 0], points[mask, 1], s=21, alpha=0.65,
                              label=f"{name} ({mask.sum()})")
            ax.scatter(*centres[component], marker="X", s=100, color=dots.get_facecolor()[0],
                       edgecolor="black", linewidth=0.8)
        ax.set_title(f"{group} - {len(points)} players")
        ax.set_xlabel(f"PC1 ({variance[0]:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({variance[1]:.1f}% variance)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.2)
    fig.suptitle("Player archetypes by primary position group (PCA)", fontsize=16)
    return fig


def main():
    results = fit_groups(load_players())
    archetypes = build_archetypes(results)
    archetypes.to_parquet(OUTPUT_PATH, index=False)
    figure = plot_archetypes(results)
    figure.savefig(OUTPUT_PATH.parents[2] / "results/archetypes_pca.png", dpi=160)
    print(archetypes[archetypes["is_primary"]].groupby(["position_group", "archetype"]).size())


if __name__ == "__main__":
    main()
