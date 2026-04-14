"""
Module 5 Week A — Stretch: Regularization Explorer
====================================================
Trains LogisticRegression at 20 logarithmically-spaced values of C
(0.001 → 100) for both L1 and L2 penalties, records every coefficient,
and produces a publication-quality regularization path plot.

Run: python regularization_explorer.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless — remove this line if you want an interactive window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_data(filepath="data/telecom_churn.csv"):
    """Load the telecom churn dataset.

    Returns:
        DataFrame with all columns.
    """
    possible_paths = [
        filepath,
        os.path.join("starter", filepath),
        os.path.join("starter", "data", "telecom_churn.csv"),
        os.path.join("data", "telecom_churn.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            filepath = path
            break
    df = pd.read_csv(filepath)
    print(f"Shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    if "churned" in df.columns:
        print(
            f"\nChurn distribution:\n{df['churned'].value_counts(normalize=True).round(3)}"
        )
    return df


def split_data(df, target_col, test_size=0.2, random_state=42):
    """Split data into train and test sets with stratification.

    Args:
        df: DataFrame with features and target.
        target_col: Name of the target column.
        test_size: Fraction for test set.
        random_state: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """

    X = df.drop(columns=target_col)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"  Train churn rate: {y_train.mean():.3f}")
    print(f"  Test  churn rate: {y_test.mean():.3f}")
    return (X_train, X_test, y_train, y_test)


# ── Palette — one distinct color per feature ─────────────────────────────────
FEATURE_COLORS = {
    "tenure": "#E63946",
    "monthly_charges": "#F4A261",
    "total_charges": "#2A9D8F",
    "num_support_calls": "#457B9D",
    "senior_citizen": "#A8DADC",
    "has_partner": "#C77DFF",
    "has_dependents": "#F1C40F",
}

FEATURES = list(FEATURE_COLORS.keys())
C_VALUES = np.logspace(-3, 2, 20)  # 0.001 → 100, 20 steps


def fit_regularization_paths(X_train_sc, y_train):
    """Train LR at every C for L1 and L2, return coefficient matrices.

    Returns:
        l1_coefs: ndarray (20, n_features)
        l2_coefs: ndarray (20, n_features)
    """
    l1_coefs, l2_coefs = [], []

    for C in C_VALUES:
        # L1  — liblinear handles small datasets well; saga also works
        m_l1 = LogisticRegression(
            C=C,
            penalty="l1",
            solver="liblinear",
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        m_l1.fit(X_train_sc, y_train)
        l1_coefs.append(m_l1.coef_[0])

        # L2
        m_l2 = LogisticRegression(
            C=C,
            penalty="l2",
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )
        m_l2.fit(X_train_sc, y_train)
        l2_coefs.append(m_l2.coef_[0])

    return np.array(l1_coefs), np.array(l2_coefs)


def find_zero_crossings(coef_matrix, threshold=1e-3):
    """For each feature, find the C index where its L1 coef first → 0."""
    zeroed = {}
    for i, feat in enumerate(FEATURES):
        for j, C in enumerate(C_VALUES):
            if abs(coef_matrix[j, i]) < threshold:
                zeroed[feat] = C
                break
    return zeroed  # {feature: C_value_where_it_zeroed}


def plot_regularization_paths(l1_coefs, l2_coefs, save_path="regularization_paths.png"):
    """Generate the dual-panel regularization path plot."""

    zero_crossings = find_zero_crossings(l1_coefs)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
        facecolor="#0D1117",
        gridspec_kw={"wspace": 0.08},
    )
    fig.suptitle(
        "Regularization Path  ·  Petra Telecom Churn",
        fontsize=16,
        fontweight="bold",
        color="#E6EDF3",
        y=1.01,
        fontfamily="monospace",
    )

    panels = [
        (axes[0], l1_coefs, "L1  (Lasso / liblinear)", "o"),
        (axes[1], l2_coefs, "L2  (Ridge / lbfgs)", "D"),
    ]

    for ax, coefs, title, marker in panels:
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.tick_params(colors="#8B949E", labelsize=9)
        ax.set_xscale("log")
        ax.axhline(0, color="#30363D", linewidth=1.0, zorder=1)

        # subtle grid
        ax.grid(which="both", axis="y", color="#21262D", linewidth=0.6, zorder=0)
        ax.grid(which="major", axis="x", color="#21262D", linewidth=0.6, zorder=0)

        for i, feat in enumerate(FEATURES):
            color = FEATURE_COLORS[feat]
            ax.plot(
                C_VALUES,
                coefs[:, i],
                color=color,
                linewidth=2.0,
                marker=marker,
                markersize=4,
                markevery=3,
                zorder=3,
                label=feat,
            )

        # ── L1 zero-crossing annotations ──────────────────────────────────
        if "L1" in title:
            for feat, C_zero in zero_crossings.items():
                idx = np.searchsorted(C_VALUES, C_zero)
                idx = min(idx, len(C_VALUES) - 1)
                y_val = coefs[idx, FEATURES.index(feat)]
                ax.annotate(
                    f" {feat}\n zeroed @ C={C_zero:.4f}",
                    xy=(C_zero, y_val),
                    xytext=(C_zero * 3, y_val + 0.04),
                    fontsize=6.5,
                    color=FEATURE_COLORS[feat],
                    fontfamily="monospace",
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=FEATURE_COLORS[feat],
                        lw=0.8,
                    ),
                    zorder=5,
                )

        ax.set_xlabel(
            "C  (inverse regularization strength →)", color="#8B949E", fontsize=10
        )
        ax.set_ylabel("Standardized coefficient value", color="#8B949E", fontsize=10)
        ax.set_title(
            title, color="#E6EDF3", fontsize=12, fontfamily="monospace", pad=10
        )
        ax.xaxis.set_major_formatter(mticker.LogFormatterSciNotation())

    # shared legend below both panels
    legend_handles = [
        Line2D([0], [0], color=FEATURE_COLORS[f], linewidth=2, label=f)
        for f in FEATURES
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=len(FEATURES),
        fontsize=8.5,
        frameon=False,
        labelcolor="#C9D1D9",
        bbox_to_anchor=(0.5, -0.06),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    plt.close()
    print(f"\nPlot saved → {save_path}")


def print_interpretation(l1_coefs, l2_coefs):
    """Print the 1-paragraph interpretation required by the spec."""
    zero_crossings = find_zero_crossings(l1_coefs)

    # find most/least stable features under L2 (smallest std of coef over C)
    l2_stds = {f: np.std(l2_coefs[:, i]) for i, f in enumerate(FEATURES)}
    most_stable = min(l2_stds, key=l2_stds.get)
    least_stable = max(l2_stds, key=l2_stds.get)

    zeroed_list = (
        ", ".join(
            f"{f} (C={c:.4f})"
            for f, c in sorted(zero_crossings.items(), key=lambda x: x[1])
        )
        or "none in tested range"
    )

    print(
        """
╔══════════════════════════════════════════════════════════════════════════════╗
║  REGULARIZATION PATH — INTERPRETATION                                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

The regularization path plots reveal how each feature's learned weight evolves
as regularization strength increases (C decreasing, left on the x-axis) versus
weakens (C increasing, right).  Under L2 (Ridge), all coefficients shrink
smoothly toward zero but never reach it exactly — the penalty proportionally
discourages large weights without eliminating any predictor entirely.
\"{most_stable}\" shows the flattest trajectory, indicating its contribution
is robust across the entire regularization spectrum, while \"{least_stable}\"
fluctuates most, suggesting it is sensitive to the regularization choice.
Under L1 (Lasso), the picture is sharper: the sparsity-inducing L1 penalty
drives some coefficients to exactly zero at sufficiently low C values.
Features zeroed out first (highest regularization): {zeroed_list}.
These are the weakest predictors — their signal can be reproduced by the
remaining features, so Lasso's geometry corners their weights at zero first.
Features that survive to very low C values (high regularization) are the
robust, truly informative predictors.  The key practical difference: L2
retains all features but shrinks them, making it preferable when every
feature carries some signal; L1 performs automatic feature selection and
produces sparser, more interpretable models — at the cost of discarding
potentially useful but correlated predictors entirely.
""".format(
            most_stable=most_stable,
            least_stable=least_stable,
            zeroed_list=zeroed_list,
        )
    )


if __name__ == "__main__":
    # ── Load & prepare data ───────────────────────────────────────────────
    df = load_data()
    df_cls = df[FEATURES + ["churned"]].dropna()
    X_train, X_test, y_train, y_test = split_data(df_cls, "churned")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)

    print(
        f"Training {2 * len(C_VALUES)} models "
        f"({len(C_VALUES)} C values × 2 penalties) …"
    )

    # ── Fit paths ─────────────────────────────────────────────────────────
    l1_coefs, l2_coefs = fit_regularization_paths(X_train_sc, y_train.to_numpy())

    # ── Report raw coefficient tables ────────────────────────────────────
    for name, coefs in [("L1", l1_coefs), ("L2", l2_coefs)]:
        df_coef = pd.DataFrame(coefs, columns=FEATURES, index=C_VALUES.round(5))
        df_coef.index.name = "C"
        print(f"\n── {name} coefficient matrix (rows=C, cols=features) ──")
        print(df_coef.to_string(float_format=lambda x: f"{x:+.4f}"))

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_regularization_paths(l1_coefs, l2_coefs)

    # ── Interpretation ────────────────────────────────────────────────────
    print_interpretation(l1_coefs, l2_coefs)
