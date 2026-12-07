"""Generate a clean system architecture diagram PNG for reports/figures/architecture.png."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.patches as patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw_architecture(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    boxes = [
        (
            0.4,
            3.3,
            2.2,
            1.3,
            "1. Data & Features\nKaggle CSV / Fallback\nTF-IDF + OHE + Scaler",
            "#E3F2FD",
            "#1565C0",
        ),
        (
            3.3,
            3.3,
            2.3,
            1.3,
            "2. Training Pipeline\nPyTorch MLP + Hydra\nSeeded + cProfile",
            "#E8F5E9",
            "#2E7D32",
        ),
        (
            6.4,
            3.3,
            2.2,
            1.3,
            "3. Model Artifacts\nmodel.pt + joblib\nreference.csv",
            "#FFF3E0",
            "#EF6C00",
        ),
        (
            9.3,
            3.3,
            2.3,
            1.3,
            "4. FastAPI Service\n/predict, /health\nDocker + Cloud Build",
            "#F3E5F5",
            "#6A1B9A",
        ),
        (
            3.3,
            0.8,
            2.3,
            1.3,
            "5. CI/CD & Quality\nGitHub Actions\nRuff + Pytest + Pre-commit",
            "#ECEFF1",
            "#37474F",
        ),
        (
            9.3,
            0.8,
            2.3,
            1.3,
            "6. Monitoring & Drift\nPrometheus /metrics\nEvidently Drift Report",
            "#FFEBEE",
            "#C62828",
        ),
    ]

    for x, y, w, h, label, facecolor, edgecolor in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#111111",
        )

    arrows = [
        ((2.72, 3.95), (3.18, 3.95)),
        ((5.72, 3.95), (6.28, 3.95)),
        ((8.72, 3.95), (9.18, 3.95)),
        ((10.45, 3.18), (10.45, 2.22)),
        ((5.72, 1.45), (9.18, 1.45)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", lw=2, color="#455A64"),
        )

    ax.text(
        6.0,
        5.1,
        "Fake Job Posting Detection System — End-to-End MLOps Architecture",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0D47A1",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture(Path("reports/figures/architecture.png"))
