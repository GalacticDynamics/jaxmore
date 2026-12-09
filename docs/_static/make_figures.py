# /// script
# requires-python = ">=3.11"
# dependencies = ["jaxmore", "matplotlib"]
# ///
"""Draw the README and docs-landing figures from jaxmore itself.

Each figure is computed with the library, not drawn by hand: ``kepler`` solves
Kepler's equation with `bounded_while_loop` mapped by `vmap`, and takes its
derivative with `jax.grad`; ``padding`` is the mask that `shuffle_and_batch`
returns. Every figure is written twice, ``<name>-light.svg`` and
``<name>-dark.svg``, so a page can pick one with ``<picture>``. Run it from the
repository root, so ``jaxmore`` is the working tree::

    uv run --with-editable . docs/_static/make_figures.py
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from jaxmore import bounded_while_loop, vmap
from jaxmore.nn import shuffle_and_batch

OUT = Path(__file__).parent

# Colours from the logo; text and axes change with the page background.
BLUE, TEAL, PURPLE = "#5e97f6", "#26a69a", "#9c27b0"
THEMES = {
    "light": {"fg": "#3c4043", "faint": "#dce0df", "pad": "#9aa0a6"},
    "dark": {"fg": "#e8eaed", "faint": "#4a4d51", "pad": "#80868b"},
}


def style(theme: dict[str, str]) -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.facecolor": "none",
            "text.color": theme["fg"],
            "axes.labelcolor": theme["fg"],
            "axes.edgecolor": theme["fg"],
            "xtick.color": theme["fg"],
            "ytick.color": theme["fg"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "svg.fonttype": "none",
        }
    )


# --- Kepler's equation: E - e sin(E) = M, solved by Newton's method ----------


def residual(E, M, e):
    return E - e * jnp.sin(E) - M


def kepler(M, e, *, tol=1e-6, max_steps=30):
    def cond(E):
        return jnp.abs(residual(E, M, e)) > tol

    def body(E):
        return E - residual(E, M, e) / (1 - e * jnp.cos(E))

    return bounded_while_loop(cond, body, M + e * jnp.sin(M), max_steps=max_steps)


ECCENTRICITIES = (0.1, 0.5, 0.9)
M_GRID = jnp.linspace(0.05, 2 * jnp.pi - 0.05, 200)
dE_de = vmap(jax.grad(kepler, argnums=1), in_axes=(0, None))


def draw_kepler(theme: dict[str, str]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for e, colour in zip(ECCENTRICITIES, (BLUE, TEAL, PURPLE), strict=True):
        E = vmap(kepler, in_axes=(0, None))(M_GRID, e)
        ax1.plot(M_GRID, E, color=colour, lw=2.2, label=f"e = {e}")
        grad = dE_de(M_GRID, e)
        exact = jnp.sin(E) / (1 - e * jnp.cos(E))
        ax2.plot(M_GRID, grad, color=colour, lw=2.2)
        ax2.plot(M_GRID[::14], exact[::14], "o", color=theme["fg"], ms=3.2, zorder=3)
    ax1.set(xlabel="mean anomaly M", ylabel="eccentric anomaly E", title="vmap(kepler)")
    ax2.set(
        xlabel="mean anomaly M", ylabel="dE / de", title="jax.grad through the loop"
    )
    ax2.plot([], [], "o", color=theme["fg"], ms=3.2, label="closed form")
    for ax in (ax1, ax2):
        ax.set_xlim(0, 2 * np.pi)
        ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "π", "2π"])
        ax.legend(frameon=False, loc="upper left" if ax is ax1 else "upper right")
        ax.title.set_fontfamily("monospace")
        ax.title.set_fontsize(11)
    return fig


# --- Padding: 100 samples in batches of 16 -------------------------------------


def draw_padding(theme: dict[str, str]):
    key = jr.key(0)
    mask = jnp.ones(100, dtype=bool)
    batch_mask, _ = shuffle_and_batch(mask, jnp.arange(100.0), key=key, batch_size=16)
    batch_mask = np.asarray(batch_mask)
    n_batches, size = batch_mask.shape

    fig, ax = plt.subplots(figsize=(9, 3.3), constrained_layout=True)
    for i in range(n_batches):
        for j in range(size):
            real = batch_mask[i, j]
            ax.add_patch(
                plt.Rectangle(
                    (j, n_batches - 1 - i),
                    0.84,
                    0.72,
                    facecolor=BLUE if real else "none",
                    edgecolor="none" if real else theme["pad"],
                    hatch=None if real else "////",
                    lw=0.8,
                )
            )
    ax.set(xlim=(-0.2, size), ylim=(-0.2, n_batches), aspect="equal")
    ax.set_yticks(
        [n_batches - 1 - i + 0.36 for i in range(n_batches)], range(n_batches)
    )
    ax.set_xticks([])
    ax.set_ylabel("batch")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    n_pad = int((~batch_mask).sum())
    ax.set_title(
        f"shuffle_and_batch: 100 samples in batches of 16 "
        f"→ {n_batches} × {size} slots, {n_pad} padded",
        fontfamily="monospace",
        fontsize=10.5,
        loc="left",
    )
    ax.plot([], [], "s", color=BLUE, label="real sample (mask True)")
    ax.plot([], [], "s", mfc="none", color=theme["pad"], label="padding (mask False)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    return fig


for name, draw in {"kepler": draw_kepler, "padding": draw_padding}.items():
    for mode, theme in THEMES.items():
        style(theme)
        fig = draw(theme)
        path = OUT / f"{name}-{mode}.svg"
        fig.savefig(path, format="svg")
        plt.close(fig)
        print(path)
