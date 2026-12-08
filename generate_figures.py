#!/usr/bin/env python3
"""Generate the two publication-grade vector PDF figures for the preprint:
  'Heat-Kernel Structure of the Volume-Free Hodge Supertrace: Degenerate
   Quadratic Form Factors, Vanishing On-Shell W^3, and Bel--Robinson a_4'

Every plotted curve is evaluated directly from its exact analytical expression
or high-accuracy numerical quadrature (zero synthetic or placeholder data).

Figures written into ``papers/bel_robinson_hodge_gravity_letter/``:
  1. fig1_ppn_and_w4_positivity.pdf
  2. fig2_taub_bolt_and_a345.pdf
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import special


OUT_DIR = Path(__file__).resolve().parent

PALETTE = {
    "navy": "#1B3A5C",
    "teal": "#0E7C7B",
    "crimson": "#C0392B",
    "amber": "#D4820A",
    "purple": "#6B4C9A",
    "slate": "#4A5568",
    "light_gray": "#CBD5E0",
    "mint": "#D1FAE5",
    "rose": "#FEE2E2",
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.0,
        "axes.labelsize": 8.1,
        "axes.titlesize": 8.4,
        "legend.fontsize": 6.1,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    })


def bv_P_exp(xi: np.ndarray) -> np.ndarray:
    """Exact Barvinsky-Vilkovisky inverse propagator P_exp(xi) via 64-pt Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    alpha = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    u = alpha * (1.0 - alpha)
    z = np.asarray(xi, dtype=np.float64)[..., None] * u
    return np.sum((1.0 + 2.0 * z) * np.exp(-z) * w, axis=-1)


def bv_P_fc(xi: np.ndarray, c: float) -> np.ndarray:
    """Exact inverse propagator P_{f_c}(xi) for f_c(u) = (1 - c u^2) exp(-u^2)."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    alpha = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    u = alpha * (1.0 - alpha)
    z = np.asarray(xi, dtype=np.float64)[..., None] * u
    f1 = 0.5 * math.sqrt(math.pi) * (1.0 - 0.5 * c)
    exp_mz2 = np.exp(-(z * z))
    tail = f1 * special.erfc(z) - 0.5 * c * z * exp_mz2
    g_val = tail + 2.0 * z * (1.0 - c * z * z) * exp_mz2
    return np.sum(g_val * w, axis=-1) / f1


def make_fig1() -> None:
    fig = plt.figure(figsize=(7.65, 2.52))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.04, 1.0], wspace=0.45)

    # ------------------------------------------------------------------
    # Panel (a): Linearized static ratio gamma_PPN(k) across D and ops
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    u = np.linspace(0.0, 3.0, 300)
    xi = u * u
    gam_dirac = (xi + 6.0) / (3.0 * (xi + 2.0))
    gam_bianconi = (5.0 * xi + 6.0) / (3.0 * (5.0 * xi + 2.0))

    ax1.axhline(1.0, color=PALETTE["navy"], lw=2.0, label=r"$D{=}4$ Hodge ($\equiv 1$)")
    ax1.axhline(0.5, color=PALETTE["teal"], lw=1.2, ls="--", label=r"$D{=}5$ Hodge ($\equiv 1/2$)")
    ax1.axhline(1.0 / 3.0, color=PALETTE["amber"], lw=1.1, ls=":", label=r"$D{=}6$ Hodge ($\equiv 1/3$)")
    ax1.plot(u, gam_dirac, color=PALETTE["purple"], lw=1.35, ls="-.", label=r"$D{=}4$ Spin-Dirac")
    ax1.plot(u, gam_bianconi, color=PALETTE["crimson"], lw=1.45, label=r"Bianconi $\ln(1{-}\tau\mathcal{R})$")

    u_tach = math.sqrt(6.0 / 5.0)
    ax1.axvline(u_tach, color=PALETTE["crimson"], lw=0.85, ls=":", alpha=0.8)
    ax1.annotate(
        "UV tachyon\n" + r"$\sqrt{6/5}$",
        xy=(u_tach - 0.02, 0.42), xytext=(0.44, 0.42),
        fontsize=5.6, color=PALETTE["crimson"], va="center", ha="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.7),
    )
    ax1.set_xlim(0.0, 3.0)
    ax1.set_ylim(0.25, 1.15)
    ax1.set_yticks([1.0 / 3.0, 0.5, 0.75, 1.0])
    ax1.set_yticklabels([r"$1/3$", r"$1/2$", r"$3/4$", r"$1$"])
    ax1.set_xlabel(r"UV momentum $k\sqrt{\tau}$")
    ax1.set_ylabel(r"$\gamma_{\mathrm{PPN}}(k)$")
    ax1.set_title(r"(a) Linearized static ratio $\gamma_{\mathrm{PPN}}(k)$", pad=5)
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=PALETTE["light_gray"],
               fontsize=5.5, handlelength=1.35, labelspacing=0.20)

    # ------------------------------------------------------------------
    # Panel (b): Real-axis propagator P_f(xi) for exp, Gauss, and f_c
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    xi_grid = np.linspace(-5.0, 12.0, 340)
    p_exp = bv_P_exp(xi_grid)
    p_g0 = bv_P_fc(xi_grid, 0.0)
    p_g75 = bv_P_fc(xi_grid, 0.75)
    p_g100 = bv_P_fc(xi_grid, 1.00)

    ax2.axhspan(-1.2, 0.0, color=PALETTE["rose"], alpha=0.45)
    ax2.axhline(0.0, color=PALETTE["slate"], lw=0.75, ls="--")
    ax2.axvline(0.0, color=PALETTE["slate"], lw=0.65, ls=":", alpha=0.7)

    ax2.plot(xi_grid, p_exp, color=PALETTE["crimson"], lw=1.35, ls="--", label=r"$e^{-\lambda}$ (pole $\xi_*=-2.76$)")
    ax2.plot(xi_grid, p_g0, color=PALETTE["navy"], lw=1.75, label=r"Gauss $e^{-\lambda^2}$ ($c{=}0$)")
    ax2.plot(xi_grid, p_g75, color=PALETTE["teal"], lw=1.45, label=r"$f_{0.75}$ ($c{<}0.816$)")
    ax2.plot(xi_grid, p_g100, color=PALETTE["amber"], lw=1.2, ls="-.", label=r"$f_{1.00}$ (spacelike zero)")
    ax2.scatter([-2.76342], [0.0], marker="*", s=65, color=PALETTE["crimson"], zorder=6)

    ax2.text(3.8, -0.82, "real-axis pole / tachyon", fontsize=5.8, color=PALETTE["crimson"],
             style="italic", ha="center")
    ax2.set_xlim(-5.0, 12.0)
    ax2.set_ylim(-1.12, 2.48)
    ax2.set_xlabel(r"Dimensionless $\xi = \tau p^2$")
    ax2.set_ylabel(r"Inverse propagator $\mathcal{P}_f(\xi)$")
    ax2.set_title(r"(b) Real-axis behavior of $\mathcal{P}_f(\xi)$", pad=5)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=PALETTE["light_gray"],
               fontsize=5.5, handlelength=1.35, labelspacing=0.20)

    # ------------------------------------------------------------------
    # Panel (c): Low-energy W^4 positivity-allowed region (alpha_1, alpha_2)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.fill_between([0.0, 2.45], [0.0, 0.0], [2.45, 2.45], color=PALETTE["mint"], alpha=0.55)
    ax3.axhline(0.0, color=PALETTE["slate"], lw=0.75)
    ax3.axvline(0.0, color=PALETTE["slate"], lw=0.75)

    diag = np.linspace(-1.40, 2.30, 100)
    ax3.plot(diag, diag, color=PALETTE["slate"], lw=0.95, ls="--", label=r"$\mathcal{M}(++++) = 0$")
    xr = np.linspace(0.0, 2.40, 50)
    ax3.plot(xr, xr / 11.0, color=PALETTE["slate"], lw=0.9, ls=":", alpha=0.65)
    ax3.text(1.18, 0.25, r"scalar $11{:}1$", fontsize=5.5, color=PALETTE["slate"])

    c_max = 0.816484
    ax3.plot([1.0, 1.0 + c_max], [1.0, 1.0 + c_max], color=PALETTE["teal"], lw=3.2, solid_capstyle="round",
             zorder=4, label=r"$f_c$, $c \in [0, 0.8165)$")
    ax3.scatter([-0.5], [-0.5], s=40, color=PALETTE["crimson"], edgecolor="white", lw=0.5, zorder=6)
    ax3.scatter([-1.0], [-1.0], s=40, marker="s", color=PALETTE["amber"], edgecolor="white", lw=0.5, zorder=6)
    ax3.scatter([1.0], [1.0], s=48, marker="D", color=PALETTE["navy"], edgecolor="white", lw=0.6, zorder=6)

    ax3.annotate(r"Exp ($M_4{=}+1$)", xy=(-0.5, -0.5), xytext=(-1.38, 0.24),
                 fontsize=5.6, color=PALETTE["crimson"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.7))
    ax3.annotate(r"Grassm. $\mathrm{KD}{+}16$", xy=(-1.0, -1.0), xytext=(-0.58, -1.26),
                 fontsize=5.5, color=PALETTE["amber"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.7))
    ax3.annotate("Gauss\n" + r"($M_4{=}-2$)", xy=(0.94, 1.04), xytext=(0.30, 1.36),
                 fontsize=5.5, color=PALETTE["navy"], ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.7))
    ax3.text(1.74, 0.64, "Positivity-\nallowed\nquadrant", fontsize=5.6, color=PALETTE["teal"],
             ha="center", weight="bold")

    ax3.set_xlim(-1.45, 2.38)
    ax3.set_ylim(-1.45, 2.38)
    ax3.set_xticks([-1, 0, 1, 2])
    ax3.set_yticks([-1, 0, 1, 2])
    ax3.set_xlabel(r"$\tilde{\alpha}_1$ [$\tau^2 / (32256\pi^2)$]")
    ax3.set_ylabel(r"$\tilde{\alpha}_2$ [$\tau^2 / (32256\pi^2)$]")
    ax3.set_title(r"(c) Quartic Weyl sign rule", pad=5)
    ax3.grid(True)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=PALETTE["light_gray"],
               fontsize=5.3, handlelength=1.25, labelspacing=0.18)

    out = OUT_DIR / "fig1_ppn_and_w4_positivity.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out.name}")


def make_fig2() -> None:
    fig = plt.figure(figsize=(7.25, 2.55))
    gs = GridSpec(1, 2, width_ratios=[1.06, 1.0], wspace=0.34)

    # ------------------------------------------------------------------
    # Panel (a): Non-self-dual Page Taub-Bolt Weyl profiles & crossover
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    r = np.linspace(2.0, 6.0, 300)
    wp2 = 24.0 * (2.25 ** 2) / ((r + 1.0) ** 6)
    wm2 = 24.0 * (0.25 ** 2) / ((r - 1.0) ** 6)
    br = (wp2 * wm2) / 1008.0

    ax1.semilogy(r, wp2, color=PALETTE["navy"], lw=1.7, label=r"$|W_+^E(r)|^2$")
    ax1.semilogy(r, wm2, color=PALETTE["crimson"], lw=1.55, ls="--", label=r"$|W_-^E(r)|^2$")
    ax1.semilogy(r, br, color=PALETTE["teal"], lw=1.55, ls="-.", label=r"$\frac{1}{1008}|W_+^E|^2|W_-^E|^2$")

    r_cross = (3.0 ** (2.0 / 3.0) + 1.0) / (3.0 ** (2.0 / 3.0) - 1.0)
    w_cross = 24.0 * (2.25 ** 2) / ((r_cross + 1.0) ** 6)
    ax1.scatter([r_cross], [w_cross], s=32, color=PALETTE["amber"], edgecolor=PALETTE["navy"], lw=0.6, zorder=6)
    ax1.annotate(
        r"$|W_+|{=}|W_-|$" + "\n" + rf"($r \approx {r_cross:.2f}N$)",
        xy=(r_cross, w_cross * 1.15), xytext=(2.62, 1.10),
        fontsize=6.0, color=PALETTE["slate"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=0.75),
    )
    ax1.text(
        3.62, 1.2e-5,
        r"$\int\mathcal{C}_- / \int\mathcal{C}_+ = 0.4824$" + "\n" + r"Non-circular $O(y^8)$ RNC check",
        fontsize=5.7, color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["light_gray"], alpha=0.96),
    )

    ax1.set_xlim(2.0, 6.0)
    ax1.set_ylim(2e-9, 14.0)
    ax1.set_xlabel("Page Taub\u2013Bolt radius $r / N$")
    ax1.set_ylabel(r"Curvature density ($N = 1$)")
    ax1.set_title("(a) Non-self-dual Page Taub\u2013Bolt profiles", pad=5)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95,
               edgecolor=PALETTE["light_gray"], fontsize=6.0, handlelength=1.4, labelspacing=0.20)

    # ------------------------------------------------------------------
    # Panel (b): Exact a_3, a_4, a_5 ratio a_k(Delta_1) / (4 a_k(Delta_0))
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    I_Cp = -103217.0 / 1920.0 + 25515.0 * math.log(3.0) / 512.0
    I_Cm = 106033.0 / 1920.0 - 25515.0 * math.log(3.0) / 512.0
    tb_p0 = (11.0 / 302400.0) * I_Cp - (1.0 / 302400.0) * I_Cm
    tb_p1 = (17.0 / 43200.0) * I_Cp - (79.0 / 302400.0) * I_Cm
    tb_ratio_a4 = tb_p1 / (4.0 * tb_p0)

    x_pos = np.array([0.0, 1.0, 2.0])
    w_bar = 0.24
    eh_vals = [1.0, 1.0, 1.0]
    sw_vals = [1.0, 119.0 / 44.0, 1657.0 / 898.0]
    tb_x = np.array([0.0, 1.0])
    tb_vals = [1.0, tb_ratio_a4]

    ax2.axhline(1.0, color=PALETTE["slate"], lw=0.95, ls="--")
    ax2.bar(x_pos - w_bar, eh_vals, width=w_bar, color=PALETTE["teal"], edgecolor="white", lw=0.5,
            label="Eguchi\u2013Hanson ($W_+{=}0$)")
    ax2.bar(tb_x, tb_vals, width=w_bar, color=PALETTE["amber"], edgecolor="white", lw=0.5,
            label="Page Taub\u2013Bolt (non-SD)")
    ax2.bar(x_pos + w_bar, sw_vals, width=w_bar, color=PALETTE["navy"], edgecolor="white", lw=0.5,
            label=r"Schwarzschild ($|W_+|{=}|W_-|$)")

    ax2.annotate(r"Removed by $M_5{=}0$" + "\n" + r"for even $f$",
                 xy=(2.0 + w_bar, 1657.0 / 898.0), xytext=(1.94, 2.46),
                 ha="center", fontsize=5.8, color=PALETTE["crimson"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.75))
    ax2.text(0.0, 1.13, r"$a_3^{\mathrm{int}} = 0$", ha="center", fontsize=6.1, color=PALETTE["slate"], weight="bold")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([r"$a_3$ ($6\partial$)", r"$a_4$ ($8\partial$)", r"$a_5$ ($10\partial$)"])
    ax2.set_ylim(0.0, 3.85)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylabel(r"$a_k^{\mathrm{int}}(\Delta_1) \,/\, [4\,a_k^{\mathrm{int}}(\Delta_0)]$")
    ax2.set_title(r"(b) Ricci-flat $a_3, a_4, a_5$ ratios", pad=5)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=PALETTE["light_gray"],
               fontsize=5.8, handlelength=1.2, labelspacing=0.20)

    out = OUT_DIR / "fig2_taub_bolt_and_a345.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out.name}")


def main() -> None:
    configure_style()
    make_fig1()
    make_fig2()


if __name__ == "__main__":
    main()
