# -*- coding: utf-8 -*-
"""
Usage examples for arrayOpt.AnalyticResidual.

Two examples:
  1. Single-frequency residual: a small PSO -> Adam chain, using `worker` to
     evaluate PSO particles across multiple processes.
  2. Broadband + budget: optimizing against a target mitigation curve over a
     range of frequencies, with a plot of the result vs. the targets, and
     notes on tuning `worker`/`threads_per_worker` for a cluster.

Run with ``python example_usage.py``. The `if __name__ == "__main__":` guard
is required for `worker > 1` (multiprocessing) to work correctly on Windows.
"""

import numpy as np
import matplotlib.pyplot as plt

import arrayOpt as AO


def example_single_frequency():
    """Small triangular array, single frequency, PSO(worker=2) -> Adam."""
    print("\n" + "=" * 60)
    print("Example 1: single-frequency residual, PSO(worker=2) -> Adam")
    print("=" * 60)

    N = 3               # seismometers
    freq = 10.0         # Hz
    SNR = 15.0
    p = 0.2             # P-wave fraction
    mirror = "mean"     # average residual over all mirrors

    ar = AO.AnalyticResidual(default_mode="volume", default_mirror=mirror,
                              e1=AO.e1_Tri, e2=AO.e2_Tri)

    chain = [
        ("PSO",  {"swarm_size": 100, "niter": 50}),
        ("Adam", {"max_steps": 500, "learning_rate": 1e-3}),
    ]

    # worker/threads_per_worker are optimize_chain's own arguments, NOT part of
    # a stage's options dict above (that dict only feeds PSO's own
    # hyperparameters — swarm_size, niter, c1, c2, w, k, p, ftol, ftol_iter).
    # optimize_chain forwards worker/threads_per_worker to whichever PSO/DE
    # stages are in the chain; Adam ignores them (nothing to parallelize).
    # worker=2: evaluate PSO particles across 2 processes. Only worth it once
    # swarm_size * niter is large enough to amortize each worker's own one-off
    # JIT compile — see optimize_PSO's docstring. On a multi-core desktop,
    # leaving threads_per_worker on its default (None) is fine; it auto-splits
    # os.cpu_count() across `worker`.
    final_res, final_pos = ar.optimize_chain(N, freq, SNR, p, chain, mirror=mirror, worker=2)

    print(f"  Final residual : {final_res:.6f}")
    print(f"  Final position : {np.array(final_pos).round(2)}")

    fig, ax = ar.new_state_plot_3D(mirrorcolor="blue")
    ar.plot_state_3D(ax, final_pos, N, color="k", marker="d")
    fig.savefig("example1_positions_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved example1_positions_3d.png")


def example_broadband_budget():
    """Broadband + depth-budget optimization, with a mitigation-curve plot."""
    print("\n" + "=" * 60)
    print("Example 2: broadband + budget, PSO(worker=4) -> Adam")
    print("=" * 60)

    N = 4
    train_freqs = np.array([3.0, 6.0, 10.0])          # frequencies optimized against
    SNR = 15.0
    p = 0.2
    mirror = "mean"
    # Target mitigation factor (1/residual) at each training frequency —
    # residual_limits is the residual equivalent of that target.
    target_mitigation = np.array([1.1, 1.1, 1.07])
    residual_limits = 1 / target_mitigation
    cost_limit = 1  # depth-budget units (see loss_function's docstring)

    ar = AO.AnalyticResidual(default_mode="volume", default_mirror=mirror,
                              e1=AO.e1_sym, e2=AO.e2_sym)

    chain = [
        ("PSO",  {"swarm_size": 200, "niter": 100}),
        ("Adam", {"max_steps": 1000, "learning_rate": 1e-3}),
    ]

    # worker/threads_per_worker again go to optimize_chain itself, not into a
    # stage's options dict (see example_single_frequency's comment). On a
    # cluster with a fixed core allocation, pass threads_per_worker explicitly
    # instead of relying on the os.cpu_count()-based auto default, which can be
    # wrong if your scheduler grants a subset of a node's cores via
    # cgroups/taskset (Python may still report the full node's core count).
    # E.g. for 4 allocated cores with worker=4: threads_per_worker=1.
    final_res, final_pos = ar.optimize_chain(
        N, train_freqs, SNR, p, chain, mirror=mirror,
        loss="broadband budget", cost_limit=cost_limit, residual_limits=residual_limits,
        worker=4, threads_per_worker=1,
    )

    print(f"  Final loss     : {final_res:.6f}")
    print(f"  Final position : {np.array(final_pos).round(2)}")

    # Evaluate (and plot) the resulting mitigation factor over a finer
    # frequency sweep than what was actually optimized against.
    plot_freqs = np.linspace(1, 10, 30)
    resids = [float(ar.residual(final_pos, N, f, SNR, p, mirror="max")) for f in plot_freqs]

    fig, ax = plt.subplots()
    ax.plot(plot_freqs, 1 / np.array(resids), label="achieved")
    ax.scatter(train_freqs, target_mitigation, marker="s", color="tab:green", label="target")
    ax.set_xlabel(r"Test frequency $f$ [Hz]")
    ax.set_ylabel(r"Mitigation factor $M$")
    ax.legend()
    ax.grid()
    fig.savefig("example2_mitigation_vs_frequency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved example2_mitigation_vs_frequency.png")


if __name__ == "__main__":
    example_single_frequency()
    example_broadband_budget()
