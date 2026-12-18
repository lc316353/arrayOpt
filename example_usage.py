# -*- coding: utf-8 -*-
"""
Usage examples for arrayOpt.AnalyticResidual.

Six examples:
  1. Single-frequency residual: a small PSO -> Adam chain, using `worker` to
     evaluate PSO particles across multiple processes.
  2. Broadband + budget: optimizing against a target mitigation curve over a
     range of frequencies, with a plot of the result vs. the targets, and
     notes on tuning `worker`/`threads_per_worker` for a cluster.
  3. Custom loss term: adding your own term to loss_function() via the
     `extra_loss_fn` hook, without touching arrayOpt.py.
  4. Full override: replacing loss_function() entirely by subclassing
     AnalyticResidual, for when a bolt-on term (example 3) isn't enough.
  5. Breadth tour: a non-default mode, geometry reconfigured after
     construction, a 3-stage DE->PSO->Adam chain with explicit hyperparameters
     per stage, combine_in=False, and custom 3D-plot styling — everything
     examples 1-4 didn't already touch on, kept terse; see each method's own
     docstring in arrayOpt.py for the full set of what's tunable.
  6. Mode comparison: the same problem optimized under several different
     `default_mode` coordinate parameterizations, with a bar chart of the
     achieved residual per mode — every mode shares the same
     optimize_chain()/residual() API, so this is just a loop over the
     `default_mode` string.

Run with ``python example_usage.py``. The `if __name__ == "__main__":` guard
is required for `worker > 1` (multiprocessing) to work correctly on Windows;
it's also required for extra_loss_fn to work with worker > 1 (example 3),
since it's sent to worker processes the same way loss_function itself is.
"""

import numpy as np
import jax
import jax.numpy as jnp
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


# ─────────────────────────────────────────────────────────────────────────────
# Example 3: adding a custom term via extra_loss_fn
# ─────────────────────────────────────────────────────────────────────────────

# Defined at module level (not as a local closure/lambda) for two reasons: (1)
# reusing the same function object across calls hits the JIT-compiled cache
# normally, since extra_loss_fn is a *static* argument of loss_function like
# `mirror`/`loss` -- a fresh closure built inside a loop would force a
# recompile every time; (2) it needs to be picklable to be usable with
# optimize_PSO/optimize_DE's `worker > 1` (it's sent to worker processes the
# same way loss_function itself is), and local closures aren't picklable.
#
# Signature contract: `self`/`state` are always passed positionally; every
# other piece of loss_function's context (N, freq, SNR, p, mirror, combine_in,
# residual_limits, cost_limit, loss) is passed *by keyword*, so you only need
# to name the ones you actually use -- **kwargs swallows the rest. Here we
# only use `state`/`N`, ignoring freq/SNR/p/mirror/combine_in/etc. entirely.
def min_spacing_penalty(self, state, N=None, **kwargs):
    """Discourage seismometers from clustering closer than MIN_SPACING apart.

    Has full access to the class like any other method here: uses
    self.state_to_coordinates(...) (inherited) to turn the raw state into
    positions, same as residual() does internally.
    """
    MIN_SPACING = 20.0  # meters
    x, y, z, Nloc = self.state_to_coordinates(state, N)
    pos = jnp.stack([x, y, z], axis=1)  # (Nloc, 3)
    dist = jnp.sqrt(jnp.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1) + 1e-12)
    too_close = jax.nn.relu(MIN_SPACING - dist)  # 0 when far enough apart, >0 when too close
    # Every off-diagonal pair is counted twice (i,j) and (j,i); the diagonal
    # (self-distance 0) is always "too close" but excluded via jnp.triu(k=1).
    return jnp.sum(jnp.triu(too_close, k=1) ** 2)


def example_custom_loss_term():
    """Same single-frequency setup as example 1, with a spacing penalty added."""
    print("\n" + "=" * 60)
    print("Example 3: custom loss term via extra_loss_fn (minimum seismometer spacing)")
    print("=" * 60)

    N = 3
    freq = 10.0
    SNR = 15.0
    p = 0.2
    mirror = "mean"

    ar = AO.AnalyticResidual(default_mode="volume", default_mirror=mirror,
                              e1=AO.e1_Tri, e2=AO.e2_Tri)

    chain = [
        ("PSO",  {"swarm_size": 100, "niter": 50}),
        ("Adam", {"max_steps": 500, "learning_rate": 1e-3}),
    ]
    final_res, final_pos = ar.optimize_chain(
        N, freq, SNR, p, chain, mirror=mirror, extra_loss_fn=min_spacing_penalty,
    )

    # final_res includes the spacing penalty; residual() does not, so re-check
    # the "real" physical residual separately to see what was actually achieved.
    actual_residual = float(ar.residual(final_pos, N, freq, SNR, p, mirror=mirror))
    print(f"  Final loss (incl. spacing penalty) : {final_res:.6f}")
    print(f"  Actual residual                    : {actual_residual:.6f}")
    print(f"  Final position                     : {np.array(final_pos).round(2)}")


# ─────────────────────────────────────────────────────────────────────────────
# Example 4: replacing loss_function() entirely via subclassing
# ─────────────────────────────────────────────────────────────────────────────

class WeightedResidualArray(AO.AnalyticResidual):
    """Subclass that overrides loss_function() completely instead of adding to it.

    optimize_PSO/optimize_DE/optimize_Adam all call self.loss_function(...) via
    ordinary Python method dispatch, so overriding it here is picked up
    automatically on instances of this subclass -- nothing else needs to
    change. Full access to everything inherited from AnalyticResidual (methods
    like self.residual()/self.state_to_coordinates(), attributes like self.e1),
    since it's still the same `self`.

    This example ignores the built-in mirror/loss-type machinery entirely and
    minimizes its own weighted blend of the mean and worst-case residual
    instead -- something extra_loss_fn alone couldn't do, since it only adds
    to the existing objective rather than replacing it.
    """

    def loss_function(self, state, N, freq, SNR, p, mirror="all", combine_in=True,
                       residual_limits=None, cost_limit=None, loss="residual", extra_loss_fn=None):
        mean_r = self.residual(state, N, freq, SNR, p, mirror="mean", combine_in=combine_in)
        max_r = self.residual(state, N, freq, SNR, p, mirror="max", combine_in=combine_in)
        return 0.7 * mean_r + 0.3 * max_r


def example_full_override():
    """Same single-frequency setup as example 1, minimizing a custom blend instead."""
    print("\n" + "=" * 60)
    print("Example 4: full override via subclassing (0.7*mean + 0.3*max residual)")
    print("=" * 60)

    N = 3
    freq = 10.0
    SNR = 15.0
    p = 0.2

    ar = WeightedResidualArray(default_mode="volume", e1=AO.e1_Tri, e2=AO.e2_Tri)

    chain = [
        ("PSO",  {"swarm_size": 100, "niter": 50}),
        ("Adam", {"max_steps": 500, "learning_rate": 1e-3}),
    ]
    final_res, final_pos = ar.optimize_chain(N, freq, SNR, p, chain)

    mean_r = float(ar.residual(final_pos, N, freq, SNR, p, mirror="mean"))
    max_r = float(ar.residual(final_pos, N, freq, SNR, p, mirror="max"))
    print(f"  Final weighted loss : {final_res:.6f}")
    print(f"  mean residual={mean_r:.6f}  max residual={max_r:.6f}")
    print(f"  Final position      : {np.array(final_pos).round(2)}")


# ─────────────────────────────────────────────────────────────────────────────
# Example 5: breadth tour -- mode, geometry, optimizer options, plot styling
# ─────────────────────────────────────────────────────────────────────────────

def example_breadth_tour():
    """A wider (but still terse) tour of what's tunable, not covered above."""
    print("\n" + "=" * 60)
    print("Example 5: mode, geometry, optimizer options, and plot styling")
    print("=" * 60)

    N = 2            # boreholes
    X = 2             # seismometers per borehole ("volume multipleX" mode)
    freq = 8.0
    SNR = 20.0
    p = 0.25
    mirror = "max"    # worst-case mirror, instead of examples 1-4's "mean"

    ar = AO.AnalyticResidual(default_mode=f"volume multiple{X}", default_mirror=mirror,
                              e1=AO.e1_L, e2=AO.e2_L)
    # Geometry can be redefined after construction, but only *before* the
    # instance is first used in a residual()/loss_function() call — mutating
    # it afterwards is refused by design (see
    # AnalyticResidual._jit_cache_key()'s docstring: it would otherwise
    # silently corrupt the JIT cache instead of raising).
    ar.defineGeometry(c_p=5500, c_s=3200, volume_extent_z=[-400, 100])

    chain = [
        # DE: hand-picked mutation/recombination instead of the defaults.
        ("DE",   {"popsize": 20, "niter": 50, "mutation": (0.3, 1.2), "recombination": 0.6}),
        # PSO refinement: hand-picked swarm hyperparameters.
        ("PSO",  {"swarm_size": 80, "niter": 30, "c1": 1.8, "c2": 1.2, "w": 0.4, "k": 10}),
        ("Adam", {"max_steps": 300, "learning_rate": 5e-4, "tolerance_steps": 50}),
    ]
    final_res, final_pos = ar.optimize_chain(
        N, freq, SNR, p, chain, mirror=mirror, combine_in=False,
    )
    print(f"  Final residual : {final_res:.6f}")
    print(f"  Final position : {np.array(final_pos).round(2)}")

    # Plot styling: every keyword below has a default; shown here to
    # demonstrate they exist and can be overridden.
    fig, ax = ar.new_state_plot_3D(mirrormarker="^", mirrorcolor="tab:red",
                                    mirrormarkersize=60, tunnelformat=":k")
    ar.plot_state_3D(ax, final_pos, N, marker="o", color="tab:blue", markersize=40)
    fig.savefig("example5_breadth_tour.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved example5_breadth_tour.png")


# ─────────────────────────────────────────────────────────────────────────────
# Example 6: comparing coordinate modes against each other
# ─────────────────────────────────────────────────────────────────────────────

def example_mode_comparison():
    """Run the same problem under a few different `default_mode` settings.

    residual()/optimize_chain() have the exact same signature regardless of
    mode, so comparing modes is just re-constructing AnalyticResidual with a
    different default_mode and re-running the same chain. Only a handful of
    modes are compared here to keep this quick; AnalyticResidual's own
    docstring lists all of them ("sphere", "cylinder", "2cylinder",
    "2cylindervolume", "volume forcesym", "volume forcesym mirror",
    "volume multipleX", in addition to "volume").
    """
    print("\n" + "=" * 60)
    print("Example 6: comparing coordinate modes")
    print("=" * 60)

    N = 4
    freq = 8.0
    SNR = 15.0
    p = 0.2
    mirror = "mean"
    modes = ["volume", "sphere", "cylinder", "2cylinder"]

    # Small budget per mode since this repeats the whole chain 4x -- enough to
    # compare modes against each other, not to fully converge any of them.
    chain = [
        ("PSO",  {"swarm_size": 50, "niter": 25}),
        ("Adam", {"max_steps": 200, "learning_rate": 1e-3}),
    ]

    residuals = {}
    for mode in modes:
        ar = AO.AnalyticResidual(default_mode=mode, default_mirror=mirror,
                                  e1=AO.e1_Tri, e2=AO.e2_Tri)
        final_res, _ = ar.optimize_chain(N, freq, SNR, p, chain, mirror=mirror)
        residuals[mode] = final_res
        print(f"  {mode:10s}: residual = {final_res:.4f}")

    fig, ax = plt.subplots()
    ax.bar(residuals.keys(), residuals.values(), color="tab:blue")
    ax.set_ylabel("Residual (lower is better)")
    ax.set_title(f"Mode comparison (N={N}, freq={freq} Hz)")
    fig.savefig("example6_mode_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved example6_mode_comparison.png")


if __name__ == "__main__":
    example_single_frequency()
    example_broadband_budget()
    example_custom_loss_term()
    example_full_override()
    example_breadth_tour()
    example_mode_comparison()
