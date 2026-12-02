"""
Sparse-aware numeric solver for continuous-time Markov chains.

Operates directly on MarkovModel (powder.markov). All linear-algebra
calls use scipy.sparse so the solver scales to the tens-of-thousands
of states produced by the higher-quality builders, and the code path
is straightforward to port to GPU sparse kernels later.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as splinalg

from .markov import MarkovModel

_logger = logging.getLogger(__name__)

# Default residual threshold above which `steady_state` logs a warning.
# The sparse LU used by scipy is usually accurate to ~1e-12 for well-
# conditioned generators; 1e-8 leaves a generous margin for ill-conditioned
# chains (e.g. very stiff failure/recovery rate ratios) while still flagging
# genuine numerical breakdowns.
DEFAULT_RESIDUAL_THRESHOLD = 1e-8
SOLVER_BACKEND_ENV = "POWDER_MARKOV_SOLVER"
CUPY_GMRES_RTOL_ENV = "POWDER_MARKOV_CUPY_GMRES_RTOL"
CUPY_GMRES_ATOL_ENV = "POWDER_MARKOV_CUPY_GMRES_ATOL"
CUPY_GMRES_RESTART_ENV = "POWDER_MARKOV_CUPY_GMRES_RESTART"
CUPY_GMRES_MAXITER_ENV = "POWDER_MARKOV_CUPY_GMRES_MAXITER"
CUDSS_MULTITHREADING_LIB_ENV = "POWDER_MARKOV_CUDSS_MULTITHREADING_LIB"
SparseSolverBackend = Literal["scipy", "cupy", "cudss", "pardiso", "auto"]
ResolvedSparseSolverBackend = Literal["scipy", "cupy", "cudss", "pardiso"]


class SparseSolverUnavailable(RuntimeError):
    """Raised when a requested sparse solver backend is unavailable."""


def _validate_solver_backend(value: str) -> SparseSolverBackend:
    if value not in {"scipy", "cupy", "cudss", "pardiso", "auto"}:
        raise ValueError(
            f"Invalid sparse solver backend {value!r}; "
            "expected 'scipy', 'cupy', 'cudss', 'pardiso', or 'auto'"
        )
    return value  # type: ignore[return-value]


def _requested_solver_backend(backend: SparseSolverBackend) -> SparseSolverBackend:
    backend = _validate_solver_backend(backend)
    if backend != "auto":
        return backend

    env_backend = os.environ.get(SOLVER_BACKEND_ENV)
    if env_backend:
        return _validate_solver_backend(env_backend.strip().lower())
    return backend


def _load_cupy_sparse_modules():
    try:
        import cupy as cp
        from cupyx.scipy import sparse as cpsparse
        from cupyx.scipy.sparse import linalg as cpsplinalg
    except Exception as exc:  # pragma: no cover - depends on optional CUDA install
        raise SparseSolverUnavailable("CuPy sparse solver backend is not installed") from exc

    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise SparseSolverUnavailable("CuPy sparse solver backend found no CUDA devices")
    except SparseSolverUnavailable:
        raise
    except Exception as exc:  # pragma: no cover - depends on local CUDA driver state
        raise SparseSolverUnavailable("CuPy sparse solver backend cannot access CUDA") from exc

    return cp, cpsparse, cpsplinalg


def _load_pardiso_spsolve():
    try:
        from pypardiso import spsolve
    except Exception as exc:  # pragma: no cover - depends on optional MKL install
        raise SparseSolverUnavailable(
            "Pardiso sparse solver backend is not installed"
        ) from exc
    return spsolve


def _load_cudss_direct_solver():
    try:
        import nvmath
    except Exception as exc:  # pragma: no cover - depends on optional CUDA install
        raise SparseSolverUnavailable(
            "cuDSS sparse solver backend is not installed"
        ) from exc

    try:
        return nvmath, nvmath.sparse.advanced.direct_solver
    except AttributeError as exc:  # pragma: no cover - depends on nvmath version
        raise SparseSolverUnavailable(
            "cuDSS direct solver API is not available in this nvmath installation"
        ) from exc


def resolve_sparse_solver_backend(
    backend: SparseSolverBackend = "auto",
) -> ResolvedSparseSolverBackend:
    """Return the concrete sparse solver backend selected for this process."""
    requested = _requested_solver_backend(backend)
    if requested == "scipy":
        return "scipy"
    if requested == "cupy":
        _load_cupy_sparse_modules()
        return "cupy"
    if requested == "cudss":
        _load_cudss_direct_solver()
        return "cudss"
    if requested == "pardiso":
        _load_pardiso_spsolve()
        return "pardiso"

    try:
        _load_cupy_sparse_modules()
    except SparseSolverUnavailable:
        return "scipy"
    return "cupy"


def _float_from_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float; got {value!r}") from exc


def _optional_int_from_env(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer; got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive; got {parsed}")
    return parsed


def _cupy_gmres_solve(
    A: sparse.spmatrix,
    b: np.ndarray,
) -> np.ndarray:
    cp, cpsparse, cpsplinalg = _load_cupy_sparse_modules()
    A_gpu = cpsparse.csr_matrix(A)
    b_gpu = cp.asarray(b, dtype=A_gpu.dtype)
    rtol = _float_from_env(CUPY_GMRES_RTOL_ENV, 1e-10)
    atol = _float_from_env(CUPY_GMRES_ATOL_ENV, 0.0)
    restart = _optional_int_from_env(CUPY_GMRES_RESTART_ENV)
    maxiter = _optional_int_from_env(CUPY_GMRES_MAXITER_ENV)

    try:
        x_gpu, info = cpsplinalg.gmres(
            A_gpu,
            b_gpu,
            rtol=rtol,
            atol=atol,
            restart=restart,
            maxiter=maxiter,
        )
    except NotImplementedError as exc:  # pragma: no cover - depends on CUDA library build
        raise SparseSolverUnavailable(
            "CuPy GMRES sparse solver is not available in this CUDA installation"
        ) from exc

    if info != 0:
        raise RuntimeError(
            "CuPy GMRES sparse solve did not converge "
            f"(info={info}, rtol={rtol:g}, atol={atol:g}, "
            f"restart={restart}, maxiter={maxiter}, shape={A.shape}, nnz={A.nnz})"
        )
    return np.asarray(cp.asnumpy(x_gpu), dtype=np.float64)


def _pardiso_solve(
    A: sparse.spmatrix,
    b: np.ndarray,
) -> np.ndarray:
    spsolve = _load_pardiso_spsolve()
    return np.asarray(spsolve(A.tocsr(), b), dtype=np.float64)


def _cudss_solve(
    A: sparse.spmatrix,
    b: np.ndarray,
) -> np.ndarray:
    nvmath, direct_solver = _load_cudss_direct_solver()
    rhs = np.asarray(b, dtype=np.float64)
    options = None
    multithreading_lib = os.environ.get(CUDSS_MULTITHREADING_LIB_ENV)
    if multithreading_lib:
        options = nvmath.sparse.advanced.DirectSolverOptions(
            multithreading_lib=multithreading_lib,
        )
    result = direct_solver(A.tocsr(), rhs, options=options)
    return np.asarray(result, dtype=np.float64)


def _sparse_solve(
    A: sparse.spmatrix,
    b: np.ndarray,
    *,
    backend: SparseSolverBackend = "auto",
) -> np.ndarray:
    selected = resolve_sparse_solver_backend(backend)
    if selected == "scipy":
        return np.asarray(splinalg.spsolve(A, b), dtype=np.float64)
    if selected == "pardiso":
        return _pardiso_solve(A, b)
    if selected == "cudss":
        return _cudss_solve(A, b)

    return _cupy_gmres_solve(A, b)


@dataclass(frozen=True)
class SteadyStateResidual:
    """Residual diagnostics for a steady-state solve.

    Attributes:
        balance: ``||pi @ Q||_inf`` — how close the solution is to the
            global-balance equation ``pi Q = 0``. Should be at machine
            precision for a well-conditioned chain.
        normalization: ``|sum(pi) - 1|`` — the solution is renormalized
            before being returned from :func:`steady_state`, so this
            measures the raw LU solve before renormalization.
        negativity: ``-min(pi, 0)`` — magnitude of the most-negative
            entry. Physical steady states are nonnegative; small
            negative values (<= balance) are round-off and are clipped
            to zero.
    """

    balance: float
    normalization: float
    negativity: float

    @property
    def worst(self) -> float:
        """Max of the three residual components, for single-threshold checks."""
        return max(self.balance, self.normalization, self.negativity)


def compute_steady_state_residual(
    model: MarkovModel, pi: np.ndarray,
) -> SteadyStateResidual:
    """Compute balance / normalization / negativity residuals for ``pi``."""
    pi = np.asarray(pi, dtype=np.float64)
    balance = float(np.abs(pi @ model.Q).max()) if pi.size else 0.0
    normalization = float(abs(pi.sum() - 1.0))
    negativity = float(-pi.min()) if pi.size else 0.0
    return SteadyStateResidual(
        balance=balance,
        normalization=normalization,
        negativity=max(negativity, 0.0),
    )


def steady_state(
    model: MarkovModel,
    *,
    backend: SparseSolverBackend = "auto",
    residual_threshold: float = DEFAULT_RESIDUAL_THRESHOLD,
    return_residual: bool = False,
    normalization: Literal["dense_row", "pin"] = "dense_row",
) -> np.ndarray | tuple[np.ndarray, SteadyStateResidual]:
    """Compute the steady-state distribution pi with pi @ Q = 0, sum(pi)=1.

    ``normalization="dense_row"`` (default) replaces the last balance equation by sum(pi) = 1. That row is
    dense, which wrecks the fill-in of sparse direct solvers on large chains (Pardiso runs out of memory and
    cuDSS returns garbage on 0.3M-0.6M-state Raft chains). ``"pin"`` keeps the system sparse: it replaces the
    initial state's equation by pi_init = 1, solves, and normalizes (exact for an irreducible chain); use it
    for large models.

    Replaces the last row of Q^T with the normalization constraint and
    solves the resulting linear system. The SciPy backend uses a sparse
    direct solver, the Pardiso backend uses MKL Pardiso, the cuDSS backend uses
    NVIDIA's CUDA direct sparse solver, and the CuPy backend uses GMRES on the
    GPU. After the solve, the residual ``pi @ Q`` is measured and a warning is
    logged if any component exceeds ``residual_threshold``. The returned
    vector is renormalized to ``sum(pi) == 1`` and clipped to be
    nonnegative.

    Args:
        model: The :class:`MarkovModel` to solve.
        backend: Sparse solver backend: ``"scipy"`` for CPU, ``"pardiso"`` for
            multithreaded MKL Pardiso, ``"cudss"`` for NVIDIA cuDSS,
            ``"cupy"`` for CUDA GMRES, or ``"auto"`` to use
            ``POWDER_MARKOV_SOLVER`` and otherwise fall back to SciPy when CUDA
            is unavailable.
        residual_threshold: If any residual component (balance,
            normalization, negativity) is strictly greater than this
            value, a warning is logged via the module logger. Pass
            ``float('inf')`` to disable.
        return_residual: If true, returns ``(pi, residual)`` instead of
            just ``pi`` so callers can assert on the diagnostics.

    Raises:
        RuntimeError: If the chain has absorbing states and no unique
            stationary distribution (matrix singular after modification).
    """
    n = model.num_states
    b = np.zeros(n, dtype=np.float64)
    if normalization == "pin":
        j = model.initial_state_id
        QT = model.Q.T.tocsr(copy=True)
        keep = np.ones(n)
        keep[j] = 0.0
        QT = (sparse.diags(keep) @ QT + sparse.csr_matrix(([1.0], ([j], [j])), shape=(n, n))).tocsr()
        b[j] = 1.0
    elif normalization == "dense_row":
        QT = model.Q.T.tolil(copy=True)
        QT.rows[-1] = list(range(n))
        QT.data[-1] = [1.0] * n
        b[-1] = 1.0
    else:
        raise ValueError(f"unknown normalization {normalization!r}")
    try:
        pi_raw = _sparse_solve(QT.tocsr(), b, backend=backend)
        if normalization == "pin":
            pi_raw = pi_raw / pi_raw.sum()
    except SparseSolverUnavailable:
        raise
    except RuntimeError as exc:
        raise RuntimeError(
            "Steady-state solve failed (likely absorbing state or reducible chain)"
        ) from exc

    residual = compute_steady_state_residual(model, pi_raw)
    if residual.worst > residual_threshold:
        _logger.warning(
            "Steady-state residual exceeded threshold %g: "
            "balance=%.3e, normalization=%.3e, negativity=%.3e (num_states=%d)",
            residual_threshold,
            residual.balance,
            residual.normalization,
            residual.negativity,
            n,
        )

    pi = np.clip(pi_raw, 0.0, None)
    total = pi.sum()
    if total > 0:
        pi = pi / total

    if return_residual:
        return pi, residual
    return pi


@dataclass(frozen=True)
class SteadyStateSensitivity:
    """Steady-state unavailability and its gradient with respect to the model's parameters.

    Attributes:
        unavailability: Sum of the stationary probability over non-live states (computed directly, not as 1 - A).
        gradient: ``dU/dtheta_k`` for each matrix in ``model.rate_derivatives``, in the same order.
        residual: Diagnostics of the forward solve.
    """

    unavailability: float
    gradient: np.ndarray
    residual: SteadyStateResidual


def steady_state_sensitivity(
    model: MarkovModel,
    *,
    backend: Literal["auto", "scipy", "pardiso"] = "auto",
    residual_threshold: float = DEFAULT_RESIDUAL_THRESHOLD,
) -> SteadyStateSensitivity:
    """Unavailability U = pi . rbar and dU/dtheta_k by the adjoint method, from one factorization.

    With pi Q = 0, sum(pi) = 1 and rbar the non-live indicator, ``dU = pi dQ h`` where h solves the Poisson equation
    ``Q h = -(rbar - U 1)``. The forward system is Q^T with the initial state's row replaced by e_j (as
    ``steady_state(normalization="pin")``); its transpose, Q with column j replaced by e_j, is solved for h with
    h_j = 0 using the same factorization. Rows of each dQ/dtheta sum to zero, so the free constant in h cancels.

    Requires ``model.rate_derivatives`` (see :func:`powder.markov_builders.raft.build_raft_sensitivity_model`).
    ``backend="pardiso"`` uses MKL Pardiso (thread count from ``MKL_NUM_THREADS``); ``"scipy"`` uses SuperLU, whose
    fill-in makes it ~4x slower at 2.3k states and ~25x at 7k (RF=7 SIMPLIFIED, measured single-threaded).
    ``"auto"`` uses Pardiso when it is installed.
    """
    if model.rate_derivatives is None:
        raise ValueError("model has no rate_derivatives; build it with build_raft_sensitivity_model")
    if backend == "auto":
        try:
            _load_pardiso_spsolve()
            backend = "pardiso"
        except SparseSolverUnavailable:
            backend = "scipy"
    if backend not in ("scipy", "pardiso"):
        raise ValueError("backend must be 'auto', 'scipy' or 'pardiso'")
    n = model.num_states
    j = model.initial_state_id
    keep = np.ones(n)
    keep[j] = 0.0
    A = (sparse.diags(keep) @ model.Q.T.tocsr() + sparse.csr_matrix(([1.0], ([j], [j])), shape=(n, n))).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    b = np.zeros(n)
    b[j] = 1.0
    not_live = (~model.live_mask).astype(np.float64)

    if backend == "scipy":
        lu = splinalg.splu(A.tocsc())
        x = lu.solve(b)
        pi = x / x.sum()
        U = float(pi @ not_live)
        h = lu.solve(-(not_live - U), trans="T")
    else:
        _load_pardiso_spsolve()
        import pypardiso

        solver = pypardiso.PyPardisoSolver()
        try:
            solver.factorize(A)
            x = np.asarray(solver.solve(A, b), dtype=np.float64)
            pi = x / x.sum()
            U = float(pi @ not_live)
            # The CSC matrix with A's CSR arrays is A^T; pypardiso recognises the factorized arrays and solves the
            # transposed system with the existing factors.
            At = sparse.csc_matrix((A.data, A.indices, A.indptr), shape=A.shape)
            h = np.asarray(solver.solve(At, -(not_live - U)), dtype=np.float64)
        finally:
            solver.free_memory(everything=True)

    residual = compute_steady_state_residual(model, pi)
    if residual.worst > residual_threshold:
        _logger.warning("Sensitivity forward solve residual %.3e exceeded %g (num_states=%d)",
                        residual.worst, residual_threshold, n)
    gradient = np.array([float(pi @ (dQ @ h)) for dQ in model.rate_derivatives])
    return SteadyStateSensitivity(unavailability=U, gradient=gradient, residual=residual)


def mean_first_passage(
    model: MarkovModel,
    absorbing_state_ids: np.ndarray | list[int],
    *,
    backend: SparseSolverBackend = "auto",
) -> np.ndarray:
    """Mean first passage times to any state in absorbing_state_ids.

    For each transient state i, returns E[T_i] = mean time to first hit
    any state in the target set, starting from state i. Solves the
    truncated system Q_trunc @ t = -1 for the transient sub-matrix.

    Entries for absorbing states are 0.

    Args:
        model: The :class:`MarkovModel` to solve.
        absorbing_state_ids: Target state IDs with zero first-passage time.
        backend: Sparse solver backend: ``"scipy"`` for CPU, ``"pardiso"`` for
            multithreaded MKL Pardiso, ``"cudss"`` for NVIDIA cuDSS,
            ``"cupy"`` for CUDA GMRES, or ``"auto"`` to use
            ``POWDER_MARKOV_SOLVER`` and otherwise fall back to SciPy when CUDA
            is unavailable.
    """
    n = model.num_states
    absorbing = np.zeros(n, dtype=bool)
    absorbing[list(absorbing_state_ids)] = True
    transient = ~absorbing

    result = np.zeros(n, dtype=np.float64)
    if not transient.any():
        return result

    transient_ids = np.flatnonzero(transient)
    Q_trunc = model.Q[transient_ids][:, transient_ids].tocsc()
    rhs = -np.ones(transient_ids.size, dtype=np.float64)
    t_transient = _sparse_solve(Q_trunc, rhs, backend=backend)
    result[transient_ids] = t_transient
    return result


def transient_distribution(
    model: MarkovModel,
    time: float,
    *,
    initial_distribution: np.ndarray | None = None,
) -> np.ndarray:
    """Distribution at elapsed ``time`` for a CTMC.

    Computes ``p(time) = p(0) exp(time * Q)`` from the model's initial
    distribution by default. For the Powder builders this is the all-machines
    up-to-date starting state.

    Args:
        model: The :class:`MarkovModel` to evolve.
        time: Elapsed time in seconds. Must be nonnegative.
        initial_distribution: Optional custom starting distribution. When
            omitted, ``model.initial_distribution`` is used.
    """
    if time < 0:
        raise ValueError(f"time must be nonnegative; got {time!r}")

    if initial_distribution is None:
        initial_distribution = model.initial_distribution
    p0 = _normalized_distribution(
        initial_distribution,
        model.num_states,
        name="initial_distribution",
    )
    if time == 0:
        return p0

    p = splinalg.expm_multiply(model.Q.T * float(time), p0)
    return _normalize_probability_result(np.asarray(p, dtype=np.float64))


def time_averaged_distribution(
    model: MarkovModel,
    time: float,
    *,
    initial_distribution: np.ndarray | None = None,
) -> np.ndarray:
    """Average state distribution over the interval ``[0, time)``.

    Computes ``(1 / time) * integral_0^time p(0) exp(sQ) ds``. This is the
    finite-horizon analogue of the steady-state distribution: instead of asking
    where the chain lives on average over ``[0, infinity)``, it asks where it
    lives on average from the all-machines-up-to-date start through elapsed
    time ``time``.

    The implementation uses a sparse augmented matrix exponential rather than
    ``Q^-1 (exp(time * Q) - I)``, because CTMC generator matrices are singular.

    Args:
        model: The :class:`MarkovModel` to evolve.
        time: Interval length in seconds. Must be nonnegative. At ``time == 0``,
            returns the limiting value ``p(0)``.
        initial_distribution: Optional custom starting distribution. When
            omitted, ``model.initial_distribution`` is used.
    """
    if time < 0:
        raise ValueError(f"time must be nonnegative; got {time!r}")

    if initial_distribution is None:
        initial_distribution = model.initial_distribution
    p0 = _normalized_distribution(
        initial_distribution,
        model.num_states,
        name="initial_distribution",
    )
    if time == 0:
        return p0

    n = model.num_states
    zero = sparse.csr_matrix((n, n), dtype=np.float64)
    identity = sparse.eye(n, format="csr", dtype=np.float64)
    augmented = sparse.bmat(
        [
            [model.Q.T.tocsr(), zero],
            [identity, zero],
        ],
        format="csr",
    )
    initial = np.concatenate([p0, np.zeros(n, dtype=np.float64)])
    evolved = splinalg.expm_multiply(augmented * float(time), initial)
    integral = np.asarray(evolved[n:], dtype=np.float64)
    return _normalize_probability_result(integral / float(time))


def time_averaged_availability_uniformization(
    model: MarkovModel,
    time: float,
    *,
    backend: Literal["numpy", "cupy", "auto"] = "numpy",
    tol: float = 1e-13,
    gpu_min_nnz: int = 1_000_000,
) -> tuple[float, dict]:
    """Time-averaged availability over ``[0, time)`` from the initial distribution, by uniformization.

    With ``Lam >= max_i |Q_ii|`` and ``P = I + Q / Lam``, ``p(s) = sum_k Pois(k; Lam s) p0 P^k`` and

        (1/T) int_0^T p(s) ds = (1 / (Lam T)) sum_k P(N_{Lam T} > k) p0 P^k,   N ~ Poisson(Lam T).

    Only the *unavailable* mass ``d_k = dead . p0 P^k`` is accumulated (not 1 - live mass), so very small
    unavailabilities (1e-11 and below) keep their relative precision. The cost is about ``Lam T`` sparse
    matrix-vector products (truncated where the Poisson tail drops below ``tol``); every iterate is a probability
    vector, so the iteration is unconditionally stable for the stiff Powder chains. ``backend="cupy"`` runs it on
    the GPU (``expm_multiply`` is CPU-only); ``"auto"`` uses the GPU only from ``gpu_min_nnz`` nonzeros, below
    which kernel-launch overhead makes the CPU loop faster.

    Returns ``(availability, info)`` with the iteration count, ``Lam``, the truncation tail and the backend.
    """
    from scipy.stats import poisson

    if time <= 0:
        raise ValueError(f"time must be positive; got {time!r}")
    p0 = _normalized_distribution(model.initial_distribution, model.num_states, name="initial_distribution")
    diag = -model.Q.diagonal()
    lam = float(diag.max()) * (1.0 + 1e-9)
    if lam <= 0:
        return float(p0[model.live_mask].sum()), {"iterations": 0, "Lambda": 0.0, "tail": 0.0}
    lt = lam * float(time)
    kmax = int(poisson.isf(tol, lt)) + 1
    weights = poisson.sf(np.arange(kmax), lt)          # P(N > k), k = 0..kmax-1
    PT = (sparse.eye(model.num_states, format="csr") + model.Q.T.tocsr() / lam).tocsr()
    dead = (~model.live_mask).astype(np.float64)
    if backend == "auto":
        backend = "numpy"
        if PT.nnz >= gpu_min_nnz:
            try:
                _load_cupy_sparse_modules()
                backend = "cupy"
            except SparseSolverUnavailable:
                pass

    if backend == "cupy":
        cp, cpsparse, _ = _load_cupy_sparse_modules()
        PT_d = cpsparse.csr_matrix(PT)
        v = cp.asarray(p0)
        dead_d = cp.asarray(dead)
        d = cp.empty(kmax, dtype=cp.float64)
        for k in range(kmax):
            d[k] = dead_d.dot(v)
            v = PT_d @ v
        dk = cp.asnumpy(d)
    elif backend == "numpy":
        v = p0.copy()
        dk = np.empty(kmax)
        for k in range(kmax):
            dk[k] = dead @ v
            v = PT @ v
    else:
        raise ValueError(f"unknown backend {backend!r}")
    unavailable = float(np.dot(weights, dk)) / lt
    return 1.0 - unavailable, {"iterations": kmax, "Lambda": lam, "Lambda_T": lt, "backend": backend,
                               "unavailability": unavailable, "tail": float(poisson.sf(kmax - 1, lt))}


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Return the total variation distance between two distributions."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError(f"distribution shapes differ: {p.shape} != {q.shape}")
    return float(0.5 * np.abs(p - q).sum())


def mixing_time(
    model: MarkovModel,
    *,
    epsilon: float = 0.01,
    initial_distribution: np.ndarray | None = None,
    pi: np.ndarray | None = None,
    backend: SparseSolverBackend = "auto",
    initial_step: float | None = None,
    max_time: float | None = None,
    max_expand_steps: int = 80,
    bisection_steps: int = 60,
) -> float:
    """Time until the chain is within ``epsilon`` of steady state.

    The distance is total variation distance between ``p(0) exp(tQ)`` and the
    stationary distribution ``pi``. By default ``p(0)`` is the model's initial
    distribution, which the Markov builders place on the all-machines
    up-to-date state.

    Args:
        model: The :class:`MarkovModel` to analyze.
        epsilon: Total variation threshold. Common values are 0.1, 0.05, and
            0.01.
        initial_distribution: Optional custom starting distribution.
        pi: Optional precomputed steady-state distribution.
        backend: Sparse solver backend used if ``pi`` must be computed.
        initial_step: Optional first upper-bound time in seconds for the
            exponential search.
        max_time: Optional search cap in seconds. If provided and the chain has
            not mixed by then, a ``RuntimeError`` is raised.
        max_expand_steps: Maximum number of upper-bound doublings.
        bisection_steps: Number of bisection iterations after finding an upper
            bound.

    Raises:
        RuntimeError: If no mixed upper bound can be found.
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be nonnegative; got {epsilon!r}")
    if initial_step is not None and initial_step <= 0:
        raise ValueError(f"initial_step must be positive; got {initial_step!r}")
    if max_time is not None and max_time < 0:
        raise ValueError(f"max_time must be nonnegative; got {max_time!r}")
    if max_expand_steps < 0:
        raise ValueError(
            f"max_expand_steps must be nonnegative; got {max_expand_steps!r}"
        )
    if bisection_steps < 0:
        raise ValueError(
            f"bisection_steps must be nonnegative; got {bisection_steps!r}"
        )

    if initial_distribution is None:
        initial_distribution = model.initial_distribution
    p0 = _normalized_distribution(
        initial_distribution,
        model.num_states,
        name="initial_distribution",
    )
    if pi is None:
        pi = steady_state(model, backend=backend)
    else:
        pi = _normalized_distribution(pi, model.num_states, name="pi")

    if total_variation_distance(p0, pi) <= epsilon:
        return 0.0
    if max_time == 0:
        raise RuntimeError(
            f"Chain is not within epsilon={epsilon:g} at max_time=0"
        )

    low = 0.0
    high = (
        float(initial_step)
        if initial_step is not None
        else _default_mixing_time_initial_step(model)
    )
    if max_time is not None:
        high = min(high, float(max_time))

    for _ in range(max_expand_steps + 1):
        distance = total_variation_distance(
            transient_distribution(model, high, initial_distribution=p0),
            pi,
        )
        if distance <= epsilon:
            break
        low = high
        if max_time is not None and high >= max_time:
            raise RuntimeError(
                f"Chain did not mix within epsilon={epsilon:g} by max_time={max_time:g}; "
                f"distance={distance:g}"
            )
        high *= 2.0
        if max_time is not None:
            high = min(high, float(max_time))
    else:
        raise RuntimeError(
            f"Could not find a mixing-time upper bound after {max_expand_steps} "
            f"expansions; last_time={high:g}"
        )

    for _ in range(bisection_steps):
        mid = 0.5 * (low + high)
        distance = total_variation_distance(
            transient_distribution(model, mid, initial_distribution=p0),
            pi,
        )
        if distance <= epsilon:
            high = mid
        else:
            low = mid

    return float(high)


def _normalized_distribution(
    values: np.ndarray,
    expected_size: int,
    *,
    name: str,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (expected_size,):
        raise ValueError(
            f"{name} must have shape ({expected_size},); got {values.shape}"
        )
    if np.any(values < 0):
        raise ValueError(f"{name} must be nonnegative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError(f"{name} must have positive total mass")
    return values / total


def _normalize_probability_result(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = np.where(np.abs(values) < 1e-15, 0.0, values)
    if np.any(values < 0):
        values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total > 0:
        values = values / total
    return values


def _default_mixing_time_initial_step(model: MarkovModel) -> float:
    exit_rates = -np.asarray(model.Q.diagonal(), dtype=np.float64)
    positive = exit_rates[exit_rates > 0]
    if positive.size == 0:
        return 1.0
    return float(1.0 / positive.max())


def availability(model: MarkovModel, pi: np.ndarray | None = None) -> float:
    """Steady-state fraction of time the system is live.

    Args:
        model: The MarkovModel to analyze.
        pi: Optional precomputed steady state to avoid recomputation.
    """
    if pi is None:
        pi = steady_state(model)
    return float(pi[model.live_mask].sum())


def expected_cost_per_second(
    model: MarkovModel, pi: np.ndarray | None = None,
) -> float:
    """Steady-state expected billing rate in dollars per second.

    Integrates state_costs against the steady-state distribution:
        E[cost_rate] = sum_i pi[i] * state_costs[i]
    """
    if pi is None:
        pi = steady_state(model)
    return float(np.dot(pi, model.state_costs))


def build_q_from_triples(
    num_states: int,
    triples: list[tuple[int, int, float]],
) -> sparse.csr_matrix:
    """Build a sparse Q matrix from (i, j, rate) transition triples.

    Aggregates duplicates, sets the diagonal to -row_sum, and returns CSR.
    """
    if not triples:
        Q = sparse.csr_matrix((num_states, num_states), dtype=np.float64)
        return Q

    rows = np.fromiter((t[0] for t in triples), dtype=np.int64, count=len(triples))
    cols = np.fromiter((t[1] for t in triples), dtype=np.int64, count=len(triples))
    data = np.fromiter((t[2] for t in triples), dtype=np.float64, count=len(triples))

    Q = sparse.coo_matrix(
        (data, (rows, cols)), shape=(num_states, num_states), dtype=np.float64,
    ).tocsr()
    Q.sum_duplicates()
    Q.setdiag(0.0)
    Q.eliminate_zeros()
    row_sums = np.asarray(Q.sum(axis=1)).ravel()
    Q.setdiag(-row_sums)
    return Q
