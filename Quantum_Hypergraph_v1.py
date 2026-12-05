# Quantum_Hypergraph



"""
Quantum Hypergraph V1 — Loto 7/39.

Matematicka osnova:
uceni potpuni tripartitni hipergrafski blokovi A x B x C.

Za sedmorku S:
    T_m(S) = |S presek A_m| *
             |S presek B_m| *
             |S presek C_m|.

Jedan blok deli parametre izmedju vise trojki.
Grupe se uce iz istorijskih podataka.
Nisu numericke zone niti grupe susednih brojeva.

Osnovna raspodela:
    P0(S) = product(w[i], i in S) / Z0,
    |S| = 7.

Uceni hipergrafski odzivi:
    phi_m(S) = (T_m(S) - E0[T_m]) / std0[T_m].

Amplituda:
    A(S, istorija) = 1 + sum(a_m(istorija) * phi_m(S)).

Cela raspodela:
    P(S | istorija) =
        P0(S) * (epsilon + A(S, istorija)^2)
        / (epsilon + 1 + a.T @ Cov0(phi) @ a).

Koeficijenti a zavise od prethodnog kola i prethodnih osam kola.
Uce se direktnim minimizovanjem NLL cele kombinacije.

Normalizacija:
tacni ponderisani momenti blokova do sest oznacenih grupa,
izracunati dinamickim programiranjem.

Kvantni deo:
realne amplitude i njihova interferencija.
Dodatna grana amplitude sqrt(epsilon) cuva pozitivan oslonac.
Male amplitude proveravaju se lokalno prema Qiskitu.

Ucenje strukture, optimizacija i NEXT pretraga su klasicni.
Nema tvrdnje o kvantnom ubrzanju.
Ne materijalizuje se puni statevector sedam 6-qubitnih registara.

Ovo je adaptacija ideje hipergrafskih blokova.
Ne primenjuju se automatski teorijske granice iz Krapivinovog rada.

CSV:
bez hedera, sedam razlicitih brojeva po redu.
Od najstarijeg do najnovijeg kola.
Poslednji red je poslednje odigrano kolo.

Nema slucajnog generisanja, suma, mesanja ili dopunjavanja.
NEXT je iscrpan maksimum, uz najvise cetiri uzastopna broja.
"""

import gc
import itertools
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



N = 39
K = 7
MAX_RUN = 4

MAX_BLOCKS = 6
BLOCK_COUNTS = (3, 6)
MAX_BLOCK_VERTICES = 12
BLOCK_SIZE_PENALTY = 0.15

MEMORY = 8
EPSILON = 0.20
BASE_REGULARIZATION = 0.01
REGULARIZATIONS = (0.10, 0.01)

TRAIN_FRACTION = 0.70
TEST_START_FRACTION = 0.85

GRADIENT_TOLERANCE = 1e-6
DETAILS = False


@dataclass
class Geometry:
    weights: np.ndarray
    blocks: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    covariance: np.ndarray
    z0: float


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"CSV nije pronadjen: {path}")

    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            fields = [
                part.strip().strip('"').strip("'")
                for part in re.split(r"[;,\s]+", line)
                if part.strip()
            ]

            if len(fields) != K:
                raise ValueError(
                    f"Red {line_number}: ocekujem tacno sedam brojeva."
                )

            if any(re.fullmatch(r"\d+", part) is None for part in fields):
                raise ValueError(
                    f"Red {line_number}: potreban je CSV bez hedera "
                    "sa celim brojevima."
                )

            row = [int(part) for part in fields]

            if (
                len(set(row)) != K
                or min(row) < 1
                or max(row) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna Loto 7/39 kombinacija."
                )

            # Menja se samo redosled brojeva unutar istog kola.
            rows.append(sorted(number - 1 for number in row))

    if len(rows) < 300:
        raise ValueError("Potrebno je najmanje 300 istorijskih kola.")

    return np.asarray(rows, dtype=np.int64)


@njit
def base_partition_marginals(weights, picks):
    count = len(weights)
    prefix = np.zeros((count + 1, picks + 1))
    suffix = np.zeros((count + 1, picks + 1))

    prefix[0, 0] = 1.0
    suffix[count, 0] = 1.0

    for i in range(count):
        prefix[i + 1, 0] = 1.0
        for chosen in range(1, picks + 1):
            prefix[i + 1, chosen] = (
                prefix[i, chosen]
                + weights[i] * prefix[i, chosen - 1]
            )

    for i in range(count - 1, -1, -1):
        suffix[i, 0] = 1.0
        for chosen in range(1, picks + 1):
            suffix[i, chosen] = (
                suffix[i + 1, chosen]
                + weights[i] * suffix[i + 1, chosen - 1]
            )

    z = prefix[count, picks]
    marginals = np.zeros(count)

    for i in range(count):
        excluded = 0.0
        for left in range(picks):
            excluded += (
                prefix[i, left]
                * suffix[i + 1, picks - 1 - left]
            )
        marginals[i] = weights[i] * excluded / z

    return z, marginals


def fit_base(draws):
    frequency = np.bincount(
        draws.ravel(), minlength=N
    ).astype(np.float64) / len(draws)

    def objective(theta):
        weights = np.exp(theta)
        z, marginals = base_partition_marginals(weights, K)

        value = (
            math.log(z)
            - frequency @ theta
            + 0.5 * BASE_REGULARIZATION * np.dot(theta, theta)
        )
        gradient = (
            marginals - frequency
            + BASE_REGULARIZATION * theta
        )
        return float(value), gradient

    result = minimize(
        objective,
        np.zeros(N),
        jac=True,
        method="BFGS",
        options={
            "gtol": GRADIENT_TOLERANCE,
            "maxiter": 1000,
        },
    )

    value, gradient = objective(result.x)

    if (
        not np.isfinite(value)
        or not np.all(np.isfinite(gradient))
        or np.max(np.abs(gradient)) > GRADIENT_TOLERANCE
    ):
        raise RuntimeError(
            "Osnovna raspodela nije konvergirala; "
            f"gradijent={np.max(np.abs(gradient)):.6g}."
        )

    # Zajednicki faktor svih tezina ne menja raspodelu sedmorke.
    weights = np.exp(result.x - result.x.mean())
    z, marginals = base_partition_marginals(weights, K)

    if not np.isclose(marginals.sum(), K, atol=1e-8):
        raise RuntimeError("Marginale osnovne raspodele nisu ispravne.")

    return weights


@njit
def triplet_residuals(counts, weights, number_of_draws, picks):
    count = len(weights)
    z, _ = base_partition_marginals(weights, picks)
    residual = np.zeros((count, count, count))

    for a in range(count - 2):
        for b in range(a + 1, count - 1):
            for c in range(b + 1, count):
                polynomial = np.zeros(picks - 2)
                polynomial[0] = 1.0

                for node in range(count):
                    if node == a or node == b or node == c:
                        continue

                    for degree in range(picks - 3, 0, -1):
                        polynomial[degree] += (
                            weights[node] * polynomial[degree - 1]
                        )

                probability = (
                    weights[a] * weights[b] * weights[c]
                    * polynomial[picks - 3] / z
                )
                expected = number_of_draws * probability

                # Skor za ucenje strukture; nije p-vrednost.
                value = (
                    counts[a, b, c] - expected
                ) / math.sqrt(expected + 1.0)

                residual[a, b, c] = value
                residual[a, c, b] = value
                residual[b, a, c] = value
                residual[b, c, a] = value
                residual[c, a, b] = value
                residual[c, b, a] = value

    return residual


def learn_blocks(draws, weights):
    counts = np.zeros((N, N, N), dtype=np.float64)

    for positions in itertools.combinations(range(K), 3):
        triples = draws[:, positions]
        np.add.at(
            counts,
            (triples[:, 0], triples[:, 1], triples[:, 2]),
            1.0,
        )

    working = triplet_residuals(counts, weights, len(draws), K)
    blocks = []

    for _ in range(MAX_BLOCKS):
        seed = np.unravel_index(
            int(np.argmax(np.abs(working))),
            working.shape,
        )

        if abs(working[seed]) < 1e-10:
            break

        a, b, c = sorted(seed)
        sign = 1.0 if working[a, b, c] >= 0.0 else -1.0

        groups = [[a], [b], [c]]
        used = {a, b, c}
        total = abs(float(working[a, b, c]))
        edge_count = 1

        while len(used) < MAX_BLOCK_VERTICES:
            current_score = (
                total / math.sqrt(edge_count)
                - BLOCK_SIZE_PENALTY * len(used)
            )
            best = None

            for node in range(N):
                if node in used:
                    continue

                for group_index in range(3):
                    others = [
                        index for index in range(3)
                        if index != group_index
                    ]

                    addition = 0.0
                    for left in groups[others[0]]:
                        for right in groups[others[1]]:
                            addition += sign * working[node, left, right]

                    additional_edges = (
                        len(groups[others[0]]) * len(groups[others[1]])
                    )
                    new_edges = edge_count + additional_edges
                    new_total = total + addition

                    score = (
                        new_total / math.sqrt(new_edges)
                        - BLOCK_SIZE_PENALTY * (len(used) + 1)
                    )

                    if score > current_score + 1e-12:
                        if best is None or score > best[0]:
                            best = (
                                score, node, group_index,
                                new_total, new_edges,
                            )

            if best is None:
                break

            _, node, group_index, total, edge_count = best
            groups[group_index].append(node)
            used.add(node)

        membership = np.zeros(N, dtype=np.int8)

        for group_index, group in enumerate(groups, start=1):
            membership[group] = group_index

        blocks.append(membership)

        # Spreci ponovno biranje istog jezgra.
        # Razliciti potpuni blokovi ipak mogu da se preklapaju.
        for a in groups[0]:
            for b in groups[1]:
                for c in groups[2]:
                    for permutation in itertools.permutations((a, b, c)):
                        working[permutation] = 0.0

    if not blocks:
        raise RuntimeError("Nije izdvojen nijedan hipergrafski blok.")

    return np.asarray(blocks, dtype=np.int8)


@njit
def marked_partition(weights, picks, labels, bit_count):
    """
    Svaki bit predstavlja jednu oznacenu grupu.

    Jedan izabrani broj moze nositi po jednu oznaku
    iz oba bloka. To ispravno racuna i kvadrate T_m^2.
    """
    masks = 1 << bit_count
    dp = np.zeros((picks + 1, masks))
    dp[0, 0] = 1.0

    for node in range(len(weights)):
        following = dp.copy()

        for chosen in range(picks):
            for mask in range(masks):
                value = dp[chosen, mask] * weights[node]

                if value == 0.0:
                    continue

                available = labels[node] & (~mask)
                subset = available

                while True:
                    following[chosen + 1, mask | subset] += value

                    if subset == 0:
                        break

                    subset = (subset - 1) & available

        dp = following

    return dp[picks, masks - 1]


def marker_labels(block, other=None):
    labels = np.zeros(len(block), dtype=np.int64)

    for node, group in enumerate(block):
        if group:
            labels[node] |= 1 << (int(group) - 1)

    if other is not None:
        for node, group in enumerate(other):
            if group:
                labels[node] |= 1 << (int(group) - 1 + 3)

    return labels


def exact_moments(weights, blocks, picks):
    z0, _ = base_partition_marginals(weights, picks)
    block_count = len(blocks)

    means = np.empty(block_count)
    second = np.empty((block_count, block_count))

    for left in range(block_count):
        means[left] = marked_partition(
            weights, picks, marker_labels(blocks[left]), 3
        ) / z0

        for right in range(left, block_count):
            value = marked_partition(
                weights,
                picks,
                marker_labels(blocks[left], blocks[right]),
                6,
            ) / z0

            second[left, right] = value
            second[right, left] = value

    covariance = second - np.outer(means, means)
    variances = np.diag(covariance)

    if np.any(variances <= 1e-12):
        raise RuntimeError("Hipergrafski blok ima degenerisan odziv.")

    scales = np.sqrt(variances)
    correlation = covariance / np.outer(scales, scales)
    correlation = 0.5 * (correlation + correlation.T)

    if np.linalg.eigvalsh(correlation).min() < -1e-8:
        raise RuntimeError("Matrica tacnih momenata nije ispravna.")

    return float(z0), means, scales, correlation


def make_geometry(draws, blocks, weights=None):
    if weights is None:
        weights = fit_base(draws)

    z0, means, scales, covariance = exact_moments(weights, blocks, K)

    return Geometry(
        weights=weights,
        blocks=blocks.copy(),
        means=means,
        scales=scales,
        covariance=covariance,
        z0=z0,
    )


def block_counts(draws, blocks):
    result = np.empty((len(draws), len(blocks)), dtype=np.float64)

    for index, membership in enumerate(blocks):
        labels = membership[draws]
        result[:, index] = (
            np.sum(labels == 1, axis=1)
            * np.sum(labels == 2, axis=1)
            * np.sum(labels == 3, axis=1)
        )

    return result


def stage_data(draws, geometry, fit_end):
    """
    features[j] koristi kola 0..j i predvidja kolo j+1.

    features[-1] je NEXT, nakon poslednjeg reda CSV-a.
    """
    counts = block_counts(draws, geometry.blocks)
    cumulative = np.vstack((
        np.zeros((1, counts.shape[1])),
        np.cumsum(counts, axis=0),
    ))

    times = np.arange(1, len(draws) + 1)
    starts = np.maximum(0, times - MEMORY)

    rolling = (
        cumulative[times] - cumulative[starts]
    ) / (times - starts)[:, None]

    features = np.ones((len(draws), len(geometry.blocks), 3))
    features[:, :, 1] = counts
    features[:, :, 2] = rolling

    # Samo istorijski ulazi za ciljeve 1..fit_end-1.
    training_context = features[:fit_end - 1, :, 1:]
    mean = training_context.mean(axis=0)
    scale = training_context.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)

    features[:, :, 1:] = (features[:, :, 1:] - mean) / scale

    phi = (
        counts - geometry.means[None, :]
    ) / geometry.scales[None, :]

    log_base = (
        np.log(geometry.weights)[draws].sum(axis=1)
        - math.log(geometry.z0)
    )

    if not (
        np.all(np.isfinite(features))
        and np.all(np.isfinite(phi))
        and np.all(np.isfinite(log_base))
    ):
        raise FloatingPointError("Neispravni ulazi modela.")

    return features, phi, log_base


def amplitude_losses(theta, features, phi, log_base, covariance):
    coefficients = np.sum(features * theta[None, :, :], axis=2)
    amplitude = 1.0 + np.sum(coefficients * phi, axis=1)
    transformed = coefficients @ covariance

    denominator = (
        1.0 + EPSILON
        + np.sum(coefficients * transformed, axis=1)
    )
    numerator = EPSILON + amplitude * amplitude

    if (
        np.any(denominator <= 0.0)
        or not np.all(np.isfinite(denominator))
        or not np.all(np.isfinite(numerator))
    ):
        raise FloatingPointError("Amplitudna raspodela nije numericki ispravna.")

    return (
        -log_base + np.log(denominator) - np.log(numerator)
    )


def make_objective(features, phi, log_base, covariance, regularization):
    count, blocks, feature_count = features.shape
    size = blocks * feature_count

    cached_x = None
    cached_result = None

    def evaluate(flat):
        nonlocal cached_x, cached_result

        if cached_x is not None and np.array_equal(flat, cached_x):
            return cached_result

        theta = flat.reshape(blocks, feature_count)
        coefficients = np.sum(features * theta[None, :, :], axis=2)

        amplitude = 1.0 + np.sum(coefficients * phi, axis=1)
        transformed = coefficients @ covariance

        denominator = (
            1.0 + EPSILON
            + np.sum(coefficients * transformed, axis=1)
        )
        numerator = EPSILON + amplitude * amplitude

        if (
            np.any(denominator <= 0.0)
            or not np.all(np.isfinite(denominator))
            or not np.all(np.isfinite(numerator))
        ):
            raise FloatingPointError("Neispravan normalizator pri ucenju.")

        value = (
            np.mean(-log_base + np.log(denominator) - np.log(numerator))
            + 0.5 * regularization * np.dot(flat, flat)
        )

        local_gradient = (
            2.0 * transformed / denominator[:, None]
            - (2.0 * amplitude / numerator)[:, None] * phi
        )
        gradient = (
            np.einsum("ni,nia->ia", local_gradient, features) / count
            + regularization * theta
        ).ravel()

        local_hessian = (
            2.0 * covariance[None, :, :] / denominator[:, None, None]
            - 4.0 * (
                transformed[:, :, None] * transformed[:, None, :]
            ) / denominator[:, None, None] ** 2
            + (
                2.0 * (amplitude * amplitude - EPSILON)
                / (numerator * numerator)
            )[:, None, None] * (
                phi[:, :, None] * phi[:, None, :]
            )
        )

        hessian = np.einsum(
            "nij,nia,njb->iajb",
            local_hessian,
            features,
            features,
            optimize=True,
        ).reshape(size, size) / count

        hessian += regularization * np.eye(size)
        hessian = 0.5 * (hessian + hessian.T)

        cached_x = flat.copy()
        cached_result = (float(value), gradient, hessian)
        return cached_result

    return evaluate


def fit_amplitudes(features, phi, log_base, covariance, regularization):
    objective = make_objective(
        features, phi, log_base, covariance, regularization
    )

    initial = np.zeros(features.shape[1] * features.shape[2])
    last_report = time.monotonic()
    iterations = 0

    def progress(_):
        nonlocal last_report, iterations
        iterations += 1
        now = time.monotonic()

        if now - last_report >= 30:
            print(
                f"Ucenje amplituda: iteracija {iterations}.",
                flush=True,
            )
            last_report = now

    result = minimize(
        lambda values: objective(values)[0],
        initial,
        jac=lambda values: objective(values)[1],
        hess=lambda values: objective(values)[2],
        method="trust-exact",
        callback=progress,
        options={
            "gtol": GRADIENT_TOLERANCE,
            "maxiter": 600,
        },
    )

    value, gradient, _ = objective(result.x)

    if np.max(np.abs(gradient)) > GRADIENT_TOLERANCE:
        # Isti cilj i isti prag, drugi deterministicki optimizator.
        result = minimize(
            lambda values: objective(values)[0],
            result.x,
            jac=lambda values: objective(values)[1],
            method="BFGS",
            callback=progress,
            options={
                "gtol": GRADIENT_TOLERANCE,
                "maxiter": 600,
            },
        )
        value, gradient, _ = objective(result.x)

    if (
        not np.isfinite(value)
        or not np.all(np.isfinite(gradient))
        or np.max(np.abs(gradient)) > GRADIENT_TOLERANCE
    ):
        raise RuntimeError(
            "Ucenje amplituda nije konvergiralo; "
            f"gradijent={np.max(np.abs(gradient)):.6g}."
        )

    return result.x.reshape(features.shape[1], features.shape[2])


@njit
def exhaustive_next(
    weights, blocks, means, scales, coefficients, epsilon, max_run
):
    """
    Iscrpna pretraga svih sedmorki.
    Memorija ne zavisi od broja kombinacija.
    """
    count = len(weights)
    picks = 7
    starts = count - picks + 1

    best_values = np.full(starts, -np.inf)
    best_combinations = np.full((starts, picks), -1, dtype=np.int64)
    examined = np.zeros(starts, dtype=np.int64)

    for first in range(starts):
        combination = np.empty(picks, dtype=np.int64)

        for index in range(picks):
            combination[index] = first + index

        while True:
            examined[first] += 1

            mask = np.int64(0)
            product = 1.0

            for index in range(picks):
                node = combination[index]
                mask |= np.int64(1) << node
                product *= weights[node]

            consecutive = mask
            for shift in range(1, max_run + 1):
                consecutive &= mask >> shift

            if consecutive == 0:
                amplitude = 1.0

                for block in range(len(blocks)):
                    a = 0
                    b = 0
                    c = 0

                    for index in range(picks):
                        label = blocks[block, combination[index]]

                        if label == 1:
                            a += 1
                        elif label == 2:
                            b += 1
                        elif label == 3:
                            c += 1

                    feature = (
                        a * b * c - means[block]
                    ) / scales[block]

                    amplitude += coefficients[block] * feature

                value = product * (epsilon + amplitude * amplitude)

                if value > best_values[first]:
                    best_values[first] = value

                    for index in range(picks):
                        best_combinations[first, index] = combination[index]

            # Sledeca leksikografska kombinacija sa istim prvim brojem.
            position = picks - 1

            while (
                position >= 1
                and combination[position] == count - picks + position
            ):
                position -= 1

            if position < 1:
                break

            combination[position] += 1

            for index in range(position + 1, picks):
                combination[index] = combination[index - 1] + 1

    best = np.argmax(best_values)

    return (
        best_combinations[best].copy(),
        best_values[best],
        np.sum(examined),
    )


def longest_run(combination):
    longest = 0
    current = 0
    previous = None

    for number in combination:
        current = current + 1 if previous == number - 1 else 1
        longest = max(longest, current)
        previous = number

    return longest


def internal_checks():
    # Male iscrpne matematicke provere; nisu trening podaci.
    weights = np.exp(np.array([-0.3, 0.1, 0.25, -0.2, 0.15, 0.0]))
    blocks = np.array([
        [1, 1, 2, 2, 3, 3],
        [1, 2, 1, 3, 2, 3],
    ], dtype=np.int8)

    combinations = np.asarray(
        list(itertools.combinations(range(6), 3)),
        dtype=np.int64,
    )
    z0, means, scales, covariance = exact_moments(weights, blocks, 3)

    masses = np.prod(weights[combinations], axis=1)
    probabilities = masses / masses.sum()
    counts = block_counts(combinations, blocks)

    if not np.isclose(z0, masses.sum(), atol=1e-10):
        raise RuntimeError("Osnovni normalizator nije prosao proveru.")

    if not np.allclose(
        means, probabilities @ counts, atol=1e-10
    ):
        raise RuntimeError("Momenti hipergrafskih blokova nisu ispravni.")

    phi = (counts - means) / scales
    brute_covariance = phi.T @ (probabilities[:, None] * phi)

    if not np.allclose(covariance, brute_covariance, atol=1e-10):
        raise RuntimeError("Ukrsteni momenti blokova nisu ispravni.")

    features = np.ones((len(combinations), 2, 3))
    features[:, :, 1] = phi
    features[:, :, 2] = phi * phi
    log_base = np.log(probabilities)

    objective = make_objective(
        features, phi, log_base, covariance, 0.1
    )
    point = np.array([0.03, -0.02, 0.01, -0.04, 0.02, 0.01])
    _, gradient, hessian = objective(point)

    step = 1e-5

    for index in range(len(point)):
        plus = point.copy()
        minus = point.copy()
        plus[index] += step
        minus[index] -= step

        finite_gradient = (
            objective(plus)[0] - objective(minus)[0]
        ) / (2.0 * step)

        finite_hessian_column = (
            objective(plus)[1] - objective(minus)[1]
        ) / (2.0 * step)

        if not np.isclose(
            finite_gradient, gradient[index], atol=2e-6, rtol=2e-5
        ):
            raise RuntimeError("Analiticki gradijent nije prosao proveru.")

        if not np.allclose(
            finite_hessian_column,
            hessian[:, index],
            atol=2e-5,
            rtol=2e-4,
        ):
            raise RuntimeError("Analiticki Hessian nije prosao proveru.")

    # Koherentna hipergrafska grana + pozitivna pomocna grana.
    coefficients = np.array([0.25, -0.15])
    amplitude = 1.0 + phi @ coefficients
    denominator = (
        1.0 + EPSILON + coefficients @ covariance @ coefficients
    )

    quantum_probabilities = (
        probabilities * (EPSILON + amplitude * amplitude) / denominator
    )

    if not np.isclose(quantum_probabilities.sum(), 1.0, atol=1e-12):
        raise RuntimeError("Amplitudna raspodela nije normalizovana.")

    width = 1 << (len(combinations) - 1).bit_length()
    state = np.zeros(2 * width, dtype=np.complex128)

    state[:len(combinations)] = (
        np.sqrt(probabilities) * amplitude / math.sqrt(denominator)
    )
    state[width:width + len(combinations)] = (
        np.sqrt(EPSILON * probabilities / denominator)
    )

    qubits = int(math.log2(len(state)))
    circuit = QuantumCircuit(qubits)
    circuit.append(StatePreparation(state), list(range(qubits)))

    actual = np.asarray(Statevector.from_instruction(circuit).data)
    actual_probabilities = (
        np.abs(actual[:len(combinations)]) ** 2
        + np.abs(actual[width:width + len(combinations)]) ** 2
    )

    if not np.allclose(
        actual_probabilities, quantum_probabilities, atol=1e-10
    ):
        raise RuntimeError("Qiskit provera amplituda nije prosla.")

    # Provera istog dekodera na malom prostoru sedmorki.
    small_weights = np.exp(np.linspace(-0.2, 0.2, 9))
    small_blocks = np.array([
        [1, 2, 3, 1, 2, 3, 0, 0, 0],
    ], dtype=np.int8)

    _, small_means, small_scales, _ = exact_moments(
        small_weights, small_blocks, 7
    )
    small_coefficients = np.array([0.3])

    decoded, optimum, examined = exhaustive_next(
        small_weights,
        small_blocks,
        small_means,
        small_scales,
        small_coefficients,
        EPSILON,
        MAX_RUN,
    )

    brute_best = -np.inf

    for combination in itertools.combinations(range(9), 7):
        if longest_run(combination) > MAX_RUN:
            continue

        row = np.asarray(combination, dtype=np.int64)[None, :]
        response = (
            block_counts(row, small_blocks)[0] - small_means
        ) / small_scales

        value = (
            np.prod(small_weights[row[0]])
            * (EPSILON + (1.0 + response @ small_coefficients) ** 2)
        )
        brute_best = max(brute_best, value)

    if (
        examined != math.comb(9, 7)
        or len(set(decoded.tolist())) != 7
        or longest_run(decoded) > MAX_RUN
        or not np.isclose(optimum, brute_best, rtol=1e-12, atol=1e-12)
    ):
        raise RuntimeError("NEXT dekoder nije prosao iscrpnu proveru.")


def choose_parameters(draws, train_end, test_start, all_blocks, weights):
    best = None
    counts = sorted({
        min(count, len(all_blocks)) for count in BLOCK_COUNTS
    })

    for block_count in counts:
        geometry = make_geometry(
            draws[:train_end],
            all_blocks[:block_count],
            weights=weights,
        )
        features, phi, log_base = stage_data(draws, geometry, train_end)

        train_x = features[:train_end - 1]
        train_phi = phi[1:train_end]
        train_log = log_base[1:train_end]

        validation_x = features[train_end - 1:test_start - 1]
        validation_phi = phi[train_end:test_start]
        validation_log = log_base[train_end:test_start]

        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje: blokovi={block_count}; "
                f"reg={regularization:g}.",
                flush=True,
            )

            theta = fit_amplitudes(
                train_x,
                train_phi,
                train_log,
                geometry.covariance,
                regularization,
            )

            validation_nll = float(amplitude_losses(
                theta,
                validation_x,
                validation_phi,
                validation_log,
                geometry.covariance,
            ).mean())

            if best is None or validation_nll < best["nll"]:
                best = {
                    "blocks": block_count,
                    "reg": regularization,
                    "nll": validation_nll,
                }

    return best


def process_csv(path):
    print()
    print("CSV:", path.name, flush=True)

    draws = read_csv(path)
    train_end = int(len(draws) * TRAIN_FRACTION)
    test_start = int(len(draws) * TEST_START_FRACTION)

    print("Ucenje hipergrafskih blokova.", flush=True)
    training_weights = fit_base(draws[:train_end])
    all_blocks = learn_blocks(draws[:train_end], training_weights)

    selected = choose_parameters(
        draws,
        train_end,
        test_start,
        all_blocks,
        training_weights,
    )

    blocks = all_blocks[:selected["blocks"]]

    print(
        f"Validacija NLL: {selected['nll']:.6f}"
        f" | blokovi: {selected['blocks']}"
        f" | reg: {selected['reg']:g}",
        flush=True,
    )

    # Struktura blokova je izabrana pre testa i ostaje zamrznuta.
    print("Ucenje modela za test.", flush=True)
    test_geometry = make_geometry(draws[:test_start], blocks)
    features, phi, log_base = stage_data(
        draws, test_geometry, test_start
    )

    test_theta = fit_amplitudes(
        features[:test_start - 1],
        phi[1:test_start],
        log_base[1:test_start],
        test_geometry.covariance,
        selected["reg"],
    )

    test_nll = float(amplitude_losses(
        test_theta,
        features[test_start - 1:-1],
        phi[test_start:],
        log_base[test_start:],
        test_geometry.covariance,
    ).mean())

    print(f"Test NLL: {test_nll:.6f}", flush=True)

    # Test rezultat ne menja prethodno izabrane parametre.
    print(
        "Zavrsno ucenje: svi istorijski prelazi, "
        "ukljucujuci poslednje kolo.",
        flush=True,
    )

    geometry = make_geometry(draws, blocks)
    features, phi, log_base = stage_data(draws, geometry, len(draws))

    theta = fit_amplitudes(
        features[:-1],
        phi[1:],
        log_base[1:],
        geometry.covariance,
        selected["reg"],
    )

    # Poslednji ulaz koristi poslednji red i predvidja naredno kolo.
    coefficients = np.sum(features[-1] * theta, axis=1)

    denominator = float(
        1.0 + EPSILON
        + coefficients @ geometry.covariance @ coefficients
    )

    if denominator <= 0.0 or not np.isfinite(denominator):
        raise RuntimeError("NEXT normalizator nije ispravan.")

    print(
        f"Pretraga NEXT: svih {math.comb(N, K)} kombinacija.",
        flush=True,
    )

    prediction, numerator, examined = exhaustive_next(
        geometry.weights,
        geometry.blocks,
        geometry.means,
        geometry.scales,
        coefficients,
        EPSILON,
        MAX_RUN,
    )

    if (
        examined != math.comb(N, K)
        or len(set(prediction.tolist())) != K
        or np.any(prediction < 0)
        or np.any(prediction >= N)
        or longest_run(prediction) > MAX_RUN
        or not np.isfinite(numerator)
        or numerator <= 0.0
    ):
        raise RuntimeError("NEXT pretraga nije prosla zavrsnu proveru.")

    # Nezavisna provera vrednosti odabrane sedmorke.
    response = (
        block_counts(prediction[None, :], blocks)[0] - geometry.means
    ) / geometry.scales

    checked_numerator = (
        np.prod(geometry.weights[prediction])
        * (EPSILON + (1.0 + response @ coefficients) ** 2)
    )

    if not np.isclose(
        numerator, checked_numerator, rtol=1e-11, atol=1e-12
    ):
        raise RuntimeError("NEXT vrednost nije pravilno izracunata.")

    probability = numerator / (geometry.z0 * denominator)

    if not (0.0 < probability <= 1.0 + 1e-12):
        raise RuntimeError("NEXT verovatnoca je neispravna.")

    final_prediction = (prediction + 1).tolist()
    last_draw = (draws[-1] + 1).tolist()

    print("Poslednje kolo:", last_draw)
    print("NEXT:", final_prediction, flush=True)

    if final_prediction == last_draw:
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.")

    if DETAILS:
        print("NEXT verovatnoca:", f"{probability:.10g}")
        print("Uceni hipergrafski blokovi:")

        for index, membership in enumerate(blocks, start=1):
            groups = [
                (np.flatnonzero(membership == group) + 1).tolist()
                for group in (1, 2, 3)
            ]
            print(index, groups)

        print("NEXT amplitudni koeficijenti:", coefficients.tolist())

    return {
        "path": path,
        "draws": draws,
        "prediction": final_prediction,
        "probability": float(probability),
    }


def main():
    set_num_threads(min(4, get_num_threads()))

    print("Quantum Hypergraph V1: uceni tripartitni blokovi.")
    print("Interferencija amplituda; tacna normalizacija sedmorke.")
    print("Ucenje i iscrpna NEXT pretraga: klasicni.")
    print("Bez slucajnog generisanja; najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    internal_checks()
    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            result = process_csv(path)

            for previous in results:
                if result["prediction"] == previous["prediction"]:
                    same = np.array_equal(
                        result["draws"], previous["draws"]
                    )
                    print(
                        "PROVERA: isti NEXT za",
                        previous["path"].name,
                        "i",
                        path.name,
                    )
                    print(
                        "CSV sadrzaji su",
                        "isti." if same else "razliciti.",
                    )

            results.append(result)

        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.")
            return 130
        except Exception as exc:
            failed = True
            print("STOP za ovaj CSV:", exc, flush=True)
        finally:
            gc.collect()

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        print("Obrada prekinuta korisnickim zahtevom.")
        sys.exit(130)
    except Exception as exc:
        print("STOP:", exc)
        sys.exit(1)



"""
Quantum Hypergraph V1: uceni tripartitni blokovi.
Interferencija amplituda; tacna normalizacija sedmorke.
Ucenje i iscrpna NEXT pretraga: klasicni.
Bez slucajnog generisanja; najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4732_k97.csv
Ucenje hipergrafskih blokova.
Ucenje: blokovi=3; reg=0.1.
Ucenje: blokovi=3; reg=0.01.
Ucenje: blokovi=6; reg=0.1.
Ucenje: blokovi=6; reg=0.01.
Validacija NLL: 16.544939 | blokovi: 3 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.550881
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
Pretraga NEXT: svih 15380937 kombinacija.
Poslednje kolo: [2, 7, 19, 24, 31, 34, 38]
NEXT: [5, 11, 16, 22, 26, 32, 33]

CSV: loto7_4732_k97_loto_2988.csv
Ucenje hipergrafskih blokova.
Ucenje: blokovi=3; reg=0.1.
Ucenje: blokovi=3; reg=0.01.
Ucenje: blokovi=6; reg=0.1.
Ucenje: blokovi=6; reg=0.01.
Validacija NLL: 16.569009 | blokovi: 3 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.564324
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
Pretraga NEXT: svih 15380937 kombinacija.
Poslednje kolo: [8, 13, 27, 29, 30, 33, 38]
NEXT: [5, 8, 10, 22, 23, 28, 38]

CSV: loto7_4732_k97_loto_plus_1744.csv
Ucenje hipergrafskih blokova.
Ucenje: blokovi=3; reg=0.1.
Ucenje: blokovi=3; reg=0.01.
Ucenje: blokovi=6; reg=0.1.
Ucenje: blokovi=6; reg=0.01.
Validacija NLL: 16.586699 | blokovi: 3 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.561930
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
Pretraga NEXT: svih 15380937 kombinacija.
Poslednje kolo: [2, 7, 19, 24, 31, 34, 38]
NEXT: [3, 7, 9, 13, 14, 33, 38]
"""



"""
Andrewa Krapivina - hipergrafovi. 

Razlaganje hipergrafova: omogućava predstavljanje odnosa koji obuhvataju više članova istovremeno. 

Učiti vremenski promenljive interakcije trojki i većih grupa brojeva, uz deljenje parametara između srodnih grupa.  
To bi moglo obuhvatiti zavisnosti koje pojedinačni i parni faktori propuštaju, bez zasebnog parametra za svaku sedmorku.

Učeni hipergrafski blokovi koji predstavljaju zajedničko pojavljivanje trojki brojeva. 
Njihov doprinos raspodeli naredne sedmorke zavisi od prethodnih kola. 

Model koristi amplitude hipergrafskih blokova, pa moze da uči i pojačavanje i slabljenje njihovog zajedničkog doprinosa. 

Adaptacija ideje potpunih tripartitnih blokova iz rada o hipergrafovima. 
Model uči zajedničke doprinose trojki i njihove vremenske promene.
"""
