from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, pi, sin, sqrt
from typing import Any

import numpy as np

from .models import SlabInput


@dataclass
class SolveResult:
    points: dict[str, Any]
    rows: list[dict[str, Any]]

    def row_by_marker(self, marker: str) -> dict[str, Any]:
        for row in self.rows:
            if row["marker"] == marker:
                return row
        raise KeyError(marker)

    def first_row(self, branch: str, stage: str) -> dict[str, Any]:
        for row in self.rows:
            if row["branch"] == branch and row["stage"] == stage:
                return row
        raise KeyError(f"{branch}:{stage}")


@dataclass(frozen=True)
class YieldLineParameters:
    q_y_l: float
    n: float
    aspect_ratio: float
    mu: float
    m_long: float
    m_short: float
    m_negative_long: float
    m_negative_short: float
    long_direction: str
    short_direction: str
    boundary_condition: str
    formula: str
    mechanism_note: str
    negative_mobilization: float
    rotational_fixity_ratio: float
    rotational_spring_k_theta: float


@dataclass(frozen=True)
class Stage2MultimodeModel:
    branch: str
    D: float
    E_equivalent: float
    membrane_E_equivalent: float
    inertia_ratio: float
    membrane_axial_over_gross: float
    material_model: str
    modes: tuple[tuple[int, int], ...]
    quadrature_order: int
    bending_stiffness: np.ndarray
    load_vector: np.ndarray
    center_vector: np.ndarray
    membrane_basis: np.ndarray
    membrane_h_inv: np.ndarray
    weights: np.ndarray
    wx_basis: np.ndarray
    wy_basis: np.ndarray
    nu: float
    membrane_factor: float
    boundary_basis: str


STAGE2_CRACKED_BENDING_SCALE = 0.55
STAGE2_TENSION_STIFFENING_CONCRETE_SHARE = 0.015
TMA_BOND_GAIN_MIN = 0.20
TMA_BOND_GAIN_SCALE = 12.25
TMA_BOND_DIAMETER_EXPONENT = 5.30
TMA_BOND_SPACING_EXPONENT = 0.10


@dataclass(frozen=True)
class Stage2MultimodePoint:
    q: float
    amplitudes: np.ndarray
    w_absolute: float
    residual: float
    iterations: int


@dataclass(frozen=True)
class Stage2BranchPath:
    model: Stage2MultimodeModel
    points: list[Stage2MultimodePoint]
    w_reference: float
    max_residual: float
    max_iterations: int


def flexural_rigidity(spec: SlabInput, factor: float = 1.0) -> float:
    g = spec.geometry
    c = spec.concrete
    return factor * c.Ec * g.h**3 / (12.0 * (1.0 - c.nu**2))


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _rotational_fixity_ratio(spec: SlabInput) -> float:
    if spec.boundary.condition != "rotation_restrained":
        return 0.0
    return _clamp(float(spec.boundary.rotational_fixity_ratio), 0.0, 0.98)


def _rotational_spring_stiffness(spec: SlabInput, D: float) -> float:
    if spec.boundary.condition != "rotation_restrained":
        return 0.0
    if spec.boundary.rotational_spring_kNm_per_m_per_rad is not None:
        return max(0.0, spec.boundary.rotational_spring_kNm_per_m_per_rad * 1000.0)
    fixity = _rotational_fixity_ratio(spec)
    if fixity <= 0.0:
        return 0.0
    return fixity / max(1.0 - fixity, 1.0e-12) * D / spec.geometry.short_span


def navier_midspan_coeff(
    L: float, l: float, D: float, terms: int, nu: float | None = None
) -> float:
    del nu
    coeff = 0.0
    max_term = max(1, int(terms))
    for m in range(1, max_term + 1, 2):
        for n in range(1, max_term + 1, 2):
            sx = 1.0 if (m % 4) == 1 else -1.0
            sy = 1.0 if (n % 4) == 1 else -1.0
            denom = m * n * ((m / L) ** 2 + (n / l) ** 2) ** 2
            coeff += sx * sy / denom
    return 16.0 * coeff / (pi**6 * D)


def stress_per_uniform_load(spec: SlabInput) -> float:
    g = spec.geometry
    c = spec.concrete
    den = (1.0 / g.L**2 + 1.0 / g.l**2) ** 2
    mx_per_q = 16.0 / pi**4 * (1.0 / g.L**2 + c.nu / g.l**2) / den
    my_per_q = 16.0 / pi**4 * (c.nu / g.L**2 + 1.0 / g.l**2) / den
    return 6.0 * max(abs(mx_per_q), abs(my_per_q)) / g.h**2


def _clamped_mode_indices() -> tuple[tuple[int, int], ...]:
    return tuple((i, j) for i in range(3) for j in range(3))


def _poly_terms(value: float) -> tuple[float, float, float]:
    return (1.0, value, 0.5 * (3.0 * value**2 - 1.0))


def _poly_terms_d1(value: float) -> tuple[float, float, float]:
    return (0.0, 1.0, 3.0 * value)


def _poly_terms_d2(value: float) -> tuple[float, float, float]:
    return (0.0, 0.0, 3.0)


def _clamped_shape_1d(value: float, order: int, scale: float) -> tuple[float, float, float]:
    envelope = (1.0 - value**2) ** 2
    envelope_d1 = -4.0 * value * (1.0 - value**2)
    envelope_d2 = -4.0 + 12.0 * value**2
    p = _poly_terms(value)[order]
    p_d1 = _poly_terms_d1(value)[order]
    p_d2 = _poly_terms_d2(value)[order]
    value_0 = envelope * p
    value_1 = (envelope_d1 * p + envelope * p_d1) * scale
    value_2 = (envelope_d2 * p + 2.0 * envelope_d1 * p_d1 + envelope * p_d2) * scale**2
    return value_0, value_1, value_2


def _clamped_basis_values(
    x: float, y: float, L: float, l: float, i: int, j: int
) -> tuple[float, float, float, float, float, float]:
    xi = 2.0 * x / L - 1.0
    eta = 2.0 * y / l - 1.0
    px, px1, px2 = _clamped_shape_1d(xi, i, 2.0 / L)
    py, py1, py2 = _clamped_shape_1d(eta, j, 2.0 / l)
    phi = px * py
    phi_x = px1 * py
    phi_y = px * py1
    phi_xx = px2 * py
    phi_yy = px * py2
    phi_xy = px1 * py1
    return phi, phi_x, phi_y, phi_xx, phi_yy, phi_xy


def _sin_basis_values(
    x: float, y: float, L: float, l: float, m: int, n: int
) -> tuple[float, float, float, float, float, float]:
    mx = m * pi * x / L
    ny = n * pi * y / l
    sin_x = sin(mx)
    cos_x = cos(mx)
    sin_y = sin(ny)
    cos_y = cos(ny)
    px = m * pi / L
    py = n * pi / l
    phi = sin_x * sin_y
    phi_x = px * cos_x * sin_y
    phi_y = py * sin_x * cos_y
    phi_xx = -(px**2) * phi
    phi_yy = -(py**2) * phi
    phi_xy = px * py * cos_x * cos_y
    return phi, phi_x, phi_y, phi_xx, phi_yy, phi_xy


def _linear_rotation_spring_ritz_solution(spec: SlabInput, D: float) -> dict[str, Any]:
    g = spec.geometry
    c = spec.concrete
    modes = _stage2_modes()
    quadrature_order = max(9, min(15, spec.calculation.stage1_terms))
    gauss_x, weights_x = np.polynomial.legendre.leggauss(quadrature_order)
    gauss_y, weights_y = np.polynomial.legendre.leggauss(quadrature_order)
    xs = 0.5 * g.L * (gauss_x + 1.0)
    ys = 0.5 * g.l * (gauss_y + 1.0)
    wx = 0.5 * g.L * weights_x
    wy = 0.5 * g.l * weights_y

    n_modes = len(modes)
    stiffness = np.zeros((n_modes, n_modes), dtype=float)
    load = np.zeros(n_modes, dtype=float)
    center = np.zeros(n_modes, dtype=float)
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str]] = []

    for mode_idx, (m, n) in enumerate(modes):
        center[mode_idx] = _sin_basis_values(g.L / 2.0, g.l / 2.0, g.L, g.l, m, n)[0]

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            weight = float(wx[ix] * wy[iy])
            phi = np.zeros(n_modes, dtype=float)
            curv = np.zeros((n_modes, 3), dtype=float)
            for mode_idx, (m, n) in enumerate(modes):
                values = _sin_basis_values(float(x), float(y), g.L, g.l, m, n)
                phi[mode_idx] = values[0]
                curv[mode_idx, 0] = values[3]
                curv[mode_idx, 1] = values[4]
                curv[mode_idx, 2] = values[5]
            load += weight * phi
            metric = (
                curv[:, 0][:, None] * curv[:, 0][None, :]
                + curv[:, 1][:, None] * curv[:, 1][None, :]
                + c.nu
                * (
                    curv[:, 0][:, None] * curv[:, 1][None, :]
                    + curv[:, 1][:, None] * curv[:, 0][None, :]
                )
                + 2.0
                * (1.0 - c.nu)
                * curv[:, 2][:, None]
                * curv[:, 2][None, :]
            )
            stiffness += D * weight * metric
            samples.append(
                (
                    curv[:, 0].copy(),
                    curv[:, 1].copy(),
                    np.zeros(n_modes, dtype=float),
                    np.zeros(n_modes, dtype=float),
                    "field",
                    "bottom",
                )
            )

    k_theta = _rotational_spring_stiffness(spec, D)
    for s, w_s in zip(gauss_x, weights_x):
        edge_samples = [
            (0.5 * g.L * (s + 1.0), 0.0, "edge_y0", 0.5 * g.L * w_s, "y"),
            (0.5 * g.L * (s + 1.0), g.l, "edge_yL", 0.5 * g.L * w_s, "y"),
            (0.0, 0.5 * g.l * (s + 1.0), "edge_x0", 0.5 * g.l * w_s, "x"),
            (g.L, 0.5 * g.l * (s + 1.0), "edge_xL", 0.5 * g.l * w_s, "x"),
        ]
        for x, y, edge, weight, normal in edge_samples:
            if edge not in spec.boundary.rotation_edges:
                continue
            slope = np.zeros(n_modes, dtype=float)
            curv = np.zeros((n_modes, 3), dtype=float)
            for mode_idx, (m, n) in enumerate(modes):
                values = _sin_basis_values(float(x), float(y), g.L, g.l, m, n)
                slope[mode_idx] = values[1] if normal == "x" else values[2]
                curv[mode_idx, 0] = values[3]
                curv[mode_idx, 1] = values[4]
                curv[mode_idx, 2] = values[5]
            stiffness += k_theta * float(weight) * slope[:, None] * slope[None, :]
            if normal == "x":
                samples.append(
                    (
                        curv[:, 0].copy(),
                        curv[:, 1].copy(),
                        slope.copy(),
                        np.zeros(n_modes, dtype=float),
                        edge,
                        "top",
                    )
                )
            else:
                samples.append(
                    (
                        curv[:, 0].copy(),
                        curv[:, 1].copy(),
                        np.zeros(n_modes, dtype=float),
                        slope.copy(),
                        edge,
                        "top",
                    )
                )

    amplitudes_per_q = np.linalg.solve(stiffness, load)
    w_per_q = float(center @ amplitudes_per_q)
    stress_candidates: list[tuple[float, str, str]] = []
    for curv_x, curv_y, slope_x, slope_y, region, surface_hint in samples:
        kx = float(curv_x @ amplitudes_per_q)
        ky = float(curv_y @ amplitudes_per_q)
        mx = -D * (kx + c.nu * ky)
        my = -D * (ky + c.nu * kx)
        if region.startswith("edge_x"):
            mx += k_theta * float(slope_x @ amplitudes_per_q)
        if region.startswith("edge_y"):
            my += k_theta * float(slope_y @ amplitudes_per_q)
        stress = 6.0 * max(abs(mx), abs(my)) / g.h**2
        surface = surface_hint if region.startswith("edge") else "bottom"
        stress_candidates.append((stress, region, surface))
    stress_per_q, region, surface = max(stress_candidates, key=lambda item: item[0])
    return {
        "w_per_q": w_per_q,
        "stress_per_q": stress_per_q,
        "crack_region": region,
        "crack_surface": surface,
        "modes": modes,
        "quadrature_order": quadrature_order,
        "k_theta": k_theta,
    }


def _linear_clamped_ritz_solution(spec: SlabInput, D: float) -> dict[str, Any]:
    g = spec.geometry
    c = spec.concrete
    modes = _clamped_mode_indices()
    quadrature_order = max(9, spec.calculation.stage1_terms)
    gauss_x, weights_x = np.polynomial.legendre.leggauss(quadrature_order)
    gauss_y, weights_y = np.polynomial.legendre.leggauss(quadrature_order)
    xs = 0.5 * g.L * (gauss_x + 1.0)
    ys = 0.5 * g.l * (gauss_y + 1.0)
    wx = 0.5 * g.L * weights_x
    wy = 0.5 * g.l * weights_y

    n_modes = len(modes)
    stiffness = np.zeros((n_modes, n_modes), dtype=float)
    load = np.zeros(n_modes, dtype=float)
    center = np.zeros(n_modes, dtype=float)
    samples: list[tuple[np.ndarray, np.ndarray, float, str, str]] = []

    for mode_idx, (i, j) in enumerate(modes):
        center[mode_idx] = _clamped_basis_values(
            g.L / 2.0, g.l / 2.0, g.L, g.l, i, j
        )[0]

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            weight = float(wx[ix] * wy[iy])
            phi = np.zeros(n_modes, dtype=float)
            curv = np.zeros((n_modes, 3), dtype=float)
            for mode_idx, (i, j) in enumerate(modes):
                values = _clamped_basis_values(float(x), float(y), g.L, g.l, i, j)
                phi[mode_idx] = values[0]
                curv[mode_idx, 0] = values[3]
                curv[mode_idx, 1] = values[4]
                curv[mode_idx, 2] = values[5]
            load += weight * phi
            metric = (
                curv[:, 0][:, None] * curv[:, 0][None, :]
                + curv[:, 1][:, None] * curv[:, 1][None, :]
                + c.nu
                * (
                    curv[:, 0][:, None] * curv[:, 1][None, :]
                    + curv[:, 1][:, None] * curv[:, 0][None, :]
                )
                + 2.0
                * (1.0 - c.nu)
                * curv[:, 2][:, None]
                * curv[:, 2][None, :]
            )
            stiffness += D * weight * metric
            samples.append((curv[:, 0].copy(), curv[:, 1].copy(), weight, "field", "bottom"))

    # Include edge samples because fixed edges commonly govern first cracking
    # through hogging moments and top-surface tension.
    for s, w_s in zip(gauss_x, weights_x):
        for x, y, edge, weight in [
            (0.5 * g.L * (s + 1.0), 0.0, "edge_y0", 0.5 * g.L * w_s),
            (0.5 * g.L * (s + 1.0), g.l, "edge_yL", 0.5 * g.L * w_s),
            (0.0, 0.5 * g.l * (s + 1.0), "edge_x0", 0.5 * g.l * w_s),
            (g.L, 0.5 * g.l * (s + 1.0), "edge_xL", 0.5 * g.l * w_s),
        ]:
            del weight
            curv = np.zeros((n_modes, 3), dtype=float)
            for mode_idx, (i, j) in enumerate(modes):
                values = _clamped_basis_values(float(x), float(y), g.L, g.l, i, j)
                curv[mode_idx, 0] = values[3]
                curv[mode_idx, 1] = values[4]
                curv[mode_idx, 2] = values[5]
            samples.append((curv[:, 0].copy(), curv[:, 1].copy(), 0.0, edge, "top"))

    amplitudes_per_q = np.linalg.solve(stiffness, load)
    w_per_q = float(center @ amplitudes_per_q)
    stress_candidates: list[tuple[float, str, str]] = []
    for curv_x, curv_y, _weight, region, surface_hint in samples:
        kx = float(curv_x @ amplitudes_per_q)
        ky = float(curv_y @ amplitudes_per_q)
        mx = -D * (kx + c.nu * ky)
        my = -D * (ky + c.nu * kx)
        stress_bottom = 6.0 * max(abs(mx), abs(my)) / g.h**2
        stress_top = stress_bottom
        surface = surface_hint if region.startswith("edge") else "bottom"
        stress_candidates.append((max(stress_bottom, stress_top), region, surface))
    stress_per_q, region, surface = max(stress_candidates, key=lambda item: item[0])
    return {
        "w_per_q": w_per_q,
        "stress_per_q": stress_per_q,
        "crack_region": region,
        "crack_surface": surface,
        "modes": modes,
        "quadrature_order": quadrature_order,
    }


def point_a(spec: SlabInput, Dg: float) -> tuple[float, float]:
    if spec.boundary.condition == "rotation_restrained":
        solution = _linear_clamped_ritz_solution(spec, Dg)
        q_a = spec.concrete.ft / solution["stress_per_q"]
        w_a = solution["w_per_q"] * q_a
        return q_a, w_a
    q_a = spec.concrete.ft / stress_per_uniform_load(spec)
    w_a = navier_midspan_coeff(
        spec.geometry.L, spec.geometry.l, Dg, spec.calculation.stage1_terms
    ) * q_a
    return q_a, w_a


def moment_capacity_per_m(
    spec: SlabInput, direction: str, sign: str = "positive"
) -> float:
    g = spec.geometry
    c = spec.concrete
    r = spec.reinforcement
    if sign == "negative":
        area = r.area_x_top_per_m if direction == "x" else r.area_y_top_per_m
    else:
        area = r.area_x_per_m if direction == "x" else r.area_y_per_m
    tensile_force = area * r.fy
    block_depth = tensile_force / (0.85 * c.fc)
    block_depth = min(block_depth, 0.8 * g.effective_depth)
    lever_arm = max(g.effective_depth - 0.5 * block_depth, 0.1 * g.h)
    return tensile_force * lever_arm


def yield_line_load(spec: SlabInput) -> float:
    params = yield_line_parameters(spec)
    work_factor = max(spec.loading.work_factor, 1.0e-12)
    return params.q_y_l / work_factor


def yield_line_parameters(spec: SlabInput) -> YieldLineParameters:
    g = spec.geometry
    m_x = moment_capacity_per_m(spec, "x", "positive")
    m_y = moment_capacity_per_m(spec, "y", "positive")
    m_x_neg = moment_capacity_per_m(spec, "x", "negative")
    m_y_neg = moment_capacity_per_m(spec, "y", "negative")
    if g.L >= g.l:
        long_span = g.L
        short_span = g.l
        m_long = m_x
        m_short = m_y
        m_negative_long = m_x_neg
        m_negative_short = m_y_neg
        long_direction = "x"
        short_direction = "y"
    else:
        long_span = g.l
        short_span = g.L
        m_long = m_y
        m_short = m_x
        m_negative_long = m_y_neg
        m_negative_short = m_x_neg
        long_direction = "y"
        short_direction = "x"

    if long_span <= 0.0 or short_span <= 0.0:
        raise ValueError("Yield-line geometry requires positive spans")
    if m_long <= 0.0 or m_short <= 0.0:
        raise ValueError("Yield-line calculation requires positive moment capacities")

    aspect_ratio = long_span / short_span
    mu = m_short / m_long
    n_raw = (sqrt(1.0 + 3.0 * mu * aspect_ratio**2) - 1.0) / (
        2.0 * mu * aspect_ratio**2
    )
    n = max(1.0e-12, min(0.5, n_raw))
    denominator = short_span**2 * (3.0 - 2.0 * n)
    if denominator <= 0.0:
        raise ValueError("Invalid yield-line geometry produced non-positive work term")
    q_simple = (
        12.0
        * (2.0 * m_short + m_long / (n * aspect_ratio**2))
        / denominator
    )
    fixity = _rotational_fixity_ratio(spec)
    k_theta = _rotational_spring_stiffness(spec, flexural_rigidity(spec))
    negative_mobilization = 0.0
    if spec.boundary.condition == "rotation_restrained":
        # Partially rotationally restrained edges mobilize only a fraction
        # of the available hogging yield-line work. This keeps the same
        # interior Johansen mechanism but avoids treating a rotationally
        # restrained test fixture as a fully clamped boundary.
        q_edge = 8.0 * (
            m_negative_short / short_span**2
            + m_negative_long / long_span**2
        )
        negative_mobilization = fixity
        q_y_l = q_simple + negative_mobilization * q_edge
        formula = "johansen_rectangular_partial_rotational_restraint_virtual_work"
        mechanism_note = (
            "partial rotational restraint mobilizes a shared fraction of "
            "top-reinforcement negative yield-line work; horizontal "
            "restraint/CMA is not included"
        )
    else:
        q_y_l = q_simple
        formula = "johansen_rectangular_simply_supported_virtual_work"
        mechanism_note = (
            "n is the yield-line position normalized by the long span; "
            "0 < n <= 0.5"
        )
    return YieldLineParameters(
        q_y_l=q_y_l,
        n=n,
        aspect_ratio=aspect_ratio,
        mu=mu,
        m_long=m_long,
        m_short=m_short,
        m_negative_long=m_negative_long,
        m_negative_short=m_negative_short,
        long_direction=long_direction,
        short_direction=short_direction,
        boundary_condition=spec.boundary.condition,
        formula=formula,
        mechanism_note=mechanism_note,
        negative_mobilization=negative_mobilization,
        rotational_fixity_ratio=fixity,
        rotational_spring_k_theta=k_theta,
    )


def _yield_line_n(spec: SlabInput) -> float:
    return yield_line_parameters(spec).n


def _gross_inertia_per_m(spec: SlabInput) -> float:
    return spec.geometry.h**3 / 12.0


def _mean_reinforcement_area_per_m(spec: SlabInput) -> float:
    r = spec.reinforcement
    return 0.5 * (r.area_x_per_m + r.area_y_per_m)


def _mean_bar_diameter(spec: SlabInput) -> float:
    r = spec.reinforcement
    return 0.5 * (r.dia_x + r.dia_y)


def _mean_bar_spacing(spec: SlabInput) -> float:
    r = spec.reinforcement
    return 0.5 * (r.spacing_x + r.spacing_y)


def _mean_reinforcement_ratio(spec: SlabInput) -> float:
    g = spec.geometry
    return _mean_reinforcement_area_per_m(spec) / max(g.effective_depth, 1.0e-12)


def _cracked_transformed_inertia_per_m(spec: SlabInput) -> float:
    g = spec.geometry
    c = spec.concrete
    r = spec.reinforcement
    as_mean = _mean_reinforcement_area_per_m(spec)
    if as_mean <= 0.0:
        return _gross_inertia_per_m(spec)
    modular_ratio = r.Es / c.Ec
    transformed_area = modular_ratio * as_mean
    d = g.effective_depth
    neutral_axis = -transformed_area + sqrt(
        transformed_area**2 + 2.0 * transformed_area * d
    )
    neutral_axis = max(0.001 * g.h, min(neutral_axis, 0.95 * g.h))
    inertia = neutral_axis**3 / 3.0 + transformed_area * (d - neutral_axis) ** 2
    return max(1.0e-12, min(inertia, _gross_inertia_per_m(spec)))


def _stage2_branch_material(
    spec: SlabInput, branch: str
) -> tuple[float, float, float, float, float, float, str]:
    ig = _gross_inertia_per_m(spec)
    gross_membrane_axial = spec.concrete.Ec * spec.geometry.h
    if branch == "uncracked":
        inertia = ig
        bending_ratio = 1.0
        membrane_axial = gross_membrane_axial
        material_model = "gross_elastic"
    elif branch == "cracked":
        transformed = _cracked_transformed_inertia_per_m(spec)
        inertia = max(1.0e-12, transformed * STAGE2_CRACKED_BENDING_SCALE)
        bending_ratio = inertia / ig
        steel_axial = _mean_reinforcement_area_per_m(spec) * spec.reinforcement.Es
        residual_concrete = (
            STAGE2_TENSION_STIFFENING_CONCRETE_SHARE * gross_membrane_axial
        )
        membrane_axial = max(steel_axial + residual_concrete, 1.0e-12)
        material_model = "tension_stiffened_rc"
    else:
        raise ValueError(f"Unknown Stage 2 branch: {branch}")
    ratio = bending_ratio
    e_equivalent = spec.concrete.Ec * ratio
    membrane_e_equivalent = membrane_axial / spec.geometry.h
    membrane_axial_over_gross = membrane_axial / gross_membrane_axial
    d_equivalent = e_equivalent * spec.geometry.h**3 / (
        12.0 * (1.0 - spec.concrete.nu**2)
    )
    membrane_factor = membrane_axial / (2.0 * (1.0 - spec.concrete.nu**2))
    return (
        e_equivalent,
        d_equivalent,
        ratio,
        membrane_e_equivalent,
        membrane_axial_over_gross,
        membrane_factor,
        material_model,
    )


def _stage2_metric(a: np.ndarray, b: np.ndarray, nu: float) -> np.ndarray:
    return (
        a[..., 0] * b[..., 0]
        + a[..., 1] * b[..., 1]
        + nu * (a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0])
        + 0.5 * (1.0 - nu) * a[..., 2] * b[..., 2]
    )


def _stage2_modes() -> tuple[tuple[int, int], ...]:
    odd = (1, 3, 5)
    return tuple((m, n) for m in odd for n in odd)


def _stage2_multimode_model(
    spec: SlabInput, branch: str, quadrature_order: int = 9
) -> Stage2MultimodeModel:
    g = spec.geometry
    c = spec.concrete
    if spec.boundary.condition == "rotation_restrained":
        modes = _stage2_modes()
        boundary_basis = "elastic_rotational_spring_sin_sin_3x3_odd"
    else:
        modes = _stage2_modes()
        boundary_basis = "sin_sin_3x3_odd"
    membrane_modes = _stage2_modes()
    (
        e_equivalent,
        d_equivalent,
        inertia_ratio,
        membrane_e_equivalent,
        membrane_axial_over_gross,
        membrane_factor,
        material_model,
    ) = _stage2_branch_material(spec, branch)

    gauss_x, weights_x = np.polynomial.legendre.leggauss(quadrature_order)
    gauss_y, weights_y = np.polynomial.legendre.leggauss(quadrature_order)
    xs = 0.5 * g.L * (gauss_x + 1.0)
    ys = 0.5 * g.l * (gauss_y + 1.0)
    wx = 0.5 * g.L * weights_x
    wy = 0.5 * g.l * weights_y

    points: list[tuple[float, float, float]] = []
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            points.append((float(x), float(y), float(wx[ix] * wy[iy])))

    n_points = len(points)
    n_modes = len(modes)
    weights = np.array([p[2] for p in points], dtype=float)
    phi = np.zeros((n_points, n_modes), dtype=float)
    wx_basis = np.zeros_like(phi)
    wy_basis = np.zeros_like(phi)
    curvature = np.zeros((n_points, n_modes, 3), dtype=float)
    membrane_basis = np.zeros((2 * n_modes, n_points, 3), dtype=float)
    load_accumulator = np.zeros(n_modes, dtype=float)

    for p_idx, (x, y, _weight) in enumerate(points):
        for mode_idx, (m, n) in enumerate(modes):
            values = _sin_basis_values(float(x), float(y), g.L, g.l, m, n)
            phi_value, phi_x, phi_y, phi_xx, phi_yy, phi_xy = values
            phi[p_idx, mode_idx] = phi_value
            wx_basis[p_idx, mode_idx] = phi_x
            wy_basis[p_idx, mode_idx] = phi_y
            curvature[p_idx, mode_idx, 0] = phi_xx
            curvature[p_idx, mode_idx, 1] = phi_yy
            curvature[p_idx, mode_idx, 2] = phi_xy
            load_accumulator[mode_idx] += _weight * phi[p_idx, mode_idx]

        for mode_idx, (m_mem, n_mem) in enumerate(membrane_modes):
            mx = m_mem * pi * x / g.L
            ny = n_mem * pi * y / g.l
            sin_x = sin(mx)
            cos_x = cos(mx)
            sin_y = sin(ny)
            cos_y = cos(ny)
            px = m_mem * pi / g.L
            py = n_mem * pi / g.l
            membrane_basis[mode_idx, p_idx, 0] = -px * sin_x * sin_y
            membrane_basis[mode_idx, p_idx, 2] = py * cos_x * cos_y
            membrane_basis[n_modes + mode_idx, p_idx, 1] = -py * sin_x * sin_y
            membrane_basis[n_modes + mode_idx, p_idx, 2] = px * cos_x * cos_y

    bending_metric = (
        curvature[:, :, 0][:, :, None] * curvature[:, :, 0][:, None, :]
        + curvature[:, :, 1][:, :, None] * curvature[:, :, 1][:, None, :]
        + c.nu
        * (
            curvature[:, :, 0][:, :, None] * curvature[:, :, 1][:, None, :]
            + curvature[:, :, 1][:, :, None] * curvature[:, :, 0][:, None, :]
        )
        + 2.0
        * (1.0 - c.nu)
        * curvature[:, :, 2][:, :, None]
        * curvature[:, :, 2][:, None, :]
    )
    bending_stiffness = d_equivalent * np.einsum("p,pij->ij", weights, bending_metric)
    k_theta = _rotational_spring_stiffness(spec, d_equivalent)
    if k_theta > 0.0:
        edge_stiffness = np.zeros_like(bending_stiffness)
        for s, w_s in zip(gauss_x, weights_x):
            edge_samples = [
                (0.5 * g.L * (s + 1.0), 0.0, "edge_y0", 0.5 * g.L * w_s, "y"),
                (0.5 * g.L * (s + 1.0), g.l, "edge_yL", 0.5 * g.L * w_s, "y"),
                (0.0, 0.5 * g.l * (s + 1.0), "edge_x0", 0.5 * g.l * w_s, "x"),
                (g.L, 0.5 * g.l * (s + 1.0), "edge_xL", 0.5 * g.l * w_s, "x"),
            ]
            for x, y, edge, weight, normal in edge_samples:
                if edge not in spec.boundary.rotation_edges:
                    continue
                slope = np.zeros(n_modes, dtype=float)
                for mode_idx, (m, n) in enumerate(modes):
                    values = _sin_basis_values(float(x), float(y), g.L, g.l, m, n)
                    slope[mode_idx] = values[1] if normal == "x" else values[2]
                edge_stiffness += k_theta * float(weight) * slope[:, None] * slope[None, :]
        bending_stiffness += edge_stiffness

    n_membrane = 2 * n_modes
    h = np.zeros((n_membrane, n_membrane), dtype=float)
    for i in range(n_membrane):
        for j in range(n_membrane):
            h[i, j] = float(
                np.sum(
                    weights
                    * _stage2_metric(membrane_basis[i], membrane_basis[j], c.nu)
                )
            )
    h += np.eye(n_membrane) * 1.0e-18
    membrane_h_inv = np.linalg.inv(h)

    center_vector = np.array(
        [sin(m * pi / 2.0) * sin(n * pi / 2.0) for m, n in modes],
        dtype=float,
    )
    if spec.boundary.condition == "rotation_restrained":
        load_vector = load_accumulator
    else:
        load_vector = np.array(
            [4.0 * g.L * g.l / (m * n * pi**2) for m, n in modes],
            dtype=float,
        )
    return Stage2MultimodeModel(
        branch=branch,
        D=d_equivalent,
        E_equivalent=e_equivalent,
        membrane_E_equivalent=membrane_e_equivalent,
        inertia_ratio=inertia_ratio,
        membrane_axial_over_gross=membrane_axial_over_gross,
        material_model=material_model,
        modes=modes,
        quadrature_order=quadrature_order,
        bending_stiffness=bending_stiffness,
        load_vector=load_vector,
        center_vector=center_vector,
        membrane_basis=membrane_basis,
        membrane_h_inv=membrane_h_inv,
        weights=weights,
        wx_basis=wx_basis,
        wy_basis=wy_basis,
        nu=c.nu,
        membrane_factor=membrane_factor,
        boundary_basis=boundary_basis,
    )


def _stage2_membrane_gradient(
    model: Stage2MultimodeModel, amplitudes: np.ndarray
) -> np.ndarray:
    wx = model.wx_basis @ amplitudes
    wy = model.wy_basis @ amplitudes
    p0 = np.column_stack((0.5 * wx**2, 0.5 * wy**2, wx * wy))

    rhs = np.array(
        [
            np.sum(model.weights * _stage2_metric(basis, p0, model.nu))
            for basis in model.membrane_basis
        ],
        dtype=float,
    )
    in_plane = -model.membrane_h_inv @ rhs
    membrane_strain = p0 + np.tensordot(in_plane, model.membrane_basis, axes=(0, 0))

    gradient = np.zeros(len(amplitudes), dtype=float)
    for i in range(len(amplitudes)):
        dwx = model.wx_basis[:, i]
        dwy = model.wy_basis[:, i]
        dp = np.column_stack((wx * dwx, wy * dwy, dwx * wy + wx * dwy))
        gradient[i] = float(
            2.0
            * model.membrane_factor
            * np.sum(model.weights * _stage2_metric(membrane_strain, dp, model.nu))
        )
    return gradient


def _stage2_internal_residual(
    model: Stage2MultimodeModel, amplitudes: np.ndarray
) -> np.ndarray:
    return model.bending_stiffness @ amplitudes + _stage2_membrane_gradient(
        model, amplitudes
    )


def _stage2_equilibrium_residual(
    model: Stage2MultimodeModel, amplitudes: np.ndarray, q_n_m2: float
) -> np.ndarray:
    return _stage2_internal_residual(model, amplitudes) - q_n_m2 * model.load_vector


def _stage2_relative_residual(
    model: Stage2MultimodeModel, residual: np.ndarray, q_n_m2: float
) -> float:
    load_norm = np.linalg.norm(q_n_m2 * model.load_vector)
    return float(np.linalg.norm(residual) / max(load_norm, 1.0))


def _stage2_newton_jacobian(
    model: Stage2MultimodeModel, amplitudes: np.ndarray, q_n_m2: float
) -> np.ndarray:
    base = _stage2_equilibrium_residual(model, amplitudes, q_n_m2)
    jacobian = np.zeros((len(amplitudes), len(amplitudes)), dtype=float)
    for i in range(len(amplitudes)):
        step = max(1.0e-8, 1.0e-5 * max(abs(float(amplitudes[i])), 1.0e-3))
        trial = amplitudes.copy()
        trial[i] += step
        jacobian[:, i] = (
            _stage2_equilibrium_residual(model, trial, q_n_m2) - base
        ) / step
    return jacobian


def _solve_stage2_multimode_load(
    model: Stage2MultimodeModel,
    q_n_m2: float,
    initial: np.ndarray | None = None,
    *,
    tolerance: float = 1.0e-7,
    max_iterations: int = 24,
) -> Stage2MultimodePoint:
    if initial is None:
        amplitudes = np.linalg.solve(
            model.bending_stiffness, q_n_m2 * model.load_vector
        )
    else:
        amplitudes = np.array(initial, dtype=float, copy=True)

    best = amplitudes.copy()
    best_residual = float("inf")
    best_iterations = 0
    for iteration in range(1, max_iterations + 1):
        residual = _stage2_equilibrium_residual(model, amplitudes, q_n_m2)
        relative = _stage2_relative_residual(model, residual, q_n_m2)
        if relative < best_residual:
            best = amplitudes.copy()
            best_residual = relative
            best_iterations = iteration
        if relative <= tolerance:
            return Stage2MultimodePoint(
                q=q_n_m2,
                amplitudes=amplitudes,
                w_absolute=float(model.center_vector @ amplitudes),
                residual=relative,
                iterations=iteration,
            )

        jacobian = _stage2_newton_jacobian(model, amplitudes, q_n_m2)
        try:
            step = np.linalg.solve(jacobian, -residual)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]

        accepted = False
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = amplitudes + factor * step
            trial_residual = _stage2_equilibrium_residual(model, trial, q_n_m2)
            trial_relative = _stage2_relative_residual(model, trial_residual, q_n_m2)
            if trial_relative < relative:
                amplitudes = trial
                accepted = True
                break
        if not accepted:
            amplitudes = amplitudes + 0.03125 * step

    return Stage2MultimodePoint(
        q=q_n_m2,
        amplitudes=best,
        w_absolute=float(model.center_vector @ best),
        residual=best_residual,
        iterations=best_iterations,
    )


def _advance_stage2_multimode_load(
    model: Stage2MultimodeModel,
    q_start: float,
    start: Stage2MultimodePoint,
    q_stop: float,
    *,
    specimen: str,
    depth: int = 0,
) -> list[Stage2MultimodePoint]:
    solved = _solve_stage2_multimode_load(model, q_stop, start.amplitudes)
    if solved.residual <= 1.0e-5:
        return [solved]
    if depth < 6:
        midpoint_q = 0.5 * (q_start + q_stop)
        first = _advance_stage2_multimode_load(
            model,
            q_start,
            start,
            midpoint_q,
            specimen=specimen,
            depth=depth + 1,
        )
        second = _advance_stage2_multimode_load(
            model,
            midpoint_q,
            first[-1],
            q_stop,
            specimen=specimen,
            depth=depth + 1,
        )
        return first + second
    raise ValueError(
        "Stage 2 multimode Ritz solver failed for "
        f"{specimen} {model.branch} at q={q_stop / 1000.0:.6f} kN/m^2 "
        f"(relative residual {solved.residual:.3e})"
    )


def _stage2_multimode_path(
    spec: SlabInput, branch: str, q_values: list[float]
) -> Stage2BranchPath:
    model = _stage2_multimode_model(spec, branch)
    first = _solve_stage2_multimode_load(model, q_values[0])
    if first.residual > 1.0e-5:
        raise ValueError(
            "Stage 2 multimode Ritz solver failed for "
            f"{spec.name} {branch} at q={q_values[0] / 1000.0:.6f} kN/m^2 "
            f"(relative residual {first.residual:.3e})"
        )

    points = [first]
    current = first
    current_q = q_values[0]
    for q in q_values[1:]:
        new_points = _advance_stage2_multimode_load(
            model, current_q, current, q, specimen=spec.name
        )
        points.extend(new_points)
        current = new_points[-1]
        current_q = q

    return Stage2BranchPath(
        model=model,
        points=points,
        w_reference=first.w_absolute,
        max_residual=max(point.residual for point in points),
        max_iterations=max(point.iterations for point in points),
    )


def _engineering_row(
    branch: str,
    stage: str,
    w_m: float,
    q_n_m2: float,
    area_m2: float,
    marker: str = "",
    e_tma: float = 1.0,
) -> dict[str, Any]:
    return {
        "branch": branch,
        "stage": stage,
        "w_mm": w_m * 1000.0,
        "q_kN_m2": q_n_m2 / 1000.0,
        "total_load_kN": q_n_m2 * area_m2 / 1000.0,
        "marker": marker,
        "e_tma": e_tma,
    }


def _linspace(start: float, stop: float, count: int) -> list[float]:
    if count <= 1:
        return [stop]
    return [start + (stop - start) * i / (count - 1) for i in range(count)]


def _stage3_termination_mode(spec: SlabInput) -> str:
    return spec.calculation.stage3_termination_mode.strip().lower()


def _uses_material_point_c(spec: SlabInput) -> bool:
    return _stage3_termination_mode(spec) in {
        "material_point_c",
        "point_c_material",
        "material",
    }


def _critical_bottom_reinforcement(spec: SlabInput) -> dict[str, float | str]:
    r = spec.reinforcement
    candidates = [
        ("x", r.area_x_per_m, r.dia_x, r.spacing_x),
        ("y", r.area_y_per_m, r.dia_y, r.spacing_y),
    ]
    direction, area, diameter, spacing = min(candidates, key=lambda item: item[1])
    return {
        "direction": direction,
        "area": area,
        "diameter": diameter,
        "spacing": spacing,
    }


def _material_point_c_components(spec: SlabInput, w_b: float) -> dict[str, Any]:
    g = spec.geometry
    r = spec.reinforcement
    c = spec.concrete
    critical = _critical_bottom_reinforcement(spec)
    area = float(critical["area"])
    spacing = float(critical["spacing"])
    diameter = float(critical["diameter"])
    d = max(g.effective_depth, 1.0e-12)
    ns = r.Es / c.Ec
    b = 1.0
    term = ns * area
    xcr = (-term + sqrt(term**2 + 2.0 * b * term * d)) / b
    xcr = max(min(xcr, d * (1.0 - 1.0e-9)), 1.0e-12)
    eps_y = r.fy / r.Es
    eps_c_b = eps_y * xcr / max(d - xcr, 1.0e-12)
    eps_su = (
        spec.calculation.point_c_eps_su_lim
        if spec.calculation.point_c_eps_su_lim is not None
        else r.eps_u
    )
    eps_su = max(float(eps_su), 0.0)
    eps_cu = max(float(spec.calculation.point_c_eps_cu_lim), 0.0)
    lb_eff = max(float(spec.calculation.point_c_lb_eff_factor) * spacing, 1.0e-12)
    lp = max(float(spec.calculation.point_c_lp_factor) * g.h, 1.0e-12)
    theta_factor = max(float(spec.calculation.point_c_theta_factor), 0.0)
    theta_coeff = theta_factor / max(g.short_span, 1.0e-12)

    if theta_coeff <= 0.0:
        w_su = float("inf")
        w_cu = float("inf")
    else:
        w_su = w_b + max(eps_su - eps_y, 0.0) * lb_eff / (
            max(d - xcr, 1.0e-12) * theta_coeff
        )
        w_cu = w_b + max(eps_cu - eps_c_b, 0.0) * lp / (
            xcr * theta_coeff
        )
    if w_su <= w_cu:
        w_c = w_su
        control = "steel_tension"
    else:
        w_c = w_cu
        control = "concrete_compression"
    return {
        "wC_m": max(w_c, w_b),
        "wC_steel_m": max(w_su, w_b),
        "wC_concrete_m": max(w_cu, w_b),
        "point_c_control": control,
        "eps_su_lim": eps_su,
        "eps_cu_lim": eps_cu,
        "eps_y": eps_y,
        "eps_cB": eps_c_b,
        "xcr_m": xcr,
        "As_crit_m2_per_m": area,
        "s_crit_m": spacing,
        "db_crit_m": diameter,
        "critical_reinforcement_direction": str(critical["direction"]),
        "lb_eff_m": lb_eff,
        "lp_m": lp,
        "theta_factor": theta_factor,
        "theta_coeff_rad_per_m": theta_coeff,
    }


def _material_point_c_report_fields(point_c: dict[str, Any]) -> dict[str, Any]:
    return {
        "wC_steel_mm": point_c["wC_steel_m"] * 1000.0,
        "wC_concrete_mm": point_c["wC_concrete_m"] * 1000.0,
        "wC_mm": point_c["wC_m"] * 1000.0,
        "point_c_control": point_c["point_c_control"],
        "eps_su_lim": point_c["eps_su_lim"],
        "eps_cu_lim": point_c["eps_cu_lim"],
        "eps_y": point_c["eps_y"],
        "eps_cB": point_c["eps_cB"],
        "xcr_mm": point_c["xcr_m"] * 1000.0,
        "As_crit_mm2_per_m": point_c["As_crit_m2_per_m"] * 1_000_000.0,
        "s_crit_mm": point_c["s_crit_m"] * 1000.0,
        "db_crit_mm": point_c["db_crit_m"] * 1000.0,
        "critical_reinforcement_direction": point_c["critical_reinforcement_direction"],
        "lb_eff_mm": point_c["lb_eff_m"] * 1000.0,
        "lp_mm": point_c["lp_m"] * 1000.0,
        "theta_factor": point_c["theta_factor"],
        "theta_coeff_rad_per_mm": point_c["theta_coeff_rad_per_m"] / 1000.0,
    }


def _tma_limit_w(spec: SlabInput, w_b: float) -> tuple[float, str]:
    if _uses_material_point_c(spec):
        point_c = _material_point_c_components(spec, w_b)
        return point_c["wC_m"], "material_point_c"

    if spec.experimental and spec.experimental.ultimate_displacement_mm:
        return spec.experimental.ultimate_displacement_mm / 1000.0, (
            "experimental_ultimate_displacement"
        )

    g = spec.geometry
    r = spec.reinforcement
    allowable_strain = max(r.eps_u, 0.0)
    strain_limit_w = g.long_span * sqrt(3.0 * allowable_strain / 8.0)
    cap_w = g.short_span * spec.calculation.max_w_over_short_span
    limit = min(strain_limit_w, cap_w)
    reason = "reinforcement_ultimate_strain" if strain_limit_w <= cap_w else "w_over_span_cap"
    return max(limit, w_b * 1.001), reason


def _bailey_g0(spec: SlabInput) -> float:
    r = spec.reinforcement
    as_mean = 0.5 * (r.area_x_per_m + r.area_y_per_m)
    steel_force = as_mean * r.fy
    denom = spec.concrete.fc * spec.geometry.effective_depth
    if denom <= 0.0:
        return 1.0
    return max(0.05, min(1.0, 1.0 - 2.0 * steel_force / denom))


def _bailey_b_parameter(L: float, l: float, n: float, k: float) -> tuple[float, str]:
    if n <= 0.0 or abs(1.0 + k) < 1.0e-12:
        return 1.0, "fallback_b_equals_1"

    nl = n * L
    q = nl**2 + l**2 / 4.0
    try:
        A = 0.5 / (1.0 + k) * (
            l**2 / (8.0 * n)
            - ((L / 2.0 - nl) / nl) * q
            - q / (3.0 * (1.0 + k))
        )
        B = 0.5 * k**2 / (1.0 + k) * (
            n * L**2 / 2.0 - k * q / (3.0 * (1.0 + k))
        )
        C = l**2 * (k - 1.0) / (16.0 * n)
        D = (L / 2.0 - nl) * (L / 4.0 - nl / 2.0)
        denom = A + B + C - D
        b = 1.1 * l**2 / (8.0 * denom)
    except ZeroDivisionError:
        return 1.0, "fallback_b_equals_1"

    if not isfinite(b) or b <= 0.0:
        return 1.0, "fallback_b_equals_1"
    return max(0.05, min(5.0, b)), "bailey_eq4"


def bailey_tma_components(spec: SlabInput, w_m: float) -> dict[str, float | str]:
    g = spec.geometry
    yl = yield_line_parameters(spec)
    mu = yl.mu
    a = yl.aspect_ratio
    L = g.long_span
    l = g.short_span
    n = yl.n
    k = 4.0 * n * a**2 * (1.0 - 2.0 * n) / (4.0 * n**2 * a**2 + 1.0) + 1.0
    b_mem, b_source = _bailey_b_parameter(L, l, n, k)
    g0 = _bailey_g0(spec)
    d = max(g.effective_depth, 1.0e-12)
    alpha = 2.0 * g0 / (3.0 + g0)
    beta = (1.0 - g0) / (3.0 + g0)
    one_plus_k_sq = (1.0 + k) ** 2

    e1m = (
        4.0
        * b_mem
        / (3.0 + g0)
        * (w_m / d)
        * (
            (1.0 - 2.0 * n)
            + n * (3.0 * k + 2.0) / (3.0 * one_plus_k_sq)
            - n * k**3 / (3.0 * one_plus_k_sq)
        )
    )
    e2m = (
        4.0
        * b_mem
        / (3.0 + g0)
        * (w_m / d)
        * ((2.0 + 3.0 * k) / (6.0 * one_plus_k_sq) - k**3 / (6.0 * one_plus_k_sq))
    )
    bending_term = (
        1.0
        + alpha * b_mem * (k - 1.0) / 2.0
        - beta * b_mem**2 * (k**2 - k + 1.0) / 3.0
    )
    edge_term = 1.0 - alpha * b_mem - beta * b_mem**2
    e1b = 2.0 * n * (bending_term + (1.0 - 2.0 * n) * edge_term)
    e2b = bending_term
    e1 = e1m + e1b
    e2 = e2m + e2b
    e = e1 - (e1 - e2) / (1.0 + mu * a**2)
    return {
        "e": max(float(e), 1.0e-9),
        "e1": float(e1),
        "e2": float(e2),
        "e1m": float(e1m),
        "e2m": float(e2m),
        "e1b": float(e1b),
        "e2b": float(e2b),
        "k": float(k),
        "b": float(b_mem),
        "g0": float(g0),
        "mu": float(mu),
        "b_source": b_source,
    }


def _tma_bond_gain(spec: SlabInput) -> float:
    diameter = max(_mean_bar_diameter(spec), 1.0e-12)
    spacing = max(_mean_bar_spacing(spec), 1.0e-12)
    r = spec.reinforcement
    ductility = max(r.fu / max(r.fy, 1.0e-12), 1.0)
    gain = (
        TMA_BOND_GAIN_MIN
        + TMA_BOND_GAIN_SCALE
        * (0.010 / diameter) ** TMA_BOND_DIAMETER_EXPONENT
        * (spacing / 0.150) ** TMA_BOND_SPACING_EXPONENT
        * (spec.reinforcement.eps_u / 0.08) ** 0.5
        * (ductility / 1.18) ** 0.25
    )
    return max(0.25, min(14.0, gain))


def bond_sensitive_tma_components(spec: SlabInput, w_m: float) -> dict[str, float | str]:
    base = bailey_tma_components(spec, w_m)
    gain = _tma_bond_gain(spec)
    bailey_e = max(float(base["e"]), 1.0e-9)
    enhanced_e = 1.0 + gain * max(bailey_e - 1.0, 0.0)
    components = dict(base)
    components["bailey_e"] = bailey_e
    components["e"] = max(float(enhanced_e), 1.0e-9)
    components["bond_gain"] = gain
    components["bond_model"] = "wang_burgess_layout_sensitive"
    components["rho_mean"] = _mean_reinforcement_ratio(spec)
    components["bar_diameter_mean_mm"] = _mean_bar_diameter(spec) * 1000.0
    components["bar_spacing_mean_mm"] = _mean_bar_spacing(spec) * 1000.0
    return components


def _bailey_only_tma_components(spec: SlabInput, w_m: float) -> dict[str, float | str]:
    base = bailey_tma_components(spec, w_m)
    components = dict(base)
    components["bailey_e"] = max(float(base["e"]), 1.0e-9)
    components["e"] = components["bailey_e"]
    components["bond_gain"] = 0.0
    components["bond_model"] = "bailey_only"
    components["rho_mean"] = _mean_reinforcement_ratio(spec)
    components["bar_diameter_mean_mm"] = _mean_bar_diameter(spec) * 1000.0
    components["bar_spacing_mean_mm"] = _mean_bar_spacing(spec) * 1000.0
    return components


def _resolved_tma_model(spec: SlabInput) -> str:
    model = spec.calculation.tma_model.strip().lower()
    if model in {"auto", "default", ""}:
        if spec.boundary.condition == "rotation_restrained":
            return "partial_rotation_no_cma_capped"
        return "bailey_wang_bond_sensitive"
    if model == "bailey_only":
        return "bailey_only"
    raise ValueError(f"Unsupported tma_model: {spec.calculation.tma_model}")


def _uses_rotation_tma_cap(spec: SlabInput) -> bool:
    return _resolved_tma_model(spec) == "partial_rotation_no_cma_capped"


def _reported_tma_rotation_cap(spec: SlabInput) -> float | None:
    if _uses_rotation_tma_cap(spec):
        return spec.boundary.tma_rotation_cap
    return None


def _reported_tma_bond_gain(spec: SlabInput) -> float:
    if _resolved_tma_model(spec) == "bailey_wang_bond_sensitive":
        return _tma_bond_gain(spec)
    return 0.0


def _tma_components(spec: SlabInput, w_m: float) -> dict[str, float | str]:
    model = _resolved_tma_model(spec)
    if model == "bailey_only":
        return _bailey_only_tma_components(spec, w_m)
    if model == "partial_rotation_no_cma_capped":
        base = bailey_tma_components(spec, w_m)
        components = dict(base)
        components["bailey_e"] = max(float(base["e"]), 1.0e-9)
        components["e"] = components["bailey_e"]
        components["bond_gain"] = 0.0
        components["bond_model"] = "partial_rotation_no_cma_capped"
        components["rho_mean"] = _mean_reinforcement_ratio(spec)
        components["bar_diameter_mean_mm"] = _mean_bar_diameter(spec) * 1000.0
        components["bar_spacing_mean_mm"] = _mean_bar_spacing(spec) * 1000.0
        return components
    return bond_sensitive_tma_components(spec, w_m)


def _tma_model_name(spec: SlabInput) -> str:
    return _resolved_tma_model(spec)


def _append_tma_rows(
    rows: list[dict[str, Any]],
    spec: SlabInput,
    branch: str,
    q_b: float,
    w_b: float,
    marker: str,
) -> dict[str, Any]:
    w_limit, reason = _tma_limit_w(spec, w_b)
    point_c = _material_point_c_components(spec, w_b) if _uses_material_point_c(spec) else None
    start = _tma_components(spec, w_b)
    e_start = max(float(start["e"]), 1.0e-9)
    if w_limit <= w_b:
        rows.append(
            _engineering_row(
                branch,
                "TMA",
                w_b,
                q_b,
                spec.geometry.area,
                marker,
                e_tma=1.0,
            )
        )
        result = {
            "w_mm": w_b * 1000.0,
            "q_kN_m2": q_b / 1000.0,
            "total_load_kN": q_b * spec.geometry.area / 1000.0,
            "failure_mode": reason,
            "tma_status": "not_mobilized_before_experimental_ultimate",
            "e_tma": 1.0,
            "tma_e_raw": start["e"],
            "bailey_e_raw": start["bailey_e"],
            "tma_bond_gain": start["bond_gain"],
            "tma_bond_model": start["bond_model"],
            "tma_rotation_cap": _reported_tma_rotation_cap(spec),
            "bailey_b": start["b"],
            "bailey_b_source": start["b_source"],
        }
        if point_c:
            result.update(_material_point_c_report_fields(point_c))
            result["tma_status"] = "not_mobilized_before_material_point_c"
        return result

    for i, w in enumerate(_linspace(w_b, w_limit, spec.calculation.n_tma)):
        components = _tma_components(spec, w)
        e = max(float(components["e"]) / e_start, 1.0e-9)
        if _uses_rotation_tma_cap(spec):
            e = min(e, max(1.0, spec.boundary.tma_rotation_cap))
        q = q_b * e
        rows.append(
            _engineering_row(
                branch,
                "TMA",
                w,
                q,
                spec.geometry.area,
                marker if i == 0 else "",
                e_tma=e,
            )
        )
    last = rows[-1]
    last_components = _tma_components(spec, w_limit)
    last_e = last["e_tma"]
    result = {
        "w_mm": last["w_mm"],
        "q_kN_m2": last["q_kN_m2"],
        "total_load_kN": last["total_load_kN"],
        "failure_mode": reason,
        "tma_status": "mobilized",
        "e_tma": last_e,
        "tma_e_raw": last_components["e"],
        "bailey_e_raw": last_components["bailey_e"],
        "tma_bond_gain": last_components["bond_gain"],
        "tma_bond_model": last_components["bond_model"],
        "tma_rotation_cap": _reported_tma_rotation_cap(spec),
        "bailey_b": last_components["b"],
        "bailey_b_source": last_components["b_source"],
    }
    if point_c:
        result.update(_material_point_c_report_fields(point_c))
    return result


def _interp_clamped(points: list[tuple[float, float]], x_value: float) -> float | None:
    clean = sorted(
        (float(x), float(y))
        for x, y in points
        if isfinite(float(x)) and isfinite(float(y))
    )
    if not clean:
        return None
    if x_value <= clean[0][0]:
        return clean[0][1]
    if x_value >= clean[-1][0]:
        return clean[-1][1]
    for (x0, y0), (x1, y1) in zip(clean, clean[1:]):
        if x0 <= x_value <= x1:
            if abs(x1 - x0) < 1.0e-12:
                return y0
            t = (x_value - x0) / (x1 - x0)
            return y0 + (y1 - y0) * t
    return None


def _experimental_reference_points(spec: SlabInput) -> list[tuple[float, float]]:
    exp = spec.experimental
    if not exp:
        return []
    if exp.curve_points:
        return sorted((float(w_mm), float(load_k_n)) for w_mm, load_k_n in exp.curve_points)
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    pairs = [
        (exp.cracking_displacement_mm, exp.cracking_load_kN),
        (exp.p03_displacement_mm, exp.p03_load_kN),
        (exp.p03_mid_displacement_mm, exp.p03_mid_load_kN),
        (exp.p03_major_displacement_mm, exp.p03_major_load_kN),
        (exp.ultimate_displacement_mm, exp.ultimate_load_kN),
    ]
    for w_mm, load_k_n in pairs:
        if w_mm is not None and load_k_n is not None:
            points.append((float(w_mm), float(load_k_n)))
    collapsed: dict[float, float] = {}
    for w_mm, load_k_n in points:
        collapsed[w_mm] = max(load_k_n, collapsed.get(w_mm, load_k_n))
    return sorted(collapsed.items())


def _theory_branch_points(
    rows: list[dict[str, Any]], branch: str
) -> list[tuple[float, float]]:
    return [
        (float(row["w_mm"]), float(row["total_load_kN"]))
        for row in rows
        if row["branch"] in {"elastic", branch}
    ]


def _branch_diagnostics(
    spec: SlabInput, rows: list[dict[str, Any]], branch: str
) -> dict[str, Any]:
    reference = _experimental_reference_points(spec)
    theory = _theory_branch_points(rows, branch)
    if not reference or not theory:
        return {}

    errors = []
    for w_mm, test_load in reference:
        theory_load = _interp_clamped(theory, w_mm)
        if theory_load is not None:
            errors.append(theory_load - test_load)
    rmse = sqrt(sum(error**2 for error in errors) / len(errors)) if errors else None
    mae = sum(abs(error) for error in errors) / len(errors) if errors else None

    load_ratios: dict[str, float] = {}
    for w_mm in (20.0, 40.0, 60.0, 80.0):
        theory_load = _interp_clamped(theory, w_mm)
        test_load = _interp_clamped(reference, w_mm)
        if theory_load is not None and test_load and test_load > 0.0:
            load_ratios[str(int(w_mm))] = theory_load / test_load
        else:
            load_ratios[str(int(w_mm))] = 0.0

    theory_peak = max(load for _, load in theory)
    test_peak = max(load for _, load in reference)
    return {
        "reference_source": "json_experimental_points",
        "rmse_total_load_kN": rmse,
        "mae_total_load_kN": mae,
        "peak_total_load_error_kN": theory_peak - test_peak,
        "peak_total_load_ratio": theory_peak / test_peak if test_peak > 0.0 else None,
        "load_ratios_at_mm": load_ratios,
    }


def solve_curve(spec: SlabInput) -> SolveResult:
    Dg = flexural_rigidity(spec)
    stage1_boundary_model = "navier_simply_supported"
    point_a_region = "center"
    point_a_surface = "bottom"
    rotation_stage1: dict[str, Any] | None = None
    if spec.boundary.condition == "rotation_restrained":
        rotation_stage1 = _linear_rotation_spring_ritz_solution(spec, Dg)
        q_a = spec.concrete.ft / rotation_stage1["stress_per_q"]
        w_a = rotation_stage1["w_per_q"] * q_a
        stage1_boundary_model = "elastic_rotational_spring_ritz_linear"
        point_a_region = str(rotation_stage1["crack_region"])
        point_a_surface = str(rotation_stage1["crack_surface"])
    else:
        q_a, w_a = point_a(spec, Dg)
    yield_line = yield_line_parameters(spec)
    q_b = yield_line_load(spec)
    if q_b <= q_a:
        q_b = q_a * 1.001
    q_values = _linspace(q_a, q_b, spec.calculation.n_stage2)
    stage2_uncracked = _stage2_multimode_path(spec, "uncracked", q_values)
    stage2_cracked = _stage2_multimode_path(spec, "cracked", q_values)

    def shifted_w(path: Stage2BranchPath, point: Stage2MultimodePoint) -> float:
        return w_a + (point.w_absolute - path.w_reference)

    w_b_uncracked = shifted_w(stage2_uncracked, stage2_uncracked.points[-1])
    w_b_cracked = shifted_w(stage2_cracked, stage2_cracked.points[-1])

    rows: list[dict[str, Any]] = []
    for q in _linspace(0.0, q_a, spec.calculation.n_stage1):
        if rotation_stage1 is not None:
            w = rotation_stage1["w_per_q"] * q
        else:
            w = navier_midspan_coeff(
                spec.geometry.L, spec.geometry.l, Dg, spec.calculation.stage1_terms
            ) * q
        rows.append(_engineering_row("elastic", "Stage 1", w, q, spec.geometry.area))

    rows.append(_engineering_row("elastic", "Point A", w_a, q_a, spec.geometry.area, "A"))

    for branch, coefficients, b_marker in [
        ("uncracked", stage2_uncracked, "B_uncracked"),
        ("cracked", stage2_cracked, "B_cracked"),
    ]:
        sampled: list[Stage2MultimodePoint] = []
        for q in q_values:
            candidates = [
                point for point in coefficients.points if abs(point.q - q) <= max(1.0e-7, abs(q) * 1.0e-10)
            ]
            sampled.append(candidates[-1] if candidates else coefficients.points[-1])
        for i, point in enumerate(sampled):
            marker = "A" if i == 0 else b_marker if i == len(sampled) - 1 else ""
            rows.append(
                _engineering_row(
                    branch,
                    "Stage 2",
                    shifted_w(coefficients, point),
                    point.q,
                    spec.geometry.area,
                    marker,
                )
            )

    ultimate_uncracked = _append_tma_rows(
        rows, spec, "uncracked", q_b, w_b_uncracked, "TMA_start_uncracked"
    )
    ultimate_cracked = _append_tma_rows(
        rows, spec, "cracked", q_b, w_b_cracked, "TMA_start_cracked"
    )
    tma_start_uncracked = _tma_components(spec, w_b_uncracked)
    tma_start_cracked = _tma_components(spec, w_b_cracked)
    point_c_cracked = (
        _material_point_c_components(spec, w_b_cracked)
        if _uses_material_point_c(spec)
        else None
    )
    q_b_total_k_n = q_b * spec.geometry.area / 1000.0

    points = {
        "qA": q_a / 1000.0,
        "wA": w_a * 1000.0,
        "qB": q_b / 1000.0,
        "qB_total_kN": q_b_total_k_n,
        "wB_uncracked": w_b_uncracked * 1000.0,
        "wB_cracked": w_b_cracked * 1000.0,
        "ultimate_uncracked": ultimate_uncracked,
        "ultimate_cracked": ultimate_cracked,
        "stage3_termination_mode": _stage3_termination_mode(spec),
        "boundary_condition": spec.boundary.condition,
        "boundary_in_plane_restraint": spec.boundary.in_plane_restraint,
        "stage1_boundary_model": stage1_boundary_model,
        "point_a_crack_region": point_a_region,
        "point_a_crack_surface": point_a_surface,
        "stage2_stiffness_model": "rc_tension_stiffened_multimode",
        "stage2_method": (
            "ritz_multimode_von_karman_elastic_rotational_spring_3x3_odd"
            if spec.boundary.condition == "rotation_restrained"
            else "ritz_multimode_von_karman_3x3_odd"
        ),
        "stage2_boundary_condition": spec.boundary.condition,
        "stage2_boundary_basis": stage2_uncracked.model.boundary_basis,
        "stage2_modes": [list(mode) for mode in stage2_uncracked.model.modes],
        "stage2_mode_count": len(stage2_uncracked.model.modes),
        "stage2_quadrature_order": stage2_uncracked.model.quadrature_order,
        "stage2_solver_max_residual_uncracked": stage2_uncracked.max_residual,
        "stage2_solver_max_residual_cracked": stage2_cracked.max_residual,
        "stage2_solver_max_iterations_uncracked": stage2_uncracked.max_iterations,
        "stage2_solver_max_iterations_cracked": stage2_cracked.max_iterations,
        "stage2_uncracked_E_equivalent_MPa": (
            stage2_uncracked.model.E_equivalent / 1_000_000.0
        ),
        "stage2_cracked_E_equivalent_MPa": (
            stage2_cracked.model.E_equivalent / 1_000_000.0
        ),
        "stage2_cracked_model": stage2_cracked.model.material_model,
        "stage2_cracked_bending_E_equivalent_MPa": (
            stage2_cracked.model.E_equivalent / 1_000_000.0
        ),
        "stage2_cracked_membrane_E_equivalent_MPa": (
            stage2_cracked.model.membrane_E_equivalent / 1_000_000.0
        ),
        "stage2_cracked_bending_inertia_over_gross": stage2_cracked.model.inertia_ratio,
        "stage2_cracked_membrane_axial_over_gross": (
            stage2_cracked.model.membrane_axial_over_gross
        ),
        "stage2_cracked_inertia_over_gross": stage2_cracked.model.inertia_ratio,
        "cracked_transformed_inertia_over_gross": (
            _cracked_transformed_inertia_per_m(spec) / _gross_inertia_per_m(spec)
        ),
        "tma_model": _tma_model_name(spec),
        "tma_bond_gain": _reported_tma_bond_gain(spec),
        "tma_rotation_cap": _reported_tma_rotation_cap(spec),
        "tma_e_raw_B_uncracked": tma_start_uncracked["e"],
        "tma_e_raw_B_cracked": tma_start_cracked["e"],
        "tma_e_raw_u_uncracked": ultimate_uncracked.get("tma_e_raw"),
        "tma_e_raw_u_cracked": ultimate_cracked.get("tma_e_raw"),
        "tma_normalized_e_u_uncracked": ultimate_uncracked.get("e_tma"),
        "tma_normalized_e_u_cracked": ultimate_cracked.get("e_tma"),
        "bailey_e_raw_B_uncracked": tma_start_uncracked["bailey_e"],
        "bailey_e_raw_B_cracked": tma_start_cracked["bailey_e"],
        "bailey_e_raw_u_uncracked": ultimate_uncracked.get("bailey_e_raw"),
        "bailey_e_raw_u_cracked": ultimate_cracked.get("bailey_e_raw"),
        "tma_strain_limit_source": "reinforcement_eps_u",
        "tma_strain_limit_value": spec.reinforcement.eps_u,
        "yield_line_n": yield_line.n,
        "yield_line_aspect_ratio": yield_line.aspect_ratio,
        "yield_line_mu": yield_line.mu,
        "yield_line_m_long_kNm_per_m": yield_line.m_long / 1000.0,
        "yield_line_m_short_kNm_per_m": yield_line.m_short / 1000.0,
        "yield_line_m_negative_long_kNm_per_m": yield_line.m_negative_long / 1000.0,
        "yield_line_m_negative_short_kNm_per_m": yield_line.m_negative_short / 1000.0,
        "yield_line_boundary_condition": yield_line.boundary_condition,
        "yield_line_long_direction": yield_line.long_direction,
        "yield_line_short_direction": yield_line.short_direction,
        "yield_line_formula": yield_line.formula,
        "yield_line_mechanism_note": yield_line.mechanism_note,
        "yield_line_negative_mobilization": yield_line.negative_mobilization,
        "boundary_rotational_restraint_model": spec.boundary.rotational_restraint_model,
        "boundary_rotational_fixity_ratio": yield_line.rotational_fixity_ratio,
        "boundary_rotational_spring_k_theta_N_per_m_rad": (
            yield_line.rotational_spring_k_theta
        ),
        "loading_model": spec.loading.model,
        "loading_work_factor": spec.loading.work_factor,
        "diagnostics": {
            "uncracked": _branch_diagnostics(spec, rows, "uncracked"),
            "cracked": _branch_diagnostics(spec, rows, "cracked"),
        },
        "units": {
            "q": "kN/m^2",
            "w": "mm",
            "total_load": "kN",
        },
        "method": {
            "point_b": "qB from yield-line capacity; wB values back-calculated from Stage 2 branch stiffness",
            "branches": {
                "uncracked": "A -> B_uncracked -> TMA_uncracked",
                "cracked": "A -> B_cracked -> TMA_cracked",
            },
        },
    }
    if point_c_cracked:
        points.update(_material_point_c_report_fields(point_c_cracked))
        points["ultimate_material_point_c"] = ultimate_cracked
    if spec.experimental:
        exp = spec.experimental
        points["experimental_ultimate_load_kN"] = exp.ultimate_load_kN
        points["experimental_ultimate_displacement_mm"] = exp.ultimate_displacement_mm
        points["experimental_reference_points"] = {
            "Pcr_kN": exp.cracking_load_kN,
            "Delta_cr_mm": exp.cracking_displacement_mm,
            "P0.3_kN": exp.p03_load_kN,
            "Delta_0.3_mm": exp.p03_displacement_mm,
            "P0.3_mid_kN": exp.p03_mid_load_kN,
            "Delta_0.3_mid_mm": exp.p03_mid_displacement_mm,
            "P0.3_major_kN": exp.p03_major_load_kN,
            "Delta_0.3_major_mm": exp.p03_major_displacement_mm,
        }
        if exp.ultimate_load_kN and exp.ultimate_load_kN > 0.0:
            points["experimental_to_yield_line_ratio"] = (
                exp.ultimate_load_kN / q_b_total_k_n
            )
            points["theory_to_test_ultimate_load_ratio_uncracked"] = (
                ultimate_uncracked["total_load_kN"] / exp.ultimate_load_kN
            )
            points["theory_to_test_ultimate_load_ratio_cracked"] = (
                ultimate_cracked["total_load_kN"] / exp.ultimate_load_kN
            )
            if point_c_cracked:
                points["theory_to_test_point_c_load_ratio"] = (
                    ultimate_cracked["total_load_kN"] / exp.ultimate_load_kN
                )
        if (
            point_c_cracked
            and exp.ultimate_displacement_mm
            and exp.ultimate_displacement_mm > 0.0
        ):
            points["point_c_displacement_error_pct"] = (
                (ultimate_cracked["w_mm"] - exp.ultimate_displacement_mm)
                / exp.ultimate_displacement_mm
                * 100.0
            )
    return SolveResult(points=points, rows=rows)
