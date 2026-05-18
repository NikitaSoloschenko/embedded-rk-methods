import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_STATE = np.ones(4, dtype=float)
DEFAULT_X0 = 0.0
DEFAULT_X1 = 10.0
METHOD_ORDER = ("DOPRI", "RKF45", "RKCK45", "PCS")
PLOT_ORDER = ("RKF45", "RKCK45", "PCS", "DOPRI")
LINE_STYLES = {
    "DOPRI": {"linestyle": "--", "linewidth": 2.5, "alpha": 1.0, "zorder": 10},
    "RKF45": {"linestyle": "-", "linewidth": 2.0, "alpha": 0.85, "zorder": 3},
    "RKCK45": {"linestyle": "-", "linewidth": 2.0, "alpha": 0.85, "zorder": 3},
    "PCS": {"linestyle": "-", "linewidth": 2.0, "alpha": 0.85, "zorder": 3},
}


def system_rhs(x, state):
    comp1, comp2, comp3, comp4 = state

    if comp2 <= 0.0:
        raise ValueError(f"State component 2 must stay positive for log(), got {comp2}")
    if comp4 <= 0.0:
        raise ValueError(
            f"State component 4 must stay positive for the fifth root, got {comp4}"
        )

    return np.array(
        [
            2.0 * x * comp3,
            2.0 * x * (comp4**0.2) * comp3,
            -2.0 * x * math.log(comp2),
            10.0 * x * math.exp(5.0 * (comp1 - 1.0)) * comp3,
        ],
        dtype=float,
    )

def exact_solution(x):
    x = np.asarray(x)
    y1 = np.exp(np.sin(x**2))
    y2 = np.exp(5.0 * np.sin(x**2))
    y3 = np.sin(x**2) + 1.0
    y4 = np.cos(x**2)
    return np.vstack((y1, y2, y3, y4)).T

def state_to_solution(state_history):
    state_history = np.asarray(state_history)
    solution = np.empty_like(state_history, dtype=float)
    solution[:, 0] = state_history[:, 1]
    solution[:, 1] = state_history[:, 3]
    solution[:, 2] = state_history[:, 0]
    solution[:, 3] = state_history[:, 2]
    return solution

METHOD_NAMES = {
    "DOPRI": "DOPRI5(4)7F",
    "PCS": "PC5(3)5F",
    "RKF45": "Fehlberg RKF45",
    "RKCK45": "Cash-Karp RKCK45",
}

def choose_initial_step(method, tol):
    if method in ("DOPRI", "RKF45", "RKCK45"):
        return min(1e-2, 0.2 * tol**0.2)
    if method == "PCS":
        return min(1e-2, 0.5 * tol**0.25)
    raise ValueError("Unknown method in choose_initial_step")

def make_initial_state(state0=None):
    if state0 is None:
        return DEFAULT_STATE.copy()
    return np.asarray(state0, dtype=float).copy()

def max_abs_norm(vector):
    return float(np.max(np.abs(vector)))

def build_integrator_result(**kw):
    kw["x"] = np.array(kw.pop("x_values"))
    kw["state"] = np.array(kw.pop("state_values"))
    kw["accepted_h"] = np.array(kw.pop("accepted_h"))
    kw["accepted_err"] = np.array(kw.pop("accepted_err"))
    kw["f_c"] = int(kw["f_c"])
    return kw


# Коэффициенты структурной схемы PC5(3)5F.
RT6 = math.sqrt(6.0)

C_I = np.array([0.0, 4/15 - RT6/15, 1/2 - RT6/8, 7/10 + RT6/20, 1.0], dtype=float)
A_I_FROM_J = [
    [],
    [4/15 - RT6/15],
    [9/32 - 9*RT6/128, 7/32 - 7*RT6/128],
    [4977/9400 - 4419*RT6/18800, 2213/9400 + 9809*RT6/112800, -61/940 + 4469*RT6/22560],
    [0.0, 4/9 - RT6/36, 4/9 + RT6/36, 1/9],
]
C_J = np.array([2/15 - RT6/30, 2/5 - RT6/10, 2/5 + RT6/10, 1.0, 17/15 - RT6/30], dtype=float)
A_J_FROM_I = [
    [2/15 - RT6/30],
    [1/10 - RT6/40, 3/10 - 3*RT6/40],
    [1337/1250 + 1947*RT6/5000, -4551/1750 - 1083*RT6/1000, 8448/4375 + 496*RT6/625],
    [-103/38 - 83*RT6/76, 2901/382 + 11721*RT6/5348, -72/23 - 272*RT6/161, -62874/83467 + 49236*RT6/83467],
    [82/285 + 77*RT6/1140, -297/1337 - 351*RT6/764, 2432/2415 + 64*RT6/345, -18184/250401 + 51676*RT6/250401, 2/15 - RT6/30],
]
A_J_FROM_J = [
    [2/15 - RT6/30],
    [3/10 - 3*RT6/40, 1/10 - RT6/40],
    [-6/25 + 3*RT6/200, 17/50 + 27*RT6/200, 3/10 - RT6/20],
    [-3/8 + 3*RT6/8, 1/4 - RT6/4, 9/8 - RT6/8, 0.0],
    [0.0, 4/9 - RT6/36, 4/9 + RT6/36, 1/9, 2/15 - RT6/30],
]
B_I_STRUCT = np.array([82/285 + 77*RT6/1140, -297/1337 - 351*RT6/764, 2432/2415 + 64*RT6/345, -18184/250401 + 51676*RT6/250401, 0.0], dtype=float)
B_J_STRUCT = np.array([0.0, 4/9 - RT6/36, 4/9 + RT6/36, 1/9, 0.0], dtype=float)
D_I_STRUCT = np.array([233/250 + 49*RT6/500, -579/350 + 213*RT6/700, 632/875 - 352*RT6/875, 2.0, -1.0], dtype=float)
D_J_STRUCT = np.array([49/670 - 11*RT6/670, 1/3, 422/1005 + 14*RT6/335, 248/1005 - 14*RT6/335, -49/670 + 11*RT6/670], dtype=float)

def pc535f_step(x, state, h):
    """Выполняет один шаг структурной схемы PC5(3)5F.

    Состояние записано как (y3, y1, y4, y2). В этой записи первые две
    компоненты образуют i-группу, а последние две компоненты образуют
    j-группу. Поэтому стадии для разных групп считаются не одной общей
    таблицей Рунге-Кутты, а двумя согласованными наборами коэффициентов.
    Функция возвращает основное приближение, вложенное приближение и
    контрольный вектор, по которому затем принимается или отклоняется шаг.
    """
    comp1, comp2, comp3, comp4 = state

    # stage_1 и stage_2 относятся к i-группе: компонентам y3 и y1.
    # stage_3 и stage_4 относятся к j-группе: компонентам y4 и y2.
    # В массивах хранятся уже умноженные на h приращения стадий.
    stage_1 = np.zeros(5, dtype=float)
    stage_2 = np.zeros(5, dtype=float)
    stage_3 = np.zeros(5, dtype=float)
    stage_4 = np.zeros(5, dtype=float)

    for p in range(5):
        # Сначала строим предиктор для i-группы. Он использует только
        # ранее найденные стадии j-группы, что соответствует структуре
        # тестовой системы после перестановки переменных.
        x_i = x + C_I[p] * h
        comp3_i = comp3
        comp4_i = comp4
        for nu, coeff in enumerate(A_I_FROM_J[p]):
            comp3_i += coeff * stage_3[nu]
            comp4_i += coeff * stage_4[nu]

        if comp4_i <= 0.0:
            raise ValueError(
                f"Non-positive predictor for component 4 at stage {p + 1}: {comp4_i}"
            )

        stage_1[p] = h * (2.0 * x_i * comp3_i)
        stage_2[p] = h * (2.0 * x_i * (comp4_i**0.2) * comp3_i)

        # Затем строим предиктор для j-группы. На этой же стадии он уже
        # может использовать только что вычисленные приращения i-группы.
        x_j = x + C_J[p] * h
        comp1_j = comp1
        comp2_j = comp2
        for nu, coeff in enumerate(A_J_FROM_I[p]):
            comp1_j += coeff * stage_1[nu]
            comp2_j += coeff * stage_2[nu]

        if comp2_j <= 0.0:
            raise ValueError(
                f"Non-positive predictor for component 2 at stage {p + 1}: {comp2_j}"
            )

        stage_3[p] = h * (-2.0 * x_j * math.log(comp2_j))

        comp3_j = comp3
        for nu, coeff in enumerate(A_J_FROM_J[p]):
            comp3_j += coeff * stage_3[nu]

        stage_4[p] = h * (10.0 * x_j * math.exp(5.0 * (comp1_j - 1.0)) * comp3_j)

    # Основное приближение пятого порядка строится с весами B_I_STRUCT
    # для i-группы и B_J_STRUCT для j-группы.
    main_solution = np.array(
        [
            comp1 + np.dot(B_I_STRUCT, stage_1),
            comp2 + np.dot(B_I_STRUCT, stage_2),
            comp3 + np.dot(B_J_STRUCT, stage_3),
            comp4 + np.dot(B_J_STRUCT, stage_4),
        ],
        dtype=float,
    )

    # Вложенное приближение третьего порядка использует те же стадии,
    # но другие веса. Это позволяет получить контрольный член без
    # дополнительных обращений к правой части.
    embedded_solution = np.array(
        [
            comp1 + np.dot(D_I_STRUCT, stage_1),
            comp2 + np.dot(D_I_STRUCT, stage_2),
            comp3 + np.dot(D_J_STRUCT, stage_3),
            comp4 + np.dot(D_J_STRUCT, stage_4),
        ],
        dtype=float,
    )

    control_vector = main_solution - embedded_solution
    return main_solution, embedded_solution, control_vector


def integrate_pc535f(
    x0=0.0,
    x1=10.0,
    state0=None,
    h0=1e-2,
    tol=1e-5,
    safety=0.82,
    fac_min=0.2,
    fac_max=1.6,
    h_min=1e-14,
    max_attempts=2_000_000,
):
    """Интегрирует задачу методом PC5(3)5F с адаптивным шагом.

    На каждой попытке шага вычисляется контрольный член. Если он не
    превышает tol, шаг принимается и решение переходит в новую точку.
    Если контрольный член больше tol, шаг уменьшается и попытка
    повторяется. Для PC5(3)5F используется показатель 1/4.
    """
    state0 = make_initial_state(state0)

    x = float(x0)
    state = state0.copy()
    h = float(h0)

    x_values = [x]
    state_values = [state.copy()]
    accepted_h = []
    accepted_err = []

    accepted_steps = 0
    rejected_steps = 0
    domain_rejects = 0
    min_h_used = abs(h)
    max_h_used = abs(h)

    f_c = 0
    attempts = 0

    while x < x1:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Maximum number of step attempts exceeded.")

        if not np.isfinite(h) or abs(h) < h_min:
            raise RuntimeError(f"Step size became too small or non-finite: h = {h}")

        # Последний шаг может быть укорочен, чтобы точно попасть в x1.
        if x + h > x1:
            h = x1 - x

        min_h_used = min(min_h_used, abs(h))
        max_h_used = max(max_h_used, abs(h))

        try:
            main_solution, embedded_solution, control_vector = pc535f_step(
                x=x, state=state, h=h
            )
        except ValueError:
            h *= 0.5
            rejected_steps += 1
            domain_rejects += 1
            f_c += 5
            continue

        control_error = max_abs_norm(control_vector)
        f_c += 5

        if not np.isfinite(control_error):
            h *= 0.5
            rejected_steps += 1
            continue

        # Шаг принимается, если контрольный член не превышает заданный допуск.
        if control_error <= tol:
            x = x + h
            state = main_solution

            x_values.append(x)
            state_values.append(state.copy())
            accepted_h.append(h)
            accepted_err.append(control_error)
            accepted_steps += 1

            if control_error == 0.0:
                h = h * fac_max
            else:
                factor = min(fac_max, max(fac_min, safety * (tol / control_error) ** 0.25))
                h = h * factor
        else:
            # При отклонении шага новый шаг только уменьшается.
            factor = max(fac_min, min(1.0, safety * (tol / control_error) ** 0.25))
            h *= factor
            rejected_steps += 1

    return build_integrator_result(
        method=METHOD_NAMES["PCS"],
        mode="PCS",
        tol=tol,
        x_values=x_values,
        state_values=state_values,
        accepted_h=accepted_h,
        accepted_err=accepted_err,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        domain_rejects=domain_rejects,
        min_h_used=min_h_used,
        max_h_used=max_h_used,
        f_c=f_c,
    )


# Коэффициенты метода DOPRI5(4)7F.
C_DOPRI = np.array([0.0, 1/5, 3/10, 4/5, 8/9, 1.0, 1.0], dtype=float)
A21, A31, A32 = 1/5, 3/40, 9/40
A41, A42, A43 = 44/45, -56/15, 32/9
A51, A52, A53, A54 = 19372/6561, -25360/2187, 64448/6561, -212/729
A61, A62, A63, A64, A65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
A71, A72, A73, A74, A75, A76 = 35/384, 0.0, 500/1113, 125/192, -2187/6784, 11/84
B5_DOPRI = np.array([35/384, 0.0, 500/1113, 125/192, -2187/6784, 11/84, 0.0], dtype=float)
B4_DOPRI = np.array([5179/57600, 0.0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40], dtype=float)

def dopri547f_step(x, state, h, f_start=None):
    """Выполняет один шаг метода DOPRI5(4)7F.

    Метод имеет семь стадий и вложенную пару порядков 5 и 4. Если на
    предыдущем принятом шаге была сохранена последняя стадия, она может
    быть передана через f_start. Это реализует свойство FSAL: первая
    стадия нового шага совпадает с последней стадией предыдущего шага.
    """
    # Первая стадия либо вычисляется заново, либо берётся из FSAL-кэша.
    # Во втором случае число новых обращений к правой части уменьшается.
    if f_start is None:
        k1_raw = system_rhs(x, state)
        rhs_evals = 1
    else:
        k1_raw = f_start
        rhs_evals = 0

    # Остальные стадии считаются по таблице Дорманда-Принца.
    k2_raw = system_rhs(x + C_DOPRI[1] * h, state + h * (A21 * k1_raw))
    rhs_evals += 1

    k3_raw = system_rhs(x + C_DOPRI[2] * h, state + h * (A31 * k1_raw + A32 * k2_raw))
    rhs_evals += 1

    k4_raw = system_rhs(
        x + C_DOPRI[3] * h,
        state + h * (A41 * k1_raw + A42 * k2_raw + A43 * k3_raw),
    )
    rhs_evals += 1

    k5_raw = system_rhs(
        x + C_DOPRI[4] * h,
        state + h * (A51 * k1_raw + A52 * k2_raw + A53 * k3_raw + A54 * k4_raw),
    )
    rhs_evals += 1

    k6_raw = system_rhs(
        x + C_DOPRI[5] * h,
        state
        + h
        * (A61 * k1_raw + A62 * k2_raw + A63 * k3_raw + A64 * k4_raw + A65 * k5_raw),
    )
    rhs_evals += 1

    # Седьмая стадия вычисляется в конце шага. Если шаг принят, её можно
    # сохранить как первую стадию следующего шага.
    k7_raw = system_rhs(
        x + C_DOPRI[6] * h,
        state
        + h
        * (
            A71 * k1_raw
            + A72 * k2_raw
            + A73 * k3_raw
            + A74 * k4_raw
            + A75 * k5_raw
            + A76 * k6_raw
        ),
    )
    rhs_evals += 1

    stages = np.empty((7, state.size), dtype=float)
    stages[:] = (k1_raw, k2_raw, k3_raw, k4_raw, k5_raw, k6_raw, k7_raw)

    # Основное приближение имеет пятый порядок, вложенное - четвёртый.
    main_solution = state + h * np.dot(B5_DOPRI, stages)
    embedded_solution = state + h * np.dot(B4_DOPRI, stages)
    control_vector = main_solution - embedded_solution

    step_info = {
        "f_start": k1_raw,
        "f_last": k7_raw,
        "rhs_evals": rhs_evals,
    }

    return main_solution, embedded_solution, control_vector, step_info


def integrate_dopri547f(
    x0=0.0,
    x1=10.0,
    state0=None,
    h0=1e-2,
    tol=1e-5,
    safety=0.9,
    fac_min=0.2,
    fac_max=5.0,
    h_min=1e-14,
    max_attempts=2_000_000,
):
    """Интегрирует задачу методом DOPRI5(4)7F с адаптивным шагом.

    После принятого шага сохраняется последняя стадия. На следующем шаге
    она используется как первая стадия, если это возможно. Так работает
    свойство FSAL и уменьшается число новых вычислений правой части.
    """
    state0 = make_initial_state(state0)

    x = float(x0)
    state = state0.copy()
    h = float(h0)

    x_values = [x]
    state_values = [state.copy()]
    accepted_h = []
    accepted_err = []

    accepted_steps = 0
    rejected_steps = 0
    domain_rejects = 0
    min_h_used = abs(h)
    max_h_used = abs(h)

    f_c = 0
    attempts = 0
    fsal_derivative = None

    while x < x1:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Maximum number of step attempts exceeded.")

        if not np.isfinite(h) or abs(h) < h_min:
            raise RuntimeError(f"Step size became too small or non-finite: h = {h}")

        # Последний шаг может быть укорочен, чтобы точно попасть в x1.
        if x + h > x1:
            h = x1 - x

        min_h_used = min(min_h_used, abs(h))
        max_h_used = max(max_h_used, abs(h))

        try:
            main_solution, embedded_solution, control_vector, step_info = (
                dopri547f_step(x=x, state=state, h=h, f_start=fsal_derivative)
            )
        except ValueError:
            rejected_steps += 1
            domain_rejects += 1
            h *= 0.5
            f_c += 6 if fsal_derivative is not None else 7
            continue

        control_error = max_abs_norm(control_vector)
        f_c += step_info["rhs_evals"]

        if not np.isfinite(control_error):
            rejected_steps += 1
            h *= 0.5
            fsal_derivative = step_info["f_start"]
            continue

        # Шаг принимается, если контрольный член не превышает заданный допуск.
        if control_error <= tol:
            x = x + h
            state = main_solution

            x_values.append(x)
            state_values.append(state.copy())
            accepted_h.append(h)
            accepted_err.append(control_error)

            accepted_steps += 1
            fsal_derivative = step_info["f_last"]

            if control_error == 0.0:
                h = h * fac_max
            else:
                factor = safety * (tol / control_error) ** 0.2
                factor = min(fac_max, max(fac_min, factor))
                h = h * factor
        else:
            # Отклонённый шаг не продвигает решение, поэтому последнюю стадию
            # нельзя использовать как начало следующего принятого шага.
            rejected_steps += 1
            fsal_derivative = step_info["f_start"]
            factor = safety * (tol / control_error) ** 0.2
            factor = max(fac_min, min(1.0, factor))
            h = h * factor

    return build_integrator_result(
        method=METHOD_NAMES["DOPRI"],
        mode="DOPRI",
        tol=tol,
        x_values=x_values,
        state_values=state_values,
        accepted_h=accepted_h,
        accepted_err=accepted_err,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        domain_rejects=domain_rejects,
        min_h_used=min_h_used,
        max_h_used=max_h_used,
        f_c=f_c,
    )


# Коэффициенты классических вложенных пар RKF45 и RKCK45.
EMBEDDED_RK_TABLEAUX = {
    "RKF45": {
        "c": np.array([0.0, 1/4, 3/8, 12/13, 1.0, 1/2], dtype=float),
        "a": [[], [1/4], [3/32, 9/32], [1932/2197, -7200/2197, 7296/2197], [439/216, -8.0, 3680/513, -845/4104], [-8/27, 2.0, -3544/2565, 1859/4104, -11/40]],
        "b_high": np.array([16/135, 0.0, 6656/12825, 28561/56430, -9/50, 2/55], dtype=float),
        "b_low": np.array([25/216, 0.0, 1408/2565, 2197/4104, -1/5, 0.0], dtype=float),
        "error_order": 4,
    },
    "RKCK45": {
        "c": np.array([0.0, 1/5, 3/10, 3/5, 1.0, 7/8], dtype=float),
        "a": [[], [1/5], [3/40, 9/40], [3/10, -9/10, 6/5], [-11/54, 5/2, -70/27, 35/27], [1631/55296, 175/512, 575/13824, 44275/110592, 253/4096]],
        "b_high": np.array([37/378, 0.0, 250/621, 125/594, 0.0, 512/1771], dtype=float),
        "b_low": np.array([2825/27648, 0.0, 18575/48384, 13525/55296, 277/14336, 1/4], dtype=float),
        "error_order": 4,
    },
}

def embedded_rk_step(method_key, x, state, h):
    """Выполняет один шаг RKF45 или RKCK45.

    Оба метода являются шестистадийными вложенными парами 5(4). Поэтому
    для них используется одна общая функция шага, а конкретный метод
    выбирается набором коэффициентов из EMBEDDED_RK_TABLEAUX.
    """
    coeffs = EMBEDDED_RK_TABLEAUX[method_key]
    c = coeffs["c"]
    a = coeffs["a"]
    b_high = coeffs["b_high"]
    b_low = coeffs["b_low"]

    stages = np.empty((len(c), state.size), dtype=float)
    stage_state = np.empty_like(state)

    for stage_index, c_i in enumerate(c):
        # Первая стадия берётся в начальной точке шага. Каждая следующая
        # стадия использует только уже вычисленные стадии, поэтому метод
        # остаётся явным.
        if stage_index == 0:
            stage_state[:] = state
        else:
            stage_increment = np.dot(a[stage_index], stages[:stage_index])
            stage_state[:] = state + h * stage_increment

        stages[stage_index] = system_rhs(x + c_i * h, stage_state)

    # b_high даёт приближение пятого порядка, b_low - вложенное
    # приближение четвёртого порядка. Их разность используется как
    # контрольный член для адаптивного выбора шага.
    main_solution = state + h * np.dot(b_high, stages)
    embedded_solution = state + h * np.dot(b_low, stages)
    control_vector = main_solution - embedded_solution

    return (
        main_solution,
        embedded_solution,
        control_vector,
        {"rhs_evals": len(c)},
    )


def integrate_embedded_rk(
    method_key,
    x0=0.0,
    x1=10.0,
    state0=None,
    h0=1e-2,
    tol=1e-5,
    safety=0.9,
    fac_min=0.2,
    fac_max=5.0,
    h_min=1e-14,
    max_attempts=2_000_000,
):
    """Интегрирует задачу методом RKF45 или RKCK45.

    Конкретный метод выбирается параметром method_key. Общая логика
    адаптивного шага одинакова: построить два приближения, сравнить
    контрольный член с tol и пересчитать шаг по формуле с показателем 1/5.
    """
    state0 = make_initial_state(state0)

    x = float(x0)
    state = state0.copy()
    h = float(h0)

    x_values = [x]
    state_values = [state.copy()]
    accepted_h = []
    accepted_err = []

    accepted_steps = 0
    rejected_steps = 0
    domain_rejects = 0
    min_h_used = abs(h)
    max_h_used = abs(h)

    f_c = 0
    attempts = 0
    error_exponent = 1.0 / (EMBEDDED_RK_TABLEAUX[method_key]["error_order"] + 1.0)

    while x < x1:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Maximum number of step attempts exceeded.")

        if not np.isfinite(h) or abs(h) < h_min:
            raise RuntimeError(f"Step size became too small or non-finite: h = {h}")

        # Последний шаг может быть укорочен, чтобы точно попасть в x1.
        if x + h > x1:
            h = x1 - x

        min_h_used = min(min_h_used, abs(h))
        max_h_used = max(max_h_used, abs(h))

        try:
            main_solution, embedded_solution, control_vector, step_info = (
                embedded_rk_step(
                    method_key=method_key,
                    x=x,
                    state=state,
                    h=h,
                )
            )
        except ValueError:
            rejected_steps += 1
            domain_rejects += 1
            f_c += len(EMBEDDED_RK_TABLEAUX[method_key]["c"])
            h *= 0.5
            continue

        f_c += step_info["rhs_evals"]
        control_error = max_abs_norm(control_vector)

        if not np.isfinite(control_error):
            rejected_steps += 1
            h *= 0.5
            continue

        # Шаг принимается, если контрольный член не превышает заданный допуск.
        if control_error <= tol:
            x = x + h
            state = main_solution

            x_values.append(x)
            state_values.append(state.copy())
            accepted_h.append(h)
            accepted_err.append(control_error)
            accepted_steps += 1

            if control_error == 0.0:
                h = h * fac_max
            else:
                factor = safety * (tol / control_error) ** error_exponent
                factor = min(fac_max, max(fac_min, factor))
                h = h * factor
        else:
            # Для RKF45 и RKCK45 показатель пересчёта шага равен 1/5,
            # потому что контрольный член имеет порядок h^5.
            rejected_steps += 1
            factor = safety * (tol / control_error) ** error_exponent
            factor = max(fac_min, min(1.0, factor))
            h = h * factor

    return build_integrator_result(
        method=METHOD_NAMES[method_key],
        mode=method_key,
        tol=tol,
        x_values=x_values,
        state_values=state_values,
        accepted_h=accepted_h,
        accepted_err=accepted_err,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        domain_rejects=domain_rejects,
        min_h_used=min_h_used,
        max_h_used=max_h_used,
        f_c=f_c,
    )


def enrich_with_exact_solution(result):
    x = result["x"]
    numerical_state = result["state"]

    y_num = state_to_solution(numerical_state)
    y_exact = exact_solution(x)

    abs_error = np.abs(y_num - y_exact)

    result["y_num"] = y_num
    result["y_exact"] = y_exact
    result["abs_error"] = abs_error
    result["max_abs_error_per_component"] = np.max(abs_error, axis=0)
    result["global_max_abs_error"] = float(np.max(abs_error))
    return result

def print_summary(result):
    print("=" * 72)
    print(f"Метод                     : {result['method']}")
    print(f"Допуск                    : {result['tol']:.3e}")
    print(f"Принято шагов             : {result['accepted_steps']}")
    print(f"Отклонено шагов           : {result['rejected_steps']}")
    print(f"Отклонений по области     : {result['domain_rejects']}")
    print(f"Точек сетки               : {len(result['x'])}")
    print(f"f_c                       : {result['f_c']}")
    print(f"Минимальный шаг           : {result['min_h_used']:.6e}")
    print(f"Максимальный шаг          : {result['max_h_used']:.6e}")
    print(f"Максимальная абс. ошибка  : {result['global_max_abs_error']:.6e}")
    print()

    labels = ["y1", "y2", "y3", "y4"]
    print("Максимальная абсолютная ошибка по компонентам:")
    for j, name in enumerate(labels):
        print(f"  {name:>2} : {result['max_abs_error_per_component'][j]:.6e}")
    print("=" * 72)


def save_figure(fig, filename, save=False, output_dir="."):
    if save:
        path = f"{output_dir.rstrip('/')}/{filename}"
        fig.savefig(path, dpi=300, bbox_inches="tight")


def finish_figure(fig, filename=None, save=False, output_dir=".", show=True):
    if filename is not None:
        save_figure(fig, filename, save=save, output_dir=output_dir)
    if show:
        plt.show()
    else:
        plt.close(fig)


STEP_FIGURE_FILES = {
    "DOPRI": "step_size_dopri547f.png",
    "RKF45": "step_size_rkf45.png",
    "RKCK45": "step_size_rkck45.png",
    "PCS": "step_size_pc535f.png",
}


def plot_step_size_by_method(results, tol, save=False, output_dir=".", show=True):
    for method_key in METHOD_ORDER:
        result = results[method_key]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))

        ax.plot(result["x"][:-1], result["accepted_h"], linewidth=1.2)
        ax.set_title(f"Изменение шага: {METHOD_NAMES[method_key]}")
        ax.set_xlabel("x")
        ax.set_ylabel("h(x)")
        ax.grid(True, alpha=0.6)

        fig.tight_layout()
        finish_figure(
            fig,
            filename=STEP_FIGURE_FILES[method_key],
            save=save,
            output_dir=output_dir,
            show=show,
        )


def plot_accuracy_vs_tol(table_long, save=False, output_dir=".", show=True):
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for method_key in PLOT_ORDER:
        subset = table_long[table_long["mode"] == method_key].sort_values("-lg(tol)")
        ax.plot(
            subset["-lg(tol)"],
            subset["-lg(E)"],
            marker="o",
            markersize=6 if method_key == "DOPRI" else 5,
            label=METHOD_NAMES[method_key],
            **LINE_STYLES[method_key],
        )

    ax.set_title("Зависимость точности от величины допуска")
    ax.set_xlabel("-lg(tol)")
    ax.set_ylabel("-lg(E)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    finish_figure(
        fig,
        filename="four_methods_accuracy_vs_tol.png",
        save=save,
        output_dir=output_dir,
        show=show,
    )


def plot_cost_vs_tol(table_long, save=False, output_dir=".", show=True):
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for method_key in PLOT_ORDER:
        subset = table_long[table_long["mode"] == method_key].sort_values("-lg(tol)")
        ax.plot(
            subset["-lg(tol)"],
            subset["f_c"],
            marker="o",
            markersize=6 if method_key == "DOPRI" else 5,
            label=METHOD_NAMES[method_key],
            **LINE_STYLES[method_key],
        )

    ax.set_title("Зависимость вычислительных затрат от величины допуска")
    ax.set_xlabel("-lg(tol)")
    ax.set_ylabel("f_c")
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    finish_figure(
        fig,
        filename="four_methods_cost_vs_tol.png",
        save=save,
        output_dir=output_dir,
        show=show,
    )


def plot_efficiency_comparison(table_long, save=False, output_dir=".", show=True):
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    for method_key in PLOT_ORDER:
        subset = table_long[table_long["mode"] == method_key].sort_values("f_c")
        ax.plot(
            subset["f_c"],
            subset["-lg(E)"],
            marker="o",
            markersize=6 if method_key == "DOPRI" else 5,
            label=METHOD_NAMES[method_key],
            **LINE_STYLES[method_key],
        )

    ax.set_title("Зависимость точности от вычислительных затрат")
    ax.set_xlabel("f_c")
    ax.set_ylabel("-lg(E)")
    ax.set_xscale("log")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    finish_figure(
        fig,
        filename="four_methods_efficiency.png",
        save=save,
        output_dir=output_dir,
        show=show,
    )


def plot_study_figures(table_long, save=False, output_dir=".", show=True):
    plot_accuracy_vs_tol(table_long, save=save, output_dir=output_dir, show=show)
    plot_cost_vs_tol(table_long, save=save, output_dir=output_dir, show=show)
    plot_efficiency_comparison(table_long, save=save, output_dir=output_dir, show=show)


def integrate_by_method(method, tol, h0=None):
    state0 = DEFAULT_STATE.copy()
    h0 = choose_initial_step(method, tol) if h0 is None else h0
    common = dict(x0=DEFAULT_X0, x1=DEFAULT_X1, state0=state0, h0=h0, tol=tol)

    if method == "DOPRI":
        result = integrate_dopri547f(**common, safety=0.9, fac_min=0.2, fac_max=5.0)
    elif method == "PCS":
        result = integrate_pc535f(**common, safety=0.82, fac_min=0.2, fac_max=1.6)
    elif method == "RKF45":
        result = integrate_embedded_rk("RKF45", **common, safety=0.9, fac_min=0.2, fac_max=5.0)
    elif method == "RKCK45":
        result = integrate_embedded_rk("RKCK45", **common, safety=0.9, fac_min=0.2, fac_max=5.0)
    else:
        raise ValueError(f"Unknown method: {method}")

    return enrich_with_exact_solution(result)


def run_diagnostics(tol=1e-5, save_figures=False, output_dir=".", show_figures=True):
    results = {}

    for method in METHOD_ORDER:
        print(f"Интегрирование: {METHOD_NAMES[method]}, tol = {tol:.1e}")
        result = integrate_by_method(method=method, tol=tol)
        print_summary(result)
        results[method] = result

    plot_step_size_by_method(
        results,
        tol=tol,
        save=save_figures,
        output_dir=output_dir,
        show=show_figures,
    )
    return results


def run_single_study_row(method, tol):
    result = integrate_by_method(method=method, tol=tol)
    return {
        "mode": method,
        "method": result["method"],
        "tol": result["tol"],
        "-lg(tol)": -math.log10(result["tol"]),
        "-lg(E)": -math.log10(result["global_max_abs_error"]),
        "f_c": result["f_c"],
        "accepted_steps": result["accepted_steps"],
        "rejected_steps": result["rejected_steps"],
        "domain_rejects": result["domain_rejects"],
        "min_h_used": result["min_h_used"],
        "max_h_used": result["max_h_used"],
        "global_max_abs_error": result["global_max_abs_error"],
    }


def build_summary_table(table_long):
    wide_error = table_long.pivot(index="-lg(tol)", columns="method", values="-lg(E)")
    wide_cost = table_long.pivot(index="-lg(tol)", columns="method", values="f_c")

    summary_table = pd.DataFrame({"-lg(tol)": wide_error.index})
    for method_name in METHOD_NAMES.values():
        summary_table[f"{method_name}_-lg(E)"] = wide_error[method_name].values
    for method_name in METHOD_NAMES.values():
        summary_table[f"{method_name}_f_c"] = wide_cost[method_name].values
    return summary_table


def run_study_all(
    levels=np.arange(4.5, 12.0 + 0.5, 0.5),
    save_csv=True,
    save_figures=False,
    output_dir=".",
    show_figures=True,
):
    rows = []

    for method in METHOD_ORDER:
        print(f"\nЗапуск серии расчётов для {METHOD_NAMES[method]}")
        for level in levels:
            tol = 10.0 ** (-level)
            print(f"  tol = {tol:.1e}")
            rows.append(run_single_study_row(method=method, tol=tol))

    table_long = pd.DataFrame(rows)
    table_long = table_long.sort_values(
        ["mode", "tol"], ascending=[True, False]
    ).reset_index(drop=True)
    summary_table = build_summary_table(table_long)

    if save_csv:
        table_long.to_csv(f"{output_dir.rstrip('/')}/four_methods_detailed.csv", index=False)
        summary_table.to_csv(f"{output_dir.rstrip('/')}/four_methods_summary.csv", index=False)
        print("\nСохранены файлы:")
        print("  four_methods_detailed.csv")
        print("  four_methods_summary.csv")

    print("\nПодробная таблица результатов:")
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        320,
        "display.float_format",
        lambda x: f"{x:.6e}",
    ):
        print(table_long)

    print("\nСводная таблица сравнения методов:")
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        320,
        "display.float_format",
        lambda x: f"{x:.6e}",
    ):
        print(summary_table)

    plot_study_figures(
        table_long,
        save=save_figures,
        output_dir=output_dir,
        show=show_figures,
    )
    return table_long, summary_table


if __name__ == "__main__":
    MODE = "all"
    SAVE_FIGURES = True
    SHOW_FIGURES = False
    OUTPUT_DIR = "."
    DIAG_TOL = 1e-5

    if MODE == "study":
        run_study_all(
            save_csv=True,
            save_figures=SAVE_FIGURES,
            output_dir=OUTPUT_DIR,
            show_figures=SHOW_FIGURES,
        )
    elif MODE == "diagnostics":
        run_diagnostics(
            tol=DIAG_TOL,
            save_figures=SAVE_FIGURES,
            output_dir=OUTPUT_DIR,
            show_figures=SHOW_FIGURES,
        )
    elif MODE == "all":
        run_study_all(
            save_csv=True,
            save_figures=SAVE_FIGURES,
            output_dir=OUTPUT_DIR,
            show_figures=SHOW_FIGURES,
        )
        run_diagnostics(
            tol=DIAG_TOL,
            save_figures=SAVE_FIGURES,
            output_dir=OUTPUT_DIR,
            show_figures=SHOW_FIGURES,
        )
    else:
        raise ValueError("MODE must be 'study', 'diagnostics', or 'all'")
