"""Таблицы и графики."""

from functools import lru_cache, partial
from math import pi
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solution as sol


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
LOAD, MU, RESOURCE = 600.0, 80.0, 8.0
RATES = np.array([MU, 120.0])
COST = PENALTY = 1.0
TOTAL_RESOURCE = 16.0
RESERVE = MU * RESOURCE - LOAD
TARGETS = (0.6, 0.75, 0.9)
LAG = 0.03
FINE_MESH = (10, 0.00125)
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    "figure.constrained_layout.use": True, "savefig.dpi": 155,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(name, figure):
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)


def fmt(value):
    if value == 0:
        return "0"
    if 1e-4 <= abs(value) < 1e5:
        return f"{value:.8f}".rstrip("0").rstrip(".")
    mantissa, exponent = f"{value:.4e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def row(*values):
    return " & ".join(
        value if isinstance(value, str) else f"${fmt(value)}$" for value in values
    ) + r" \\"


def save_macros(macros):
    with (ROOT / "results.tex").open("w", encoding="utf-8", newline="\n") as output:
        output.write("% Сгенерировано командой python experiments.py.\n")
        for key, value in macros.items():
            output.write(rf"\newcommand{{\{key}}}{{%" + "\n" + value + "\n}\n")


def quadrature_table(macros, key, function, bounds, exact, sizes, methods, normalized):
    table = []
    figure, axis = plt.subplots(figsize=(4.8, 2.85))
    for method, label in methods:
        steps, errors = [], []
        for n in sizes:
            widths = [(right - left) / n for left, right in bounds]
            value = sol.integrate_box(function, bounds, n, method)
            error = abs(value - exact)
            table.append(row(label, n, "$(" + ", ".join(fmt(w) for w in widths) + ")$",
                             value, error, error / abs(exact)))
            steps.append(1 / n if normalized else max(widths))
            errors.append(error)
        positive = np.asarray(errors) > 0
        axis.loglog(np.asarray(steps)[positive], np.asarray(errors)[positive],
                    "o-", label=label)
        assert all(later <= earlier for earlier, later in zip(errors, errors[1:]))
    axis.set(xlabel="Шаг $h$", ylabel="Абсолютная ошибка")
    axis.legend()
    save(key.lower(), figure)
    macros[key] = "\n".join(table)


def draw_box(axis, angle):
    for height in (0, 1):
        x, y = np.array([[0, 2, 2, 0, 0], [0, 0, 3, 3, 0]])
        xx, yy = x * np.cos(angle) - y * np.sin(angle), x * np.sin(angle) + y * np.cos(angle)
        axis.plot(xx, yy, np.full_like(xx, height), color="#195981")
    for x, y in zip(xx[:-1], yy[:-1]):
        axis.plot([x, x], [y, y], [0, 1], color="#195981")
    axis.set_box_aspect((np.ptp(xx), np.ptp(yy), 1))


def geometry_figures():
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, x, y, title in (
        (axes[0], [0, 2, 2, 0, 0], [0, 0, 3, 3, 0], "Прямоугольник"),
        (axes[1], [0, 2, 0, 0], [0, 0, 3, 0], "Треугольник"),
    ):
        ax.fill(x, y, color="#b4d9eb", edgecolor="#195981", linewidth=1.6)
        ax.set(xlabel="$x$", ylabel="$y$", xlim=(-0.25, 2.3), ylim=(-0.25, 3.3), title=title)
        ax.set_aspect("equal")
    save("plane_regions", fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), subplot_kw={"projection": "3d"})
    for ax, angle, labels in zip(axes, (pi / 3, 0), (("x", "y", "z"), ("u", "v", "w"))):
        draw_box(ax, angle)
        ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])
    save("rotated_box", fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), subplot_kw={"projection": "3d"})
    theta, z = np.meshgrid(np.linspace(0, pi, 41), np.linspace(0, 3, 16))
    ax = axes[0]
    ax.plot_surface(np.cos(theta), np.sin(theta), z, color="#3894b9", alpha=.55)
    x, z = np.meshgrid(np.linspace(-1, 1, 19), np.linspace(0, 3, 16))
    ax.plot_surface(x, np.zeros_like(x), z, color="#276388", alpha=.3)
    ax.set(title="Полуцилиндр", xlabel="$x$", ylabel="$y$", zlabel="$z$",
           xlim=(-1, 1), ylim=(0, 1), zlim=(0, 3))
    ax.set_box_aspect((2, 1, 3))
    theta, phi = np.meshgrid(np.linspace(0, 2*pi, 49), np.linspace(0, pi/2, 25))
    ax = axes[1]
    ax.plot_surface(np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi),
                    color="#3894b9", alpha=.65)
    ax.plot(np.cos(theta[-1]), np.sin(theta[-1]), np.zeros(theta.shape[1]), color="#195981")
    ax.set(title="Верхнее полушарие", xlabel="$x$", ylabel="$y$", zlabel="$z$",
           xlim=(-1, 1), ylim=(-1, 1), zlim=(0, 1))
    ax.set_box_aspect((2, 2, 1))
    save("curved_regions", fig)


def integral_experiments(macros):
    geometry_figures()
    methods = (("midpoint", "Прям."), ("trapezoid", "Трап."))
    quadrature_table(macros, "RectangleRows", lambda x, y: x*x + x*y + y*y,
                     [(0, 2), (0, 3)], 35, (4, 8, 16, 32, 64), methods, False)
    quadrature_table(macros, "TriangleRows", lambda x, y: (2*x+3*(1-x)*y)*6*(1-x),
                     [(0, 1), (0, 1)], 5, (4, 8, 16, 32, 64), methods, True)
    volumes = []
    cases = (
        ("RotationRows", "Параллелепипед", lambda u,v,w: u*u+v*v+w*w,
         [(0, 2), (0, 3), (0, 1)], 28, lambda u,v,w: 1, 6),
        ("CylinderRows", "Полуцилиндр", lambda r,t,z: (1+r*r+z)*r,
         [(0, 1), (0, pi), (0, 3)], 9*pi/2, lambda r,t,z: r, 3*pi/2),
        ("SphereRows", "Полушарие", lambda r,t,p: r**4*np.cos(p)**2*np.sin(p),
         [(0, 1), (0, 2*pi), (0, pi/2)], 2*pi/15, lambda r,t,p: r*r*np.sin(p), 2*pi/3),
    )
    for key, label, integrand, bounds, exact, jacobian, exact_volume in cases:
        quadrature_table(macros, key, integrand, bounds, exact, (8, 16, 32, 64),
                         methods[:1], True)
        for n in (8, 16, 32, 64):
            estimate = sol.integrate_box(jacobian, bounds, n)
            error = abs(estimate - exact_volume)
            volumes.append(row(label, n, exact_volume, estimate, error, error / exact_volume))
    macros["VolumeRows"] = "\n".join(volumes)


def sensitivity_experiments(macros):
    loads = np.linspace(540, 660, 200)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for milliseconds in (8, 15, 25, 50, 100):
        ax.plot(loads, (loads + 1000 / milliseconds) / MU, label=f"{milliseconds} мс")
    ax.plot(LOAD, RESOURCE, "ko", label="Рабочая точка")
    ax.set(xlabel="$\u03bb$, запросов/с", ylabel="$c$, реплик")
    ax.legend(ncol=2)
    save("delay_levels", fig)

    steps = np.logspace(-13, 1, 113)
    function = lambda point: sol.delay_at(*point, MU)
    point = np.array([LOAD, RESOURCE])
    exact = np.array([1, -MU]) / RESERVE**2
    fig, ax = plt.subplots(figsize=(5.4, 3.05))
    entries = []
    for method, label in (("forward", "Односторонняя"), ("central", "Центральная")):
        errors = [abs(sol.finite_gradient(function, point, (h, .001), method)[0] - exact[0])
                  for h in steps]
        best = int(np.argmin(errors))
        ax.loglog(steps, errors, label=label)
        ax.scatter(steps[best], errors[best], s=25)
        gradient = sol.finite_gradient(function, point, (steps[best], 1e-5), method)
        entries.append(row(label, steps[best], gradient[0], errors[best],
                           errors[best] / abs(exact[0]), gradient[1]))
    macros["DifferenceRows"] = "\n".join(entries)
    ax.set(xlabel="$h_\u03bb$, запросов/с", ylabel="Абсолютная ошибка")
    ax.legend()
    save("differences", fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.05))
    increments = RESERVE * (1 - np.geomspace(.975, .001, 180))
    exact = 1 / (RESERVE - increments)
    for order in range(1, 4):
        errors = abs(sol.taylor_in_load(increments, RESERVE, order) - exact)
        ax.semilogy(increments, errors, label=f"Порядок {order}")
    ax.axvline(20, color="grey", linestyle=":", label="$h=s/2$")
    ax.set(xlabel="$h$, запросов/с", ylabel="Абсолютная ошибка, с")
    ax.legend()
    save("taylor", fig)


def stability_experiments(macros):
    target = .75
    _, threshold = sol.regulator_constants(LOAD, target)
    gain = 2 * threshold
    exact_step = min(-2 * value.real / abs(value)**2
                     for value in sol.regulator_eigenvalues(LOAD, target, gain))

    def growth(dt):
        step_map = sol.estimate_euler_map(LOAD, MU, target, gain, dt)
        return max(abs(np.linalg.eigvals(step_map))) - 1

    estimated_step = sol.bisect_crossing(growth, exact_step / 5, 1.2 * exact_step)
    step_error = abs(exact_step - estimated_step)
    macros["EulerNumbers"] = row(target, gain, exact_step, estimated_step,
                                 step_error, step_error / exact_step)
    assert step_error < 1e-7
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.1, 4.3))
    initial = sol.equilibrium(LOAD, MU, target) * np.array([1.0001, .99995])
    for multiplier in (.96, 1.04):
        dt = multiplier * exact_step
        time, history = sol.euler_regulator(LOAD, MU, target, gain, dt, 28, initial)
        for index, ax in enumerate(axes):
            ax.plot(time, history[:, index], ".-", label=f"$\u0394t={dt:.5f}$ с")
    axes[0].set_ylabel("$q(t)$, запросов")
    axes[1].set(xlabel="$t$, с", ylabel="$c(t)$, реплик")
    axes[0].legend()
    save("euler", fig)

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8), sharey=True)
    for target, ax in zip(TARGETS, axes):
        damping, exact = sol.regulator_constants(LOAD, target)
        dt = .025 / damping

        def negative_discriminant(gain):
            update = sol.estimate_euler_map(LOAD, MU, target, gain, dt)
            local = (update - np.eye(2)) / dt
            return 4*np.linalg.det(local) - np.trace(local)**2

        estimate = sol.bisect_crossing(negative_discriminant, exact*.5, exact*2)
        assert abs(estimate - exact) < 1e-5
        q, c = sol.equilibrium(LOAD, MU, target)
        error = abs(estimate - exact)
        rows.append(row(target, q, c, damping, exact, estimate, error, error / exact))
        for factor in (.7, 2.5):
            time, trajectory = sol.euler_regulator(
                LOAD, MU, target, factor*exact, dt, 500, (1.001*q, c))
            ax.plot(damping*time, (trajectory[:, 0]-q)/(.001*q),
                    label=rf"$k={factor}k_*$")
        ax.set(title=f"$u_0={target}$", xlabel="$At$")
    axes[0].set_ylabel("Относительное отклонение от $q^*$")
    axes[0].legend(loc="upper right", fontsize=8)
    save("flapping", fig)
    macros["FlappingRows"] = "\n".join(rows)


def optimize_resources(macros):
    base = LOAD / RATES
    exact = base + np.sqrt(PENALTY*base/COST)
    optimum_target = base[0]/exact[0]
    _, initial_gain = sol.regulator_constants(LOAD, optimum_target)
    objective = partial(sol.resource_cost, load=LOAD, rates=RATES, cost=COST, penalty=PENALTY)
    gradient = partial(sol.resource_gradient, load=LOAD, rates=RATES, cost=COST, penalty=PENALTY)
    restricted = base + (TOTAL_RESOURCE-np.sum(base))*np.sqrt(base)/np.sum(np.sqrt(base))
    macros["ResourceRows"] = "\n".join([
        row("Без ограничения", *exact, objective(exact)),
        row("При $c_1+c_2=16$", *restricted, objective(restricted)),
    ])
    schemes = (("Постоянный", lambda _: .5), ("Убывающий", lambda i: .8/(1+.012*i)))
    x, y = np.meshgrid(np.linspace(8.2, 11.6, 130), np.linspace(5.5, 10.4, 130))
    costs = x+y + base[0]/(x-base[0]) + base[1]/(y-base[1])
    fig, ax = plt.subplots(figsize=(5.7, 3.4))
    lines = ax.contour(x, y, costs, levels=[23, 24, 25, 26, 28, 31, 35, 40])
    ax.clabel(lines, fontsize=7)
    rows = []
    for label, step in schemes:
        path, stop = sol.gradient_descent(objective, gradient, [10, 10], step, 1e-8, 800)
        assert stop == "gradient" and np.max(np.abs(path[-1]-exact)) < 1e-6
        rows.append(row(label, len(path)-1, *path[-1], objective(path[-1]),
                        np.max(np.abs(path[-1]-exact))))
        ax.plot(*path.T, ".-", label=label, markersize=3)
    ax.plot(*exact, "ko", label="Аналитический минимум")
    ax.set(xlabel="$c_1$, реплик", ylabel="$c_2$, реплик")
    ax.legend(fontsize=8)
    save("resource_descent", fig)
    macros["DescentRows"] = "\n".join(rows)
    return optimum_target, initial_gain


def delayed_experiment(macros, initial_target, initial_gain):
    initial = np.array([initial_target, initial_gain])
    history = sol.equilibrium(LOAD, MU, initial_target)
    scales = np.array([.0001, 3.0])

    def evaluate(target, gain, mesh):
        if not (0 < target < 1 and gain > 0):
            return float("inf")
        try:
            mean, times, queues, _ = sol.simulate_delayed(
                mesh, MU, target, gain, LAG, history, COST, PENALTY, keep_history=True)
        except ArithmeticError:
            return float("inf")
        # Проверяем затухание перед крупным шагом.
        center = target / (1 - target)
        for start in (0, sol.SPIKE_START, sol.SPIKE_END):
            tail = (times >= start + 5) & (times <= start + 6)
            if np.max(np.abs(queues[tail] - center)) > .05:
                return float("inf")
        return mean

    @lru_cache(maxsize=None)
    def objective_value(u, k):
        return evaluate(u, k, mesh)

    mesh = sol.daily_traffic_mesh(LOAD, *FINE_MESH, transition_time=6)

    def objective(point):
        return 1e6 * objective_value(*(initial + scales*point))

    gradient = partial(sol.finite_gradient, objective, steps=(.1, .03))
    path, stop = sol.gradient_descent(objective, gradient, [0, 0], lambda _: .5,
                                     .004, 75, backtrack=True)
    derivative = float(np.linalg.norm(gradient(path[-1])))
    parameters = initial + path * scales
    final = parameters[-1]
    assert stop == "gradient" and objective_value(*final) < objective_value(*initial)

    rows = []
    for coarse, fine in ((20, .0025), FINE_MESH, (5, .000625)):
        current = sol.daily_traffic_mesh(LOAD, coarse, fine, transition_time=6)
        start_value, finish_value = (evaluate(*p, current) for p in (initial, final))
        assert finish_value < start_value < float("inf")
        rows.append(row(coarse, fine, len(current[1]), start_value, finish_value,
                        start_value-finish_value))
    macros["DailyMeshRows"] = "\n".join(rows)
    macros["DailyRun"] = row(*initial, *final, len(path)-1, derivative)
    macros["DailyLoss"] = fmt((objective_value(*initial)-objective_value(*final))
                             / objective_value(*initial) * 100)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    targets = np.linspace(initial_target-.003, final[0]+.003, 16)
    gains = np.linspace(10, max(36, final[1]+4), 16)
    baseline = objective_value(*final)
    differences = np.array([[1e5*(objective_value(u,k)-baseline)
                             for u in targets] for k in gains])
    contour = ax.contour(targets, gains, np.ma.masked_invalid(differences),
                         levels=[2, 6, 12, 24, 50, 100, 250, 500, 1000])
    ax.clabel(contour, fontsize=7)
    ax.plot(*parameters.T, ".-", color="#b44b25", label="Траектория", markersize=3)
    ax.plot(*initial, "ko", label="Исходная настройка")
    ax.plot(*final, "k*", markersize=10, label="Найденная настройка")
    ax.set(xlabel="$u_0$", ylabel="$k$, 1/с")
    ax.legend(fontsize=8, loc="best")
    save("daily_descent", fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85))
    _, times, queue, replicas = sol.simulate_delayed(
        mesh, MU, *final, LAG, history, COST, PENALTY, keep_history=True)
    mask = (times >= sol.SPIKE_END) & (times <= sol.SPIKE_END+.6)
    axes[0].plot((times[mask]-sol.SPIKE_END), queue[mask], label="Очередь")
    axes[0].plot((times[mask]-sol.SPIKE_END), replicas[mask], label="Ресурс")
    axes[0].set(xlabel="Время после спада, с", ylabel="Запросы / реплики")
    axes[0].legend(fontsize=8)
    axes[1].plot(times[1:]/3600, mesh[1])
    axes[1].set(xlabel="Время, ч", ylabel="Трафик, запросов/с")
    save("daily_traffic", fig)


def main():
    macros = {"RuntimeVersions": ", ".join((
        platform.system() + " " + platform.release(), "Python " + platform.python_version(),
        "NumPy " + np.__version__, "Matplotlib " + matplotlib.__version__))}
    for name, run in (("1-2: quadratures", integral_experiments),
                      ("3.1-3.2, 3.5: sensitivity", sensitivity_experiments),
                      ("3.3, 3.5: stability", stability_experiments)):
        print(name, flush=True)
        run(macros)
    print("3.4-3.5: resource optimization", flush=True)
    target, gain = optimize_resources(macros)
    print("3.6: daily simulation and optimization", flush=True)
    delayed_experiment(macros, target, gain)
    save_macros(macros)
    print("Figures and results.tex written successfully.", flush=True)


if __name__ == "__main__":
    main()
