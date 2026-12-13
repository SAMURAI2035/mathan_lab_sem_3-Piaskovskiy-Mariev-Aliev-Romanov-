"""Численные методы."""

from bisect import bisect_right
from math import isfinite, pi, sin

import numpy as np


def integrate_box(function, bounds, n, method="midpoint"):
    """Квадратуры по сетке."""
    axes = []
    weights = []
    cell_volume = 1.0
    for lower, upper in bounds:
        step = (upper - lower) / n
        cell_volume *= step
        if method == "midpoint":
            axes.append(lower + step * (np.arange(n) + 0.5))
            weights.append(np.ones(n))
        elif method == "trapezoid":
            axes.append(np.linspace(lower, upper, n + 1))
            weight = np.ones(n + 1)
            weight[[0, -1]] = 0.5
            weights.append(weight)
        else:
            raise ValueError(f"Unknown quadrature method: {method}")
    coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)
    weight_grid = np.meshgrid(*weights, indexing="ij", sparse=True)
    values = np.asarray(function(*coordinates), dtype=float)
    for weight in weight_grid:
        values = values * weight
    return float(cell_volume * np.sum(values))


def finite_gradient(function, point, steps, method="central"):
    point = np.asarray(point, dtype=float)
    steps = np.broadcast_to(steps, point.shape)
    offsets = np.diag(steps)
    if method == "forward":
        base = function(point)
        return np.array([(function(point + offset) - base) / h
                         for offset, h in zip(offsets, steps)])
    if method == "central":
        return np.array([(function(point + offset) - function(point - offset)) / (2 * h)
                         for offset, h in zip(offsets, steps)])
    raise ValueError(f"Unknown difference method: {method}")


def delay_at(load, resource, mu):
    return 1.0 / (mu * resource - load)


def taylor_in_load(increment, reserve, order):
    ratio = np.asarray(increment) / reserve
    return sum(ratio**power for power in range(order + 1)) / reserve


def equilibrium(load, mu, target):
    return np.array([target / (1 - target), load / (mu * target)])


def regulator_constants(load, target):
    damping = load * (1 - target)**2 / target
    return damping, damping / 4


def regulator_eigenvalues(load, target, gain):
    damping, _ = regulator_constants(load, target)
    discriminant = np.lib.scimath.sqrt(damping * (damping - 4 * gain))
    return np.array([(-damping + discriminant) / 2, (-damping - discriminant) / 2])


def euler_regulator(load, mu, target, gain, dt, count, initial):
    queue, resource = initial
    history = [(queue, resource)]
    for _ in range(count):
        utilization = queue / (1 + queue)
        queue, resource = (
            queue + dt * (load - mu * resource * utilization),
            resource + dt * gain * resource * (utilization / target - 1),
        )
        if not (isfinite(queue) and isfinite(resource) and queue >= 0 and resource > 0):
            break
        history.append((queue, resource))
    return dt * np.arange(len(history)), np.asarray(history)


def estimate_euler_map(load, mu, target, gain, dt, perturbation=1e-5):
    center = equilibrium(load, mu, target)
    offsets = perturbation * np.diag(center)
    columns = []
    for offset, width in zip(offsets, np.diag(offsets)):
        _, positive = euler_regulator(load, mu, target, gain, dt, 1, center + offset)
        _, negative = euler_regulator(load, mu, target, gain, dt, 1, center - offset)
        columns.append((positive[1] - negative[1]) / (2 * width))
    return np.column_stack(columns)


def bisect_crossing(function, lower, upper, iterations=38):
    if not function(lower) <= 0 < function(upper):
        raise ValueError("The search interval does not bracket the crossing")
    for _ in range(iterations):
        middle = (lower + upper) / 2
        if function(middle) > 0:
            upper = middle
        else:
            lower = middle
    return (lower + upper) / 2


def resource_cost(resources, load, rates, cost, penalty):
    reserve = np.asarray(rates) * resources - load
    if np.any(reserve <= 0):
        return float("inf")
    return float(cost * np.sum(resources) + penalty * load * np.sum(1 / reserve))


def resource_gradient(resources, load, rates, cost, penalty):
    rates = np.asarray(rates)
    reserve = rates * resources - load
    return cost - penalty * load * rates / reserve**2


def gradient_descent(objective, gradient, initial, step, tolerance, limit,
                     backtrack=False):
    point = np.asarray(initial, dtype=float)
    value = objective(point)
    path = [point.copy()]
    for iteration in range(limit):
        derivative = gradient(point)
        norm = np.linalg.norm(derivative)
        if norm <= tolerance:
            return np.asarray(path), "gradient"
        size = step(iteration)
        while True:
            candidate = point - size * derivative
            candidate_value = objective(candidate)
            if not backtrack or candidate_value <= value - 1e-4 * size * norm**2:
                break
            size *= 0.5
            if size < 1e-12:
                return np.asarray(path), "line search"
        if not isfinite(candidate_value):
            raise ValueError("Descent left the domain of the objective")
        point, value = candidate, candidate_value
        path.append(point.copy())
    return np.asarray(path), "iteration limit"


DAY = 86400
SPIKE_START = 43200
SPIKE_END = 50400


def daily_traffic_mesh(base_load, coarse_step, fine_step, transition_time=2):
    """Мелкий шаг у скачков трафика."""
    times = [0.0]
    flows = []
    corners = (0, SPIKE_START, SPIKE_END, DAY)
    for start, end in zip(corners, corners[1:]):
        transition_end = start + transition_time
        fine_times = np.linspace(start, transition_end, round(transition_time / fine_step) + 1)
        segment_endpoints = list(fine_times[1:]) + list(np.arange(
            transition_end + coarse_step, end, coarse_step)) + [float(end)]
        spike = float(start == SPIKE_START)
        for time in segment_endpoints:
            times.append(float(time))
            flows.append(base_load * (1 + 0.2 * sin(2 * pi * time / DAY) + spike))
    return times, flows


def _implicit_delayed_step(queue, resource, flow, mu, target, gain, dt, offset, weight):
    """Неявный шаг Эйлера."""
    scale = dt * gain
    capacity = queue + dt * flow
    lower, upper = 0.0, capacity
    limiting_load = target * (1 + 1 / scale)
    if weight > 0 and limiting_load < 1:
        upper = min(upper, (limiting_load / (1 - limiting_load) - offset) / weight)
    if upper <= 0:
        raise ArithmeticError("No positive implicit update")
    updated = min(queue, upper)
    for _ in range(50):
        delayed = offset + weight * updated
        divisor = 1 - scale * (delayed / ((1 + delayed) * target) - 1)
        utilization = updated / (1 + updated)
        residual = (capacity - updated) * divisor - dt * mu * resource * utilization
        if residual > 0:
            lower = updated
        else:
            upper = updated
        slope = (divisor + (capacity - updated) * scale * weight
                 / (target * (1 + delayed)**2) + dt * mu * resource / (1 + updated)**2)
        if divisor > 0 and abs(residual) <= 2e-13 * (1 + dt * mu * resource):
            next_resource = (capacity - updated) / (dt * mu * utilization)
            if next_resource > 0 and isfinite(next_resource):
                return updated, next_resource
            break
        candidate = updated + residual / slope if slope > 0 else float("nan")
        updated = candidate if lower < candidate < upper else (lower + upper) / 2
    raise ArithmeticError("The implicit update did not converge to a positive state")


def simulate_delayed(mesh, mu, target, gain, lag, history, cost, penalty,
                     keep_history=False):
    """Суточная симуляция с задержкой."""
    times, flows = mesh
    if not (0 < target < 1 and gain > 0 and lag > 0):
        raise ValueError("Expected 0 < target < 1, positive gain and positive delay")
    queue, resource = map(float, history)
    queues = [queue]
    resources = [resource] if keep_history else None
    previous_cost = cost * resource + penalty * queue
    total = 0.0
    for index, (time, flow) in enumerate(zip(times[1:], flows)):
        last_time = times[index]
        dt = time - last_time
        delayed_time = time - lag
        if delayed_time <= 0:
            offset, weight = queues[0], 0.0
        elif delayed_time >= last_time:
            weight = (delayed_time - last_time) / dt
            offset = (1 - weight) * queue
        else:
            left = bisect_right(times, delayed_time, 0, index + 1) - 1
            fraction = (delayed_time - times[left]) / (times[left + 1] - times[left])
            offset = queues[left] + fraction * (queues[left + 1] - queues[left])
            weight = 0.0
        queue, resource = _implicit_delayed_step(
            queue, resource, flow, mu, target, gain, dt, offset, weight)
        queues.append(queue)
        if keep_history:
            resources.append(resource)
        new_cost = cost * resource + penalty * queue
        total += 0.5 * dt * (previous_cost + new_cost)
        previous_cost = new_cost
    mean = total / times[-1]
    if keep_history:
        return mean, np.asarray(times), np.asarray(queues), np.asarray(resources)
    return mean
