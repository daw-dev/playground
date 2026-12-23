import random
from math import comb
from typing import cast

def solve_set_cover(
    universe: set[str],
    subsets: dict[str, set[str]],
    costs: dict[str, float] | None = None,
) -> set[str]:
    from ortools.linear_solver import pywraplp

    costs = costs or {}

    # Every element must be coverable by at least one subset.
    uncovered = {
        element
        for element in universe
        if not any(element in subset for subset in subsets.values())
    }
    if uncovered:
        raise ValueError(f"No subset covers: {sorted(uncovered)}")

    solver = cast(pywraplp.Solver | None, pywraplp.Solver.CreateSolver("SCIP"))

    if not solver:
        raise RuntimeError("SCIP is unavailable")

    # One 0/1 decision variable per subset.
    choose = {
        name: solver.BoolVar(f"choose_{name}")
        for name in subsets
    }

    # Each element must be covered at least once.
    for element in universe:
        solver.Add(
            sum(
                choose[name]
                for name, subset in subsets.items()
                if element in subset
            )
            >= 1
        )

    # Minimize total cost. Defaults to cost 1, giving minimum-cardinality cover.
    solver.Minimize(
        sum(costs.get(name, 1.0) * choose[name] for name in subsets)
    )

    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError("No feasible set cover found")

    return {
        name for name, variable in choose.items()
        if variable.solution_value() > 0.5
    }

def generate_set_cover_instance(
    num_sets: int = 30_000,
    universe_size: int = 200,
    max_subset_size: int = 10,
    generate_costs: bool = False,
    seed: int | None = None,
) -> tuple[
    list[str],
    set[str],
    dict[str, set[str]],
    dict[str, float] | None,
]:
    if universe_size < 1:
        raise ValueError("universe_size must be positive")
    if max_subset_size < 1 or max_subset_size > universe_size:
        raise ValueError("max_subset_size must be between 1 and universe_size")

    elements = [f"e{i:03}" for i in range(universe_size)]
    planted = [
        set(elements[start : start + max_subset_size])
        for start in range(0, universe_size, max_subset_size)
    ]
    if num_sets < len(planted):
        raise ValueError(
            f"num_sets must be at least {len(planted)} to include the planted cover"
        )

    planted_max_size = sum(len(subset) == max_subset_size for subset in planted)
    available_random_subsets = comb(universe_size, max_subset_size) - planted_max_size
    if num_sets - len(planted) > available_random_subsets:
        raise ValueError("Requested more distinct subsets than can be generated")

    rng = random.Random(seed)
    subsets: dict[str, set[str]] = {}
    costs: dict[str, float] | None = {} if generate_costs else None
    known_solution: list[str] = []
    seen = {frozenset(subset) for subset in planted}

    for index, subset in enumerate(planted):
        name = f"S{index:05}"
        subsets[name] = subset
        if costs is not None:
            costs[name] = 1.0
        known_solution.append(name)

    while len(subsets) < num_sets:
        candidate = frozenset(rng.sample(elements, max_subset_size))
        if candidate in seen:
            continue
        seen.add(candidate)

        name = f"S{len(subsets):05}"
        subsets[name] = set(candidate)
        if costs is not None:
            costs[name] = 2.0

    return known_solution, set(elements), subsets, costs


def main() -> None:
    known_solution, universe, subsets, costs = generate_set_cover_instance(30_000, 200, 10)
    cost_mode = "with generated costs" if costs is not None else "without costs"
    print(
        f"Generated {len(subsets):,} subsets over {len(universe)} elements "
        f"{cost_mode}. Known optimal cover: {len(known_solution)} subsets."
    )
    solution = solve_set_cover(universe, subsets, costs)
    print(solution)
    print(solution == set(known_solution))

