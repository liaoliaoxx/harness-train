FULL_COMPONENTS = ("P", "S", "T", "W", "L")


def candidate_plan(mode, iteration, candidates_per_iteration, staged_skill_iterations=5):
    count = int(candidates_per_iteration)
    if count < 1:
        raise ValueError("candidates_per_iteration must be positive")

    use_skill_only = mode == "skill" or (mode == "staged" and iteration <= int(staged_skill_iterations))
    if use_skill_only:
        return [
            {"slot": "S{:02d}".format(index), "component": "S"}
            for index in range(1, count + 1)
        ]

    if mode not in ("full", "staged"):
        raise ValueError("unknown search mode: {}".format(mode))
    if count < len(FULL_COMPONENTS):
        raise ValueError("full Harness search requires at least five candidates per iteration")

    plan = []
    for index in range(count):
        component = FULL_COMPONENTS[index % len(FULL_COMPONENTS)]
        repetition = index // len(FULL_COMPONENTS) + 1
        plan.append({"slot": "{}{:02d}".format(component, repetition), "component": component})
    return plan

