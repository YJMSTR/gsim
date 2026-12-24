"""Select a host-independent prefix of the contracted steady schedule."""


def select(groups, pred, forbidden):
    # Only singletons qualify, so no member of a fused group can be a
    # selected predecessor. The input order is topological after contraction.
    # issue.emit closes this set further over publication and lane constraints.
    chosen = set()
    for group in groups:
        task = group[0]
        if len(group) == 1 and task not in forbidden and pred[task] <= chosen:
            chosen.add(task)
    return chosen
