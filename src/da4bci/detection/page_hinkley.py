"""Page-Hinkley change detection."""


def ph_init(delta=0.005, lambda_=50, alpha=0.999, **kwargs):
    """Initialize Page-Hinkley state.

    The detector reports an increase of the mean. Pass ``-x`` to detect a
    decrease. After an alarm, call ``ph_init()`` again to start over.

    Parameters
    ----------
    delta : float
        Increase to tolerate, in units of the observations.
    lambda_ : float
        Detection threshold, in units of the observations.  Named ``lambda_``
        to avoid clashing with Python's ``lambda`` keyword.  The R-compatible
        name ``lambda`` can be passed as a keyword argument via ``**kwargs``.
    alpha : float
        Weight of the past in the mean. The mean is the plain average of the
        first ``1 / (1 - alpha)`` observations and then forgets old ones.
        With 1 it stays the plain average.

    Returns
    -------
    dict state.
    """
    # Accept R-compatible 'lambda' kwarg (``ph_init(**{"lambda": 50})``)
    lam = kwargs.pop("lambda", lambda_)
    if kwargs:
        raise TypeError(f"Unexpected keyword arguments: {list(kwargs)}")
    return {
        "count": 0,
        "mean": 0.0,
        "cum": 0.0,
        "min_cum": 0.0,
        "delta": delta,
        "lambda": lam,
        "alpha": alpha,
    }


def ph_update(state, x):
    """Update Page-Hinkley detector with a new observation.

    Parameters
    ----------
    state : dict
        From ph_init or the previous ph_update.
    x : float

    Returns
    -------
    dict with 'state' and 'change' (bool).
    """
    state = dict(state)  # shallow copy
    # Averaging the first observations keeps the level of the stream itself
    # from counting as a change. A mean that starts at 0 needs thousands of
    # observations to reach the level.
    state["count"] += 1
    step = max(1 / state["count"], 1 - state["alpha"])
    state["mean"] = state["mean"] + step * (x - state["mean"])
    state["cum"] = state["cum"] + (x - state["mean"] - state["delta"])
    state["min_cum"] = min(state["min_cum"], state["cum"])
    changed = (state["cum"] - state["min_cum"]) > state["lambda"]
    return {"state": state, "change": bool(changed)}
