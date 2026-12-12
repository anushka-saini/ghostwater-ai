def loo_residual(df):
    """Each sensor minus the mean of the other sensors.

    Weather, seasonality and demand move all sensors together. Subtracting the
    others leaves only what is local to this sensor. Leave-one-out so a leak at
    a sensor does not pollute its own baseline.
    """
    n = df.shape[1]
    loo = df.rsub(df.sum(axis=1), axis=0) / (n - 1)
    return df - loo