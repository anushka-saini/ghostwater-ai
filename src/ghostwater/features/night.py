def night_summary(df, start_hour=2, end_hour=4):
    """Daily mean of each column during the night window [start_hour, end_hour)."""
    h = df.index.hour
    night = df[(h >= start_hour) & (h < end_hour)]
    return night.resample("1D").mean()