import numpy as np

def calculate_psi(expected: list[float], actual: list[float], buckets: int = 10) -> float:
    """Calcula el Population Stability Index (PSI) entre distribución base y producción."""
    if len(actual) < 10:
        return 0.0

    expected_arr = np.array(expected, dtype=float)
    actual_arr = np.array(actual, dtype=float)

    breakpoints = np.unique(np.percentile(expected_arr, np.linspace(0, 100, buckets + 1)))
    if len(breakpoints) < 2:
        breakpoints = np.array([-np.inf, np.mean(expected_arr), np.inf])
    else:
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf

    expected_counts = np.histogram(expected_arr, bins=breakpoints)[0] / len(expected_arr)
    actual_counts = np.histogram(actual_arr, bins=breakpoints)[0] / len(actual_arr)

    expected_counts = np.where(expected_counts == 0, 1e-4, expected_counts)
    actual_counts = np.where(actual_counts == 0, 1e-4, actual_counts)

    psi = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return round(float(psi), 4)