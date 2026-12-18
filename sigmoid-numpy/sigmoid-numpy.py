import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    if isinstance(x, (int, float)):
        return float(1 / (1 + np.exp(-x)))
    return np.array([sigmoid(i) for i in x])
