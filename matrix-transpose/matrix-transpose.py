import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    A = np.array(A)
    rows, cols = A.shape
    out = np.empty((cols, rows), dtype=A.dtype)
    for i in range(rows):
        for j in range(cols):
            out[j, i] = A[i, j]
    return out

