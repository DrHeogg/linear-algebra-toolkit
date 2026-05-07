import numpy as np


EPS = 1e-12


def _as_float_matrix(A) -> np.ndarray:
    arr = np.array(A, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")
    return arr.copy()


def _as_float_vector(b) -> np.ndarray:
    arr = np.array(b, dtype=float).reshape(-1)
    return arr.copy()


def solve_linear_system(A, b) -> np.ndarray:
    """
    Solve Ax = b using Gaussian elimination with partial pivoting.

    Parameters
    ----------
    A : array-like of shape (n, n)
        Coefficient matrix.
    b : array-like of shape (n,)
        Right-hand side vector.

    Returns
    -------
    np.ndarray of shape (n,)
        Solution vector x.

    Raises
    ------
    ValueError
        If dimensions are incompatible.
    np.linalg.LinAlgError
        If the matrix is singular or nearly singular.
    """
    A = _as_float_matrix(A)
    b = _as_float_vector(b)

    n, m = A.shape
    if n != m:
        raise ValueError("Matrix A must be square.")
    if b.shape[0] != n:
        raise ValueError("Vector b must have the same number of rows as A.")

    aug = np.hstack([A, b.reshape(-1, 1)])

    for col in range(n):
        pivot_row = col + np.argmax(np.abs(aug[col:, col]))
        if abs(aug[pivot_row, col]) < EPS:
            raise np.linalg.LinAlgError("Matrix is singular or nearly singular.")

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        for row in range(col + 1, n):
            factor = aug[row, col] / aug[col, col]
            aug[row, col:] -= factor * aug[col, col:]

    x = np.zeros(n, dtype=float)
    for row in range(n - 1, -1, -1):
        if abs(aug[row, row]) < EPS:
            raise np.linalg.LinAlgError("Matrix is singular or nearly singular.")
        x[row] = (aug[row, -1] - np.dot(aug[row, row + 1:n], x[row + 1:n])) / aug[row, row]

    return x


def determinant(A) -> float:
    """
    Compute the determinant using Gaussian elimination with partial pivoting.

    Parameters
    ----------
    A : array-like of shape (n, n)

    Returns
    -------
    float
        Determinant of A.
    """
    A = _as_float_matrix(A)
    n, m = A.shape
    if n != m:
        raise ValueError("Matrix must be square.")

    sign = 1.0
    det = 1.0

    for col in range(n):
        pivot_row = col + np.argmax(np.abs(A[col:, col]))
        if abs(A[pivot_row, col]) < EPS:
            return 0.0

        if pivot_row != col:
            A[[col, pivot_row]] = A[[pivot_row, col]]
            sign *= -1.0

        pivot = A[col, col]
        det *= pivot

        for row in range(col + 1, n):
            factor = A[row, col] / pivot
            A[row, col:] -= factor * A[col, col:]

    return float(sign * det)


def inverse_matrix(A) -> np.ndarray:
    """
    Compute the inverse matrix using Gauss-Jordan elimination.

    Parameters
    ----------
    A : array-like of shape (n, n)

    Returns
    -------
    np.ndarray of shape (n, n)
        Inverse of A.

    Raises
    ------
    ValueError
        If A is not square.
    np.linalg.LinAlgError
        If A is singular or nearly singular.
    """
    A = _as_float_matrix(A)
    n, m = A.shape
    if n != m:
        raise ValueError("Matrix must be square.")

    aug = np.hstack([A, np.eye(n, dtype=float)])

    for col in range(n):
        pivot_row = col + np.argmax(np.abs(aug[col:, col]))
        if abs(aug[pivot_row, col]) < EPS:
            raise np.linalg.LinAlgError("Matrix is singular or nearly singular.")

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        pivot = aug[col, col]
        aug[col, :] /= pivot

        for row in range(n):
            if row != col:
                factor = aug[row, col]
                aug[row, :] -= factor * aug[col, :]

    return aug[:, n:]


def matrix_rank(A, tol: float = 1e-10) -> int:
    """
    Compute matrix rank via row echelon form.

    Parameters
    ----------
    A : array-like of shape (m, n)
    tol : float, default=1e-10
        Tolerance for considering a value equal to zero.

    Returns
    -------
    int
        Rank of A.
    """
    A = _as_float_matrix(A)
    rows, cols = A.shape

    rank = 0
    row = 0

    for col in range(cols):
        if row >= rows:
            break

        pivot_row = row + np.argmax(np.abs(A[row:, col]))
        if abs(A[pivot_row, col]) < tol:
            continue

        if pivot_row != row:
            A[[row, pivot_row]] = A[[pivot_row, row]]

        pivot = A[row, col]
        A[row, :] /= pivot

        for r in range(rows):
            if r != row:
                factor = A[r, col]
                A[r, :] -= factor * A[row, :]

        rank += 1
        row += 1

    return rank


def gram_schmidt(A, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """
    Classical Gram-Schmidt orthogonalization for the columns of A.

    Parameters
    ----------
    A : array-like of shape (m, n)
    tol : float, default=1e-10
        Tolerance below which vectors are treated as linearly dependent.

    Returns
    -------
    Q : np.ndarray of shape (m, k)
        Matrix with orthonormal columns.
    R : np.ndarray of shape (k, n)
        Upper-triangular-like coefficient matrix for the retained columns.

    Notes
    -----
    If some columns are linearly dependent, they are skipped in Q.
    """
    A = _as_float_matrix(A)
    m, n = A.shape

    q_vectors = []
    R_full = []

    for j in range(n):
        v = A[:, j].copy()
        coeffs = []

        for q in q_vectors:
            r = np.dot(q, v)
            coeffs.append(r)
            v = v - r * q

        norm_v = np.linalg.norm(v)
        if norm_v > tol:
            q = v / norm_v
            q_vectors.append(q)
            coeffs.append(norm_v)
        else:
            coeffs.append(0.0)

        R_full.append(coeffs)

    if not q_vectors:
        return np.empty((m, 0)), np.empty((0, n))

    Q = np.column_stack(q_vectors)

    k = Q.shape[1]
    R = np.zeros((k, n), dtype=float)

    for j in range(n):
        v = A[:, j].copy()
        for i in range(k):
            R[i, j] = np.dot(Q[:, i], v)

    return Q, R