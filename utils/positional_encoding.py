import numpy as np
import torch


def laplacian_eigenspace_pe(src, dst, num_nodes: int, k: int, tol: float = 1e-8) -> torch.Tensor:
    """
    Basis- and sign-invariant positional encodings from Laplacian eigenspace projections.

    The directed edge list is turned into an edge-count matrix C (multi-edges, e.g. from periodic images, are
    counted), symmetrised as A = max(C, C^T) (keeps multiplicity) and self-image edges are removed (zero diagonal).
    With D the degree matrix, the dense symmetric normalised Laplacian L = I - D^-1/2 A D^-1/2 is diagonalised
    (float64, no random initialisation). Eigenvalues (in [0, 2]) are grouped into distinct values: consecutive sorted
    eigenvalues differing by at most `tol` (absolute) belong to the same eigenspace. Groups with mean eigenvalue
    <= `tol` (the null space, one dimension per connected component) are skipped. For each of the first k remaining
    groups j, with V_j the (n x m_j) matrix of its eigenvectors, column j is

        (n / m_j) * diag(V_j V_j^T) = (n / m_j) * sum(V_j ** 2, axis=1),

    i.e. the diagonal of the orthogonal projector onto the eigenspace. Fewer than k groups are zero-padded.

    Properties:
      - Basis/sign invariance: the projector V_j V_j^T does not depend on the choice of orthonormal basis of the
        eigenspace (including sign flips and rotations within degenerate eigenspaces), so no sign fixing is needed.
      - Permutation equivariance: relabelling nodes by a permutation pi permutes the rows of the output by pi.
      - Normalisation: trace(projector) = m_j, so every non-padded column has mean exactly 1 over the nodes.
      - Entry (i, j) measures how much node i participates in the j-th distinct non-trivial graph frequency.

    Returns a float32 tensor of shape (num_nodes, k).
    """
    n = num_nodes
    C = np.zeros((n, n), dtype=np.float64)
    np.add.at(C, (np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)), 1.0)
    A = np.maximum(C, C.T)
    np.fill_diagonal(A, 0.0)

    deg = A.sum(axis=1)
    d_inv_sqrt = np.zeros_like(deg)
    d_inv_sqrt[deg > 0] = deg[deg > 0] ** -0.5
    L = np.eye(n) - d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]

    evals, evecs = np.linalg.eigh(L)

    # Group consecutive eigenvalues into distinct eigenspaces
    groups, start = [], 0
    for i in range(1, n + 1):
        if i == n or evals[i] - evals[i - 1] > tol:
            groups.append((start, i))
            start = i

    pe = np.zeros((n, k), dtype=np.float64)
    col = 0
    for s, e in groups:
        if col >= k:
            break
        if evals[s:e].mean() <= tol:
            continue
        pe[:, col] = (n / (e - s)) * np.sum(evecs[:, s:e] ** 2, axis=1)
        col += 1
    return torch.tensor(pe, dtype=torch.float32)
