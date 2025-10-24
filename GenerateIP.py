
import numpy as np
def generate_packing_IP(m=15, n=30):
    A = np.random.randint(0, 6, (m, n)).astype(float)
    b = np.random.randint(9*n, 10*n+1, (m)).astype(float)
    c = np.random.randint(1, 11, (n)).astype(float)
    return A, b, c

def generate_knapsack_IP(N, K, seed=None):
    if seed is not None:
        np.random.seed(seed)
    """
    Generates an integer programming formulation for a multi-dimensional knapsack problem.
    
    Parameters:
    - N: int, number of items
    - K: int, number of knapsacks
    
    Mathematically, the formulation is:
    $ \max \sum_{k=1}^{K} \sum_{i=1}^{N} w[i] x_{ik} $
    $ \text{s.t.} $
    $ \sum_{i=1}^{N} w[i] x_{ik} \leq W_k, \forall k \in K$
    $ x_{ik} \in \{0, 1\} $
    """
    w = np.floor(np.random.normal(50, 2, N))
    W = np.array([np.floor(np.sum(w) / (2 * K)) + (k - 1) for k in range(1, K + 1)])

    zero_N = np.zeros(N)
    A_K = [0] * K
    for i in range(K):
        Ai = [zero_N for _ in range(K)]
        Ai[i] = w
        A_K[i] = np.hstack(Ai)
    A_K = np.vstack(A_K)
    A_N = np.hstack([np.eye(N) for _ in range(K)])
    A = np.vstack([A_K, A_N])

    b = np.hstack([W, np.ones(N)])
    c = np.hstack([w for _ in range(K)])
    return A, b, c