import numpy as np
import warnings
import tempfile

from scipy.spatial import cKDTree
from scipy.special import betainc
from sklearn.exceptions import ConvergenceWarning

from .utils import embed_ts
from .utils import batch_spearman
from .utils import progress_bar

import hnswlib
try:
    from numba import njit, prange
except ImportError:
    warnings.warn("numba is not installed, so the cross map runs in pure Python and is much slower: pip install numba")
    njit, prange = (lambda *args, **kwargs: (lambda f: f)), range
from scipy.stats import t as t_dist
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore", message="The iteration is not making good progress")
warnings.filterwarnings("ignore", message="overflow encountered")
warnings.filterwarnings('ignore', message='Forecast type not recognized')
warnings.filterwarnings("ignore", category=ConvergenceWarning)

relu = lambda x: np.maximum(0, x)


def neighbors_hnswlib(X, metric='euclidean', k=20):
    """
    Args:
        X (np.ndarray): dataset of shape (n, d), will be cast to float32
        metric (str): 'euclidean' or 'cosine'
        k (int): number of nearest neighbors (excludes self after query)

    Returns:
        (idx, dists): both np.ndarray with shapes (n, k+1) before postproc
    """
    n, d = X.shape
    if metric == 'euclidean':
        space = 'l2'
    elif metric == 'cosine':
        space = 'cosine'
    else:
        raise ValueError(f"Metric {metric} not supported")

    X32 = np.ascontiguousarray(X, dtype=np.float32)
    ## single-threaded, so the index (and every result) is the same across runs. Parallel over manifolds
    index = hnswlib.Index(space=space, dim=d)
    index.init_index(max_elements=n, M=12, ef_construction=200)
    index.set_num_threads(1)
    index.add_items(X32, np.arange(n), num_threads=1)
    index.set_ef(max(50, 4 * k))  # better speed/recall tradeoff for small k
    idx, dists = index.knn_query(X32, k + 1, num_threads=1)
    if space == 'l2':  # hnswlib returns squared L2; match previous behavior
        dists = np.sqrt(np.maximum(dists, 0.0), out=dists)
    return idx, dists


@njit(nogil=True, cache=True)
def _drop_self(idx, dists):
    """Drop self-neighbor (index == t) from each row of (nt, k+1) query results."""
    nt, kp1 = idx.shape
    k = kp1 - 1
    out_idx = np.empty((nt, k), dtype=np.int32)
    out_dists = np.empty((nt, k), dtype=np.float64)
    for t in range(nt):
        c = 0
        dropped = False
        for q in range(kp1):
            if not dropped and idx[t, q] == t:
                dropped = True
                continue
            if c < k:
                out_idx[t, c] = idx[t, q]
                out_dists[t, c] = dists[t, q]
                c += 1
    return out_idx, out_dists


@njit(nogil=True, cache=True)
def _solve_sigmas(dists, tol=1e-6):
    """
    Solve sum_j exp(-max(d_j - rho, 0) / (sigma + tol)) = log2(k) per row via
    monotone Newton's method in u = 1 / (sigma + tol) from the Jensen lower bound.
    dists has shape (nt, k), sorted ascending per row.
    """
    nt, k = dists.shape
    sigmas = np.empty(nt, dtype=np.float64)
    wgts = np.empty((nt, k), dtype=np.float64)
    target = np.log2(float(k)) - 1.0
    km1 = float(k - 1)
    log_ratio = np.log(km1 / target) if (k > 1 and target > 0.0) else 0.0
    u_max = 1.0 / (2.0 * tol)
    for t in range(nt):
        rho = dists[t, 0]
        wgts[t, 0] = 1.0
        if k <= 1:
            sigmas[t] = tol
            continue
        sum_a = 0.0
        for q in range(1, k):
            a = dists[t, q] - rho
            if a > 0.0:
                sum_a += a
        if sum_a == 0.0 or target <= 0.0:
            sigmas[t] = tol
            for q in range(1, k):
                wgts[t, q] = 1.0
            continue
        u = min(log_ratio * km1 / sum_a, u_max)
        for _ in range(16):
            f = 0.0
            df = 0.0
            for q in range(1, k):
                a = dists[t, q] - rho
                if a > 0.0:
                    e = np.exp(-a * u)
                    f += e
                    df -= a * e
                else:
                    f += 1.0
            diff = f - target
            if abs(diff) < 1e-11 or df == 0.0:
                break
            u_new = u - diff / df
            if u_new > u_max:
                u = u_max
                break
            if u_new <= 0.0:
                u_new = 0.5 * u
            if abs(u_new - u) <= 1e-12 * (1.0 + u):
                u = u_new
                break
            u = u_new
        sigma = max(1.0 / u - tol, tol)
        sigmas[t] = sigma
        inv_s = 1.0 / (sigma + tol)
        for q in range(1, k):
            a = dists[t, q] - rho
            wgts[t, q] = np.exp(-a * inv_s) if a > 0.0 else 1.0
    return sigmas, wgts


def compute_sigmas_vectorized(dists, tol=1e-6, grid_points=48):
    """
    Solve for smooth-kNN kernel bandwidth sigma (per column) from
    sum_j exp(-max(d_j - rho, 0)/(sigma+tol)) = log2(k).

    Args:
        dists (np.ndarray): shape (k, n), sorted ascending per column (nearest on row 0)
        tol (float): numerical floor added to denominators
        grid_points (int): retained for backwards compatibility

    Returns:
        sigmas (np.ndarray): shape (n,)
        weights (np.ndarray): shape (k, n), equals exp(-relu(dists - rho)/ (sigma + tol))
    """
    sigmas, weights = _solve_sigmas(np.ascontiguousarray(dists.T, dtype=np.float64), tol=tol)
    return sigmas, weights.T


def simplex_neighbors(X, metric='euclidean', k=20, tol=1e-6):
    """
    Args:
        X (np.ndarray): (n, d)
        metric (str): 'euclidean' or 'cosine'
        k (int): number of neighbors used for weights
        tol (float): numerical tolerance

    Returns:
        wgts (np.ndarray): (k, n)
        idx  (np.ndarray): (k, n)
        sigmas (np.ndarray): (n,)
    """
    if metric == 'euclidean':
        dists, idx = cKDTree(X).query(X, k=k + 1, workers=1)
    else:
        idx, dists = neighbors_hnswlib(X, metric, k)
    idx, dists = _drop_self(idx, dists)
    sigmas, wgts = _solve_sigmas(dists, tol=tol)
    return wgts.T, idx.T, sigmas


def calculate_sigma(X0, d_embed=4, tol=1e-6, channelwise=True, verbose=False, cols_per_batch=1_000_000):
    """
    Compute the per-timepoint kernel bandwidth (RiCE nonlinearity score field).

    For each timepoint on the delay-reconstructed manifold, solves the smooth-kNN
    normalization sum_j exp(-max(d_j - rho, 0) / sigma) = log2(k) for sigma.

    Args:
        X0 (np.ndarray): (ntx, d) matrix of time series.
        d_embed (int): Embedding dimension.
        tol (float): Tolerance for the sigma solve.
        channelwise (bool): If True, embed each time series separately.
        verbose (bool): If True, prints progress every 10 channels.
        cols_per_batch (int): Retained for backwards compatibility.

    Returns:
        np.ndarray: If channelwise, shape (m, ntx + d_embed - 1) after edge padding.
                    If False, shape (1, ntx).
    """
    X = np.squeeze(X0).copy()
    if channelwise:
        if X.ndim == 1:
            X = X[:, None]
        Xe = embed_ts(X, m=d_embed)  # (m, ntx, d_embed)
    else:
        Xe = X[None, ...]            # (1, ntx, d_embed)

    m, ntx, _ = Xe.shape
    k = min(ntx - 1, d_embed + 1)

    def _channel_sigma(i):
        if verbose and (i % 10 == 0):
            print(f"Calculating sigma for channel {i} of {m}", flush=True)
        dists, idx = cKDTree(Xe[i]).query(Xe[i], k=k + 1, workers=1)
        _, dists = _drop_self(idx, dists)
        sig, _ = _solve_sigmas(dists, tol=tol)
        return sig.astype(np.float32)

    all_sig = np.empty((m, ntx), dtype=np.float32)
    with ThreadPoolExecutor() as pool:
        for i, sig in enumerate(pool.map(_channel_sigma, range(m))):
            all_sig[i] = sig

    if channelwise:
        all_sig = np.pad(all_sig, [[0, 0], [0, d_embed - 1]], mode="edge")

    return all_sig


def data_processing_inequality(M, i, j, k):
    """
    Filter out edges resulting from indirect relationships. If the matrix M represents
    mutual information, then this function filters out edges where X -> Y -> Z induces
    a non-zero mutual information between X and Z.

    The criterion is that if I[i, k] < min(I[i, j], I[j, k]), then the edge from i to k 
    is filtered.

    Args:
        M (np.ndarray): Mutual information matrix
        i (int): Source node
        j (int): Intermediate node
        k (int): Target node

    Returns:
        tuple: Source and target nodes
    """
    m_ij, m_ik, m_jk = M[i, j], M[i, k], M[j, k]
    lowest = m_ij
    edge = (i, j)
    if m_ik < lowest:
        lowest = m_ik
        edge = (i, k)
    if m_jk < lowest:
        edge = (j, k)
    
    return edge

def filter_loops(M0, max_neighbors=100):
    """
    Filter out loops from the mutual information matrix based on the Data Processing 
    Inequality (DPI).

    Args:
        M0 (np.ndarray): Mutual information matrix
        max_neighbors (int): Maximum number of neighbors to consider for each node

    Returns:
        np.ndarray: Mutual information matrix with loops removed
    """
    M = M0.copy()
    n = M.shape[0]

    # Sparsify large matrices
    if n > max_neighbors:
        n_links_per_node = max_neighbors / n
        threshold = np.percentile(M.ravel(), 100 * (1 - n_links_per_node))
        M[np.abs(M) < threshold] = 0
    
    # Build adjacency list (neighbors[i] = indices j where M[i,j] != 0)
    neighbors = []
    for i in range(n):
        nbrs = set(np.where(M[i] != 0)[0])
        neighbors.append(nbrs)
    
    set_to_zero = []
    for i in range(n):
        for j in neighbors[i]:
            # Intersect neighbors of i and j
            common_k = neighbors[i].intersection(neighbors[j])
            # Optionally discard i and j from the intersection:
            common_k.discard(i); common_k.discard(j);
            
            for k in common_k:
                # Decide whether to zero out the edge i -> k
                res = data_processing_inequality(M, i, j, k)
                if res is not None:
                    set_to_zero.append(res)
    
    if set_to_zero:
        # Convert list of tuples into array so we can do M[set_to_zero] = 0
        set_to_zero = np.array(set_to_zero).T
        M[tuple(set_to_zero)] = 0

    return M


@njit(nogil=True, cache=True)
def _riemannian_smap_weights(E, idx, w, reg=1e-2):
    """
    Compute per-timepoint local linear S-map hat weights c[t, q] on one delay
    manifold E (nt, d) using Riemannian kernel weights w (nt, k).
    """
    nt, d = E.shape
    k = idx.shape[1]
    dp1 = d + 1
    c_out = np.empty((nt, k), dtype=np.float64)
    A = np.empty((k, dp1), dtype=np.float64)
    G = np.empty((dp1, dp1), dtype=np.float64)
    e0 = np.zeros(dp1, dtype=np.float64)
    e0[0] = 1.0
    for t in range(nt):
        for q in range(k):
            iq = idx[t, q]
            A[q, 0] = 1.0
            for j in range(d):
                A[q, j + 1] = E[iq, j] - E[t, j]
        for r in range(dp1):
            for c in range(r, dp1):
                s = 0.0
                for q in range(k):
                    s += w[t, q] * A[q, r] * A[q, c]
                G[r, c] = s
                G[c, r] = s
        tr = 0.0
        for j in range(1, dp1):
            tr += G[j, j]
        lam = reg * tr + 1e-12
        for j in range(1, dp1):
            G[j, j] += lam
        G[0, 0] += 1e-12
        u = np.linalg.solve(G, e0)
        for q in range(k):
            s = 0.0
            for r in range(dp1):
                s += A[q, r] * u[r]
            c_out[t, q] = w[t, q] * s
    return c_out


@njit(parallel=True, cache=True)
def _crossmap_sums(Y, Y_c, idx, w, need_raw, need_s2, s_py, s_py_raw, s_p, s_p2):
    """
    For each driver manifold j, apply weights w[j, t, q] to Y[idx[j, t, q], b]
    and accumulate centered covariance s_py, optional uncentered inner product
    s_py_raw, and optional first/second prediction moments s_p, s_p2.
    """
    T, m = Y.shape
    k = idx.shape[2]
    for j in prange(idx.shape[0]):
        ii, ww = idx[j], w[j]
        pr = np.empty(m)
        s_py[j, :] = 0.0
        if need_raw:
            s_py_raw[j, :] = 0.0
        if need_s2:
            s_p[j, :] = 0.0
            s_p2[j, :] = 0.0
        for t in range(T):
            pr[:] = 0.0
            for q in range(k):
                yq, wq = Y[ii[t, q]], ww[t, q]
                for b in range(m):
                    pr[b] += wq * yq[b]
            ytc = Y_c[t]
            if need_raw:
                yt = Y[t]
                for b in range(m):
                    v = pr[b]
                    s_py[j, b] += v * ytc[b]
                    s_py_raw[j, b] += v * yt[b]
            else:
                for b in range(m):
                    v = pr[b]
                    s_py[j, b] += v * ytc[b]
            if need_s2:
                for b in range(m):
                    v = pr[b]
                    s_p[j, b] += v
                    s_p2[j, b] += v * v


@njit(parallel=True, cache=True)
def _ensemble_prediction(Y, idx, w, coef, yhat):
    """yhat[t, b] += sum_j sum_q w[j, t, q] coef[j, b] Y[idx[j, t, q], b]. Parallel over time."""
    for t in prange(Y.shape[0]):
        for j in range(idx.shape[0]):
            cj = coef[j]
            for q in range(idx.shape[2]):
                yq, wq = Y[idx[j, t, q]], w[j, t, q]
                for b in range(Y.shape[1]):
                    yhat[t, b] += wq * cj[b] * yq[b]


def _workspace(shape, dtype, limit=5e8):
    """Array of the given shape, backed by a temporary file when larger than limit bytes."""
    if np.prod(shape) * np.dtype(dtype).itemsize < limit:
        return np.empty(shape, dtype=dtype)
    return np.memmap(tempfile.TemporaryFile(), dtype=dtype, mode="w+", shape=shape)


class CausalDetection:
    """
    Find the causal relationships among sets of univariate time series.
    The i,j th element of the causal matrix denotes the degree to which i causes j.
    The effects of a perturbation to the i-th time series on all other time series 
        corresponds out causal_matrix[i, :].

    Attributes:
        d_embed (int): Number of dimensions to embed the time series into
        k (int): Number of neighbors to consider for cross-mapping. Defaults to
            max(12, d_embed + 1)
        verbose (bool): Whether to show progress bar
        library_sizes (np.ndarray): Array of strides to use for cross-mapping. If
            None, fits once at full resolution (stride = min_library_size)
        max_library_size (int): Maximum number of library sizes to sweep when
            library_sizes is None. Defaults to None (single full-library pass)
        min_library_size (int): Minimum stride to use for cross-mapping. Defaults to 1
        minibatch (bool): Whether to use minibatch cross-mapping. Used for large datasets. 
            Defaults to False
        minibatch_size (int): Size of minibatch to use for cross-mapping. Defaults to 1000
        store_intermediates (bool): Whether to store intermediate results
        neighbors (str): Type of neighbors to use for cross-mapping. Defaults to "simplex"
            which uses fuzzy simplicial set neighbors, which take longer but are more accurate  
            than classic 'knn' for K nearest neighbors.
        forecast (str): Type of forecast to use for cross-mapping, either "sum" or "smap".
            Defaults to "smap" (Riemannian locally-linear S-map)
        prune_indirect (bool): Whether to prune indirect relationships due to causal
            transitivity. This helps reduce false positives. Defaults to False
        ensemble (bool): Whether to use ensemble-level cross-mapping. Defaults to True
        significance_threshold (float): Threshold for significance in cross-mapping. Defaults
            to None, in which case the causal matrix is not thresholded
        dilation_factor (float): Factor by which decimate the time series, in order to
            test for scaling of causal relationships with the number of timepoints. Defaults
            to 1.5
        sweep_d_embed (bool): Whether to sweep the embedding dimension. Defaults to False
    """
    def __init__(
            self, 
            d_embed=3, 
            k=None,
            verbose=True, 
            library_sizes=None, 
            max_library_size=None,
            min_library_size=1,
            minibatch=False,
            minibatch_size=1000,
            store_intermediates=False, 
            neighbors="simplex", 
            forecast="smap",
            prune_indirect=False,
            ensemble=True,
            signed=False,
            significance_threshold=None,
            dilation_factor=1.5,
            sweep_d_embed=False
        ):
        self.n_genes = None
        self.d_embed = d_embed
        self.causal_matrix = None
        self.all_causmat = None
        self.verbose = verbose
        self.library_sizes = library_sizes
        self.max_library_size = max_library_size
        self.min_library_size = min_library_size
        self.minibatch = minibatch
        self.minibatch_size = minibatch_size
        self.store_intermediates = store_intermediates
        self.k = k
        self.neighbors = neighbors
        self.forecast = forecast
        self.prune_indirect = prune_indirect
        self.ensemble = ensemble
        self.signed = signed
        self.significance_threshold = significance_threshold
        self.dilation_factor = dilation_factor
        self.sweep_d_embed = sweep_d_embed
        if self.k is None:
            self.k = max(12, self.d_embed + 1)

    def neighbor_table(self, E, k, tol=1e-10):
        """
        Neighbours of every point of one delay manifold E (nt, d_embed), self excluded, and their
        prediction weights: simplicial ("simplex") or exp(-d / d_nearest) ("knn") kernel weights,
        converted to local linear S-map hat weights when forecast == "smap".
        Returns (idx, wgts), each of shape (nt, k).
        """
        E = np.ascontiguousarray(E, dtype=np.float64)
        dists, idx = cKDTree(E).query(E, k=k + 1, workers=1)
        idx, dists = _drop_self(idx, dists)
        if self.neighbors == "simplex":
            _, wgts = _solve_sigmas(dists, tol=tol)
        else:
            if self.neighbors != "knn":
                warnings.warn("Neighbor type not recognized, falling back to K nearest neighbors")
            wgts = np.exp(-dists / (dists[:, :1] + 1e-8))
        if self.forecast == "smap":
            wgts = _riemannian_smap_weights(E, idx, wgts)
        return idx, wgts

    def compute_crossmap(self, Xe, Y, batch=64, pool=None):
        """
        Cross-map every target from every driver's delay manifold, streaming over drivers so the
        (drivers, targets, time) array of predictions is never stored.

        Args:
            Xe (np.ndarray): A matrix of shape (n_genes, nt, d_embed)
            Y (np.ndarray): A matrix of shape (nt, n_genes)
            batch (int): Number of drivers whose neighbour tables are built at once
            pool (ThreadPoolExecutor, optional): Reusable thread pool for neighbor queries

        Returns:
            np.ndarray: (n_genes, n_genes) matrix, rows index the driver manifold
        """
        m, nt, _ = Xe.shape
        Y = np.ascontiguousarray(Y, dtype=np.float64)
        if self.forecast not in ("smap", "sum"):
            warnings.warn("Forecast type not recognized, falling back to sum over neighbors")
        k = max(1, min(nt - 1, self.k))
        mu_y = Y.mean(axis=0)
        Y_c = np.ascontiguousarray(Y - mu_y)
        var_y = np.einsum('tb,tb->b', Y_c, Y_c)

        s_py = np.empty((m, m))
        s_py_raw = np.empty((m, m)) if self.ensemble else np.empty((1, 1))
        s_p = np.empty((1, 1)) if self.ensemble else np.empty((m, m))
        s_p2 = np.empty((1, 1)) if self.ensemble else np.empty((m, m))
        ## the ensemble's second pass reuses every driver's neighbours and weights; pairwise keeps one batch
        n_keep = m if self.ensemble else min(m, batch)
        idx, w = _workspace((n_keep, nt, k), np.int32), _workspace((n_keep, nt, k), np.float64)

        own_pool = pool is None
        if own_pool:
            pool = ThreadPoolExecutor()
        try:
            for b0 in range(0, m, batch):
                b1 = min(m, b0 + batch)
                o0, o1 = (b0, b1) if self.ensemble else (0, b1 - b0)
                for j, (ii, ww) in enumerate(pool.map(lambda i: self.neighbor_table(Xe[i], k), range(b0, b1))):
                    idx[o0 + j], w[o0 + j] = ii, ww
                _crossmap_sums(
                    Y, Y_c, np.asarray(idx[o0:o1]), np.asarray(w[o0:o1]),
                    self.ensemble, not self.ensemble,
                    s_py[b0:b1],
                    s_py_raw[b0:b1] if self.ensemble else s_py_raw,
                    s_p if self.ensemble else s_p[b0:b1],
                    s_p2 if self.ensemble else s_p2[b0:b1],
                )
        finally:
            if own_pool:
                pool.shutdown()

        if not self.ensemble:
            var_p = np.maximum(s_p2 - s_p ** 2 / nt, 0.0)
            corr = np.clip(s_py / (np.sqrt(var_p * var_y) + 1e-8), -1.0, 1.0)
            if nt <= 2:
                pval = np.ones_like(corr)
            else:
                pval = 2 * t_dist.sf(np.abs(corr * np.sqrt((nt - 2) / (1 - corr ** 2 + 1e-8))), df=nt - 2)
            causal_matrix = corr * (1 - pval)
            if self.significance_threshold is not None:
                causal_matrix[pval > self.significance_threshold] = 0
        else:
            cov_xy = s_py / nt
            inner_pos = np.maximum(s_py_raw / nt, 0.0)
            cov_w = (cov_xy if self.signed else np.maximum(cov_xy, 0.0)) * inner_pos
            ens_coef = cov_w * inner_pos
            np.fill_diagonal(ens_coef, 0.0)
            y_hat = np.zeros((nt, m))
            for b0 in range(0, m, batch):
                b1 = min(m, b0 + batch)
                _ensemble_prediction(Y, np.asarray(idx[b0:b1]), np.asarray(w[b0:b1]), ens_coef[b0:b1], y_hat)
            y_hat -= y_hat.mean(axis=0)
            denom = np.sqrt(np.einsum('tb,tb->b', y_hat, y_hat) * var_y)
            sum_pred_y = np.einsum('tb,tb->b', y_hat, Y_c)
            r = np.clip(np.where(denom > 0, sum_pred_y / np.where(denom > 0, denom, 1.0), 0.0), -1.0, 1.0)
            if nt <= 2:
                r2 = np.zeros_like(r)
            else:
                a = nt / 2.0 - 1.0
                r2 = r * (1.0 - 2.0 * betainc(a, a, 0.5 * (1.0 - np.abs(r))))
            causal_matrix = cov_w * r2[None, :]
        del idx, w  # release memmaps (if any) so the OS can reclaim space
        np.fill_diagonal(causal_matrix, 0)
        return causal_matrix

    def _strided_op(self, X, op=lambda x: x):
        """
        Apply a function repeated to strided subsets of a time series
        """
        self.library_sizes = np.unique((self.dilation_factor ** np.arange(0, int(np.floor(np.log(X.shape[0]  / (self.d_embed + 1))/np.log(self.dilation_factor))))).astype(int))[::-1]
        for stride in self.library_sizes:
            yield op(X[..., ::stride])

    def fit(self, X, y=None):
        """
        Fit the model to the data

        Args:
            X (np.ndarray): Upstream data matrix of shape (n_timepoints, n_features)
            y (np.ndarray): Downstream data matrix of shape (n_timepoints, n_features)
                Defaults to None, in which case X is used as the target

        Returns:
            np.ndarray: Inferred causal adjacency matrix of shape (n_features, n_features)

        """
        if self.sweep_d_embed:
            orig_d_embed, orig_k = self.d_embed, self.k
            self.sweep_d_embed = False
            try:
                self.d_embed = 2
                cmat = self.fit(X, y)
                for d_embed in range(3, 12):
                    if self.verbose:
                        print(f"Fitting model with d_embed: {d_embed}")
                    self.d_embed = d_embed
                    cmat = np.nanmax([cmat, self.fit(X, y)], axis=0)
            finally:
                self.d_embed, self.k = orig_d_embed, orig_k
                self.sweep_d_embed = True
            return cmat
        if y is None:
            y = X

        self.n = X.shape[0]
        self.n_genes = X.shape[1]

        if self.library_sizes is None:
            if self.max_library_size is None:
                library_sizes = np.array([max(1, int(self.min_library_size))])
            else:
                library_sizes = np.unique(np.linspace(1, int(np.floor(self.n / (self.d_embed + 1))), self.max_library_size).astype(int))[::-1]
        else:
            library_sizes = np.asarray(self.library_sizes)
        ## check that library sizes decrease monotonically
        if not np.all(np.diff(library_sizes) <= 0):
            warnings.warn("Stride sizes must decrease monotonically. Sorting library sizes.")
            library_sizes = np.sort(library_sizes)[::-1]

        Xe = embed_ts(X, m=self.d_embed)
        Y_full = y[:len(y) - self.d_embed + 1]
        m = X.shape[1]
        n_strides = len(library_sizes)

        all_causmat = np.zeros((n_strides, m, m))

        if self.verbose and n_strides > 1:
            print(f"Fitting model with {n_strides} library sizes", flush=True)
            print(library_sizes, flush=True)
        with ThreadPoolExecutor() as pool:
            for i, stride in enumerate(library_sizes):
                if self.verbose and n_strides > 1:
                    progress_bar(i, n_strides)

                subset_inds = np.arange(0, Xe.shape[1], stride)
                if self.minibatch and len(subset_inds) > self.minibatch_size:
                    subset_inds = subset_inds[:self.minibatch_size]

                all_causmat[i] = self.compute_crossmap(
                    Xe[:, subset_inds], Y_full[subset_inds], pool=pool
                )

        if self.store_intermediates:
            self.ac = all_causmat.copy()
            self.all_causmat = self.ac

        if n_strides > 1:
            rho_mono = batch_spearman(np.moveaxis(all_causmat, 0, -1), pvalue=False)
            np.fill_diagonal(rho_mono, 0)
            cause_matrix = all_causmat[-1] * np.abs(rho_mono)
        else:
            cause_matrix = all_causmat[-1]

        ## Prune indirect connections
        if self.prune_indirect:
            cause_matrix = filter_loops(cause_matrix)

        self.causal_matrix = cause_matrix
        return cause_matrix

    def fit_transform(self, X, y=None):
        """Fit the model and return the inferred causal adjacency matrix."""
        return self.fit(X, y)
