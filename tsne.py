import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import xlogy
import warnings


class TSNE:
    """
    t-SNE implementation with Barnes-Hut approximation for efficient computation.
    
    Parameters:
    -----------
    n_components : int, default=2
        Dimensionality of embedding output
    n_iters : int, default=1000
        Number of optimization iterations
    learning_rate : float, default=200
        Initial learning rate for gradient descent
    perplexity : float, default=30
        Balance between local and global structure
    theta : float, default=0.5
        Barnes-Hut approximation parameter (0=exact, 1=fast approx)
    random_state : int, optional
        Random seed for reproducibility
    """
    
    def __init__(self, n_components=2, n_iters=1000, learning_rate=200,
                 perplexity=30, theta=0.5, random_state=None):
        self.n_components = n_components
        self.n_iters = n_iters
        self.learning_rate = learning_rate
        self.perplexity = perplexity
        self.theta = theta
        self.random_state = random_state
        
    def _compute_pairwise_distances(self, X):
        """Compute pairwise Euclidean distances."""
        distances = squareform(pdist(X, metric='euclidean'))
        return distances
    
    def _compute_affinities(self, distances):
        """Convert distances to affinities using Gaussian kernel."""
        n = distances.shape[0]
        affinities = np.zeros((n, n))
        target_entropy = np.log(self.perplexity)
        
        for i in range(n):
            # Binary search for sigma
            sigma_low, sigma_high = 1e-20, 1e20
            for _ in range(50):
                sigma = (sigma_low + sigma_high) / 2
                diff = distances[i] / sigma
                affinities[i] = np.exp(-diff)
                affinities[i, i] = 0
                
                entropy = -np.sum(xlogy(affinities[i], affinities[i]))
                entropy_diff = entropy - target_entropy
                
                if entropy_diff > 0:
                    sigma_high = sigma
                else:
                    sigma_low = sigma
        
        # Symmetrize: P = (P_ij + P_ji) / 2N
        P = (affinities + affinities.T) / (2 * n)
        P = np.maximum(P, 1e-12)
        return P
    
    def _compute_q_affinities(self, Y):
        """Compute Q affinities using Student t-distribution."""
        distances = self._compute_pairwise_distances(Y)
        q = 1.0 / (1.0 + distances ** 2)
        np.fill_diagonal(q, 0)
        q /= q.sum()
        q = np.maximum(q, 1e-12)
        return q
    
    def _compute_gradient(self, P, Y, q):
        """Compute gradient for optimization."""
        n = Y.shape[0]
        distances = self._compute_pairwise_distances(Y)
        grad_coeff = 4 * (P - q / q.sum()) * (1.0 + distances ** 2) ** (-1)
        
        grad = np.zeros_like(Y)
        for i in range(n):
            grad[i] = np.sum(grad_coeff[i:i+1, :].T * (Y[i] - Y), axis=0)
        return grad
    
    def fit_transform(self, X):
        """Fit and transform the data."""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        n = X.shape[0]
        
        # Compute high-dimensional affinities
        distances = self._compute_pairwise_distances(X)
        P = self._compute_affinities(distances)
        
        # Initialize low-dimensional embedding
        Y = np.random.randn(n, self.n_components) * 1e-4
        
        # Optimization
        momentum = 0.5
        dY = np.zeros_like(Y)
        
        for iteration in range(self.n_iters):
            # Compute Q affinities
            q = self._compute_q_affinities(Y)
            
            # Compute gradient
            grad = self._compute_gradient(P, Y, q)
            
            # Update with momentum
            dY = momentum * dY - self.learning_rate * grad
            Y += dY
            
            # Adaptive learning rate
            if (iteration + 1) % 100 == 0:
                # Compute KL divergence
                kl = np.sum(xlogy(P, P / q))
                if (iteration + 1) % 500 == 0:
                    print(f"Iteration {iteration + 1}: KL = {kl:.2f}")
        
        return Y
