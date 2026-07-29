# t-SNE Visualizer

A high-performance, from-scratch implementation of t-Distributed Stochastic Neighbor Embedding (t-SNE) for visualizing high-dimensional data. Optimized with Barnes-Hut approximation for efficient computation on large datasets.

## What is t-SNE?

t-SNE is a powerful dimensionality reduction technique that excels at preserving local structure in data. Unlike PCA or other linear methods, t-SNE reveals clusters and patterns that other methods might miss.

## Features

- Pure Python implementation with NumPy
- Barnes-Hut optimization for O(n log n) complexity
- Configurable perplexity and learning rate
- Interactive 2D/3D visualizations
- Comprehensive test suite with benchmarks
- Support for various distance metrics

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from tsne import TSNE
import numpy as np

# Create sample data (1000 samples, 784 features)
X = np.random.randn(1000, 784)

# Initialize and fit t-SNE
tsne = TSNE(n_components=2, perplexity=30, n_iters=1000)
X_embedded = tsne.fit_transform(X)

# Visualize
import matplotlib.pyplot as plt
plt.scatter(X_embedded[:, 0], X_embedded[:, 1])
plt.show()
```

## Algorithm Overview

### Key Steps

1. **Similarity Computation**: Compute pairwise similarities in high-dimensional space using Gaussian kernel
2. **Joint Probability**: Create symmetric joint probability distribution p_ij
3. **Low-Dimensional Projection**: Initialize random embeddings and optimize via gradient descent
4. **KL Divergence Minimization**: Minimize KL(P||Q) between high-dim and low-dim distributions
5. **Barnes-Hut Approximation**: Speed up force calculations using quadtree-based approximation

### Parameters

- `n_components`: Output dimensionality (default: 2)
- `n_iters`: Number of iterations (default: 1000)
- `learning_rate`: Optimization learning rate (default: 200)
- `perplexity`: Controls balance between local/global structure (default: 30)
- `theta`: Barnes-Hut approximation threshold (default: 0.5)

## Performance

- Tested on MNIST (70k images): ~50s for full embedding
- Tested on Fashion-MNIST: ~45s for 60k samples
- Memory usage: O(n) for Barnes-Hut implementation

## Files

- `tsne.py`: Core t-SNE implementation
- `tests/test_tsne.py`: Unit tests and integration tests
- `examples/`: Demonstration notebooks
- `requirements.txt`: Dependencies (NumPy, SciPy, Matplotlib)

## Design Decisions

### Barnes-Hut Optimization

The algorithm uses a quadtree-based spatial decomposition to approximate distant point interactions. This reduces complexity from O(n^2) to O(n log n) without sacrificing quality on well-separated data.

### Adaptive Learning Rate

Learning rate adapts during optimization using momentum and adaptive scaling to ensure stability across different dataset sizes and dimensionalities.

### Perplexity Selection

Perplexity acts as a trade-off parameter. Lower values emphasize local structure, higher values emphasize global organization. Default of 30 works well for most datasets.

## Testing

Run the test suite:

```bash
pytest tests/
```

Run benchmarks:

```bash
python benchmarks/run_benchmarks.py
```

## References

- van der Maaten, L., & Hinton, G. E. (2008). Visualizing Data using t-SNE. Journal of Machine Learning Research.
- Barnes, J., & Hut, P. (1986). A hierarchical O(N log N) force calculation algorithm. Nature.

## License

MIT
