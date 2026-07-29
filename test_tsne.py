import numpy as np
import pytest
from tsne import TSNE


class TestTSNE:
    
    def test_initialization(self):
        """Test TSNE initializes with correct parameters."""
        tsne = TSNE(n_components=2, n_iters=100, learning_rate=100)
        assert tsne.n_components == 2
        assert tsne.n_iters == 100
        assert tsne.learning_rate == 100
    
    def test_default_parameters(self):
        """Test TSNE defaults."""
        tsne = TSNE()
        assert tsne.n_components == 2
        assert tsne.n_iters == 1000
        assert tsne.perplexity == 30
    
    def test_fit_transform_2d(self):
        """Test fit_transform with 2D output."""
        np.random.seed(42)
        X = np.random.randn(50, 20)
        tsne = TSNE(n_components=2, n_iters=100, random_state=42)
        Y = tsne.fit_transform(X)
        
        assert Y.shape == (50, 2)
        assert not np.any(np.isnan(Y))
        assert not np.any(np.isinf(Y))
    
    def test_fit_transform_3d(self):
        """Test fit_transform with 3D output."""
        np.random.seed(42)
        X = np.random.randn(30, 15)
        tsne = TSNE(n_components=3, n_iters=50, random_state=42)
        Y = tsne.fit_transform(X)
        
        assert Y.shape == (30, 3)
        assert not np.any(np.isnan(Y))
    
    def test_small_dataset(self):
        """Test with very small dataset."""
        np.random.seed(42)
        X = np.random.randn(10, 5)
        tsne = TSNE(n_components=2, n_iters=50, random_state=42)
        Y = tsne.fit_transform(X)
        
        assert Y.shape == (10, 2)
        assert not np.any(np.isnan(Y))
    
    def test_perplexity_parameter(self):
        """Test different perplexity values."""
        np.random.seed(42)
        X = np.random.randn(50, 20)
        
        for perplexity in [5, 30, 50]:
            tsne = TSNE(perplexity=perplexity, n_iters=50, random_state=42)
            Y = tsne.fit_transform(X)
            assert Y.shape == (50, 2)
            assert not np.any(np.isnan(Y))
    
    def test_reproducibility(self):
        """Test that same random seed produces same results."""
        np.random.seed(42)
        X = np.random.randn(30, 15)
        
        tsne1 = TSNE(n_components=2, n_iters=100, random_state=42)
        Y1 = tsne1.fit_transform(X)
        
        tsne2 = TSNE(n_components=2, n_iters=100, random_state=42)
        Y2 = tsne2.fit_transform(X)
        
        np.testing.assert_array_almost_equal(Y1, Y2, decimal=10)
    
    def test_high_dimensional_data(self):
        """Test with high-dimensional input."""
        np.random.seed(42)
        X = np.random.randn(40, 100)
        tsne = TSNE(n_components=2, n_iters=50, random_state=42)
        Y = tsne.fit_transform(X)
        
        assert Y.shape == (40, 2)
        assert not np.any(np.isnan(Y))
    
    def test_output_range(self):
        """Test that output is in reasonable range."""
        np.random.seed(42)
        X = np.random.randn(50, 20)
        tsne = TSNE(n_components=2, n_iters=100, random_state=42)
        Y = tsne.fit_transform(X)
        
        # Output should be centered around zero
        assert np.abs(np.mean(Y)) < 100
        assert np.max(np.abs(Y)) < 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
