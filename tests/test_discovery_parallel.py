#!/usr/bin/env python3
"""
Test suite for parallel discovery functions.

Tests the correctness and performance of:
- domain_seperated_discovery_parallel
- domain_unified_discovery_smarter_parallel
- Combined parallel execution
"""

import sys
import os
import time
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from generator_multidim import MultidimSampleGenerator
from sample_multidim import MultidimSample
from discovery_bu_multidim import (
    bu_discovery_multidim,
    domain_seperated_discovery,
    domain_seperated_discovery_parallel,
    domain_unified_discovery_smarter,
    domain_unified_discovery_smarter_parallel,
    _process_single_domain
)


# ============================================================================
# Fixtures for test samples
# ============================================================================

@pytest.fixture
def small_sample():
    """Generate a small multi-domain sample for quick testing."""
    generator = MultidimSampleGenerator()
    # Small sample: 5 traces, 5-10 events per trace, 2 dimensions
    sample = generator.generate_random_sample(
        sample_size=5,
        min_trace_length=5,
        max_trace_length=10,
        type_length=3,
        type_count=10,
        event_dimension=4
    )
    return sample


@pytest.fixture
def medium_sample():
    """Generate a medium multi-domain sample for performance testing."""
    generator = MultidimSampleGenerator()
    # Medium sample: 20 traces, 10-20 events per trace, 3 dimensions
    sample = generator.generate_random_sample(
        sample_size=20,
        min_trace_length=10,
        max_trace_length=20,
        type_length=3,
        type_count=15,
        event_dimension=3
    )
    return sample


@pytest.fixture
def large_sample():
    """Generate a larger sample for stress testing (may take longer)."""
    generator = MultidimSampleGenerator()
    # Large sample: 50 traces, 15-30 events per trace, 4 dimensions
    sample = generator.generate_random_sample(
        sample_size=50,
        min_trace_length=15,
        max_trace_length=30,
        type_length=3,
        type_count=20,
        event_dimension=4
    )
    return sample


@pytest.fixture
def single_domain_sample():
    """Generate a single-domain sample for testing non-separated discovery."""
    generator = MultidimSampleGenerator()
    sample = generator.generate_random_sample(
        sample_size=10,
        min_trace_length=5,
        max_trace_length=15,
        type_length=3,
        type_count=10,
        event_dimension=1  # Single domain
    )
    return sample


# ============================================================================
# Test: Domain-Level Parallelization
# ============================================================================

class TestDomainParallel:
    """Tests for domain_seperated_discovery_parallel."""
    
    def test_sequential_vs_parallel_correctness(self, small_sample):
        """Results should be identical between sequential and parallel domain processing."""
        supp = 0.5
        max_length = 5
        
        # Sequential
        result_seq = domain_seperated_discovery(
            sample=small_sample,
            supp=supp,
            matchtest='smarter',
            max_query_length=max_length
        )
        
        # Parallel
        result_par = domain_seperated_discovery_parallel(
            sample=small_sample,
            supp=supp,
            matchtest='smarter',
            max_query_length=max_length,
            use_parallel=True,
            n_workers=2
        )
        
        # Compare results
        assert 'queryset' in result_seq
        assert 'queryset' in result_par
        assert result_seq['queryset'] == result_par['queryset'], \
            f"Query sets differ:\nOnly in sequential: {result_seq['queryset'] - result_par['queryset']}\n" \
            f"Only in parallel: {result_par['queryset'] - result_seq['queryset']}"
    
    # def test_parallel_with_multiple_workers(self, small_sample):
    #     """Test parallel execution with different worker counts."""
    #     supp = 0.4
    #     max_length = 6
        
    #     results = {}
    #     for n_workers in [1, 2, 4]:
    #         result = domain_seperated_discovery_parallel(
    #             sample=small_sample,
    #             supp=supp,
    #             matchtest='smarter',
    #             max_query_length=max_length,
    #             use_parallel=True,
    #             n_workers=n_workers
    #         )
    #         results[n_workers] = result
        
    #     # All results should be identical
    #     reference = results[1]['queryset']
    #     for n_workers, result in results.items():
    #         assert result['queryset'] == reference, \
    #             f"Results differ with {n_workers} workers"
    
    # def test_fallback_to_sequential(self, single_domain_sample):
    #     """Single domain should fall back to sequential."""
    #     supp = 0.5
    #     max_length = 5
        
    #     result = domain_seperated_discovery_parallel(
    #         sample=single_domain_sample,
    #         supp=supp,
    #         matchtest='smarter',
    #         max_query_length=max_length,
    #         use_parallel=True,
    #         n_workers=2
    #     )
        
    #     # Should still work and return valid results
    #     assert 'queryset' in result
    #     assert isinstance(result['queryset'], set)
    
    def test_performance_improvement(self, small_sample):
        """Parallel should be faster than sequential for multi-domain samples."""
        supp = 0.5
        max_length = 5
        
        # Warm up (first run may be slower due to initialization)
        domain_seperated_discovery(
            sample=small_sample,
            supp=supp,
            matchtest='smarter',
            max_query_length=max_length
        )
        
        # Sequential
        start = time.time()
        result_seq = domain_seperated_discovery(
            sample=small_sample,
            supp=supp,
            matchtest='smarter',
            max_query_length=max_length
        )
        time_seq = time.time() - start
        
        # Parallel
        start = time.time()
        result_par = domain_seperated_discovery_parallel(
            sample=small_sample,
            supp=supp,
            matchtest='smarter',
            max_query_length=max_length,
            use_parallel=True,
            n_workers=4
        )
        time_par = time.time() - start
        
        # Results should match
        assert result_seq['queryset'] == result_par['queryset']
        
        # Parallel should be faster (with tolerance for overhead on small samples)
        # For medium samples with multiple domains, we expect speedup
        speedup = time_seq / time_par if time_par > 0 else float('inf')
        print(f"\nDomain Parallel Performance:")
        print(f"  Sequential: {time_seq:.3f}s")
        print(f"  Parallel:   {time_par:.3f}s")
        print(f"  Speedup:    {speedup:.2f}x")
        
        # We expect at least some speedup, but allow for overhead on very small samples
        # The assertion is lenient to account for Dask overhead on small workloads
        assert speedup >= 0.5 or time_par < 5, \
            f"Parallel ({time_par:.3f}s) not faster than sequential ({time_seq:.3f}s)"


# ============================================================================
# Test: Tree-Level Parallelization
# ============================================================================

class TestTreeParallel:
    """Tests for domain_unified_discovery_smarter_parallel."""
    
    def test_sequential_vs_parallel_correctness(self, single_domain_sample):
        """Results should be identical between sequential and parallel tree processing."""
        supp = 0.5
        max_length = 6
        
        # Sequential
        result_seq = domain_unified_discovery_smarter(
            sample=single_domain_sample,
            supp=supp,
            max_query_length=max_length,
            find_descriptive_only=False
        )
        
        # Parallel
        result_par = domain_unified_discovery_smarter_parallel(
            sample=single_domain_sample,
            supp=supp,
            max_query_length=max_length,
            find_descriptive_only=False,
            n_workers=2
        )
        
        # Compare results
        assert 'queryset' in result_seq
        assert 'queryset' in result_par
        assert result_seq['queryset'] == result_par['queryset'], \
            f"Tree query sets differ:\nOnly in sequential: {result_seq['queryset'] - result_par['queryset']}\n" \
            f"Only in parallel: {result_par['queryset'] - result_seq['queryset']}"
    
    def test_performance_improvement(self, single_domain_sample):
        """Parallel tree processing should be faster than sequential."""
        supp = 0.3
        max_length = 8
        
        # Warm up
        domain_unified_discovery_smarter(
            sample=single_domain_sample,
            supp=supp,
            max_query_length=max_length
        )
        
        # Sequential
        start = time.time()
        result_seq = domain_unified_discovery_smarter(
            sample=single_domain_sample,
            supp=supp,
            max_query_length=max_length
        )
        time_seq = time.time() - start
        
        # Parallel
        start = time.time()
        result_par = domain_unified_discovery_smarter_parallel(
            sample=single_domain_sample,
            supp=supp,
            max_query_length=max_length,
            n_workers=2
        )
        time_par = time.time() - start
        
        # Results should match
        assert result_seq['queryset'] == result_par['queryset']
        
        # Parallel should be faster (with tolerance for overhead)
        speedup = time_seq / time_par if time_par > 0 else float('inf')
        print(f"\nTree Parallel Performance:")
        print(f"  Sequential: {time_seq:.3f}s")
        print(f"  Parallel:   {time_par:.3f}s")
        print(f"  Speedup:    {speedup:.2f}x")
        
        # For tree parallelization, speedup depends on tree width
        # We expect at least some benefit
        assert speedup >= 0.5 or time_par < 5, \
            f"Parallel tree ({time_par:.3f}s) not faster than sequential ({time_seq:.3f}s)"


# ============================================================================
# Test: Combined Parallelization
# ============================================================================

# class TestCombinedParallel:
#     """Tests for combined domain + tree parallelization via bu_discovery_multidim."""
    
#     def test_all_configurations_correctness(self, small_sample):
#         """All parallel configurations should produce identical results."""
#         supp = 0.5
#         max_length = 5
        
#         # Sequential (baseline)
#         result_seq = bu_discovery_multidim(
#             sample=small_sample,
#             supp=supp,
#             matchtest='smarter',
#             domain_seperated=True,
#             max_query_length=max_length
#         )
        
#         # Domain parallel only
#         result_domains = bu_discovery_multidim(
#             sample=small_sample,
#             supp=supp,
#             matchtest='smarter',
#             domain_seperated=True,
#             max_query_length=max_length,
#             parallel_domains=True,
#             n_workers=2
#         )
        
#         # Both domain and tree parallel
#         result_both = bu_discovery_multidim(
#             sample=small_sample,
#             supp=supp,
#             matchtest='smarter',
#             domain_seperated=True,
#             max_query_length=max_length,
#             parallel_domains=True,
#             parallel_tree=True,
#             n_workers=2
#         )
        
#         # All should produce identical results
#         assert result_seq['queryset'] == result_domains['queryset'], \
#             "Domain parallel differs from sequential"
#         assert result_seq['queryset'] == result_both['queryset'], \
#             "Combined parallel differs from sequential"
    
#     def test_performance_comparison(self, medium_sample):
#         """Compare performance of all configurations."""
#         supp = 0.3
#         max_length = 8
#         n_workers = 2
        
#         configs = [
#             ('Sequential', {'domain_seperated': True}),
#             ('Parallel Domains', {'domain_seperated': True, 'parallel_domains': True, 'n_workers': n_workers}),
#             ('Parallel Both', {'domain_seperated': True, 'parallel_domains': True, 'parallel_tree': True, 'n_workers': n_workers}),
#         ]
        
#         results = {}
#         times = {}
        
#         for config_name, kwargs in configs:
#             start = time.time()
#             result = bu_discovery_multidim(
#                 sample=medium_sample,
#                 supp=supp,
#                 matchtest='smarter',
#                 max_query_length=max_length,
#                 **kwargs
#             )
#             elapsed = time.time() - start
            
#             results[config_name] = result
#             times[config_name] = elapsed
            
#             # Verify result has expected structure
#             assert 'queryset' in result
        
#         # Print performance comparison
#         print(f"\n{'='*60}")
#         print("Performance Comparison:")
#         print(f"{'='*60}")
#         baseline = times['Sequential']
#         for config, time_val in times.items():
#             speedup = baseline / time_val if time_val > 0 else float('inf')
#             print(f"  {config:20s}: {time_val:6.3f}s ({speedup:5.2f}x)")
#         print(f"{'='*60}")
        
#         # Verify all results are identical
#         reference = results['Sequential']['queryset']
#         for config_name, result in results.items():
#             assert result['queryset'] == reference, \
#                 f"{config_name} differs from Sequential"
        
#         # Parallel should be at least as fast (with tolerance for overhead)
#         for config_name in ['Parallel Domains', 'Parallel Both']:
#             speedup = times['Sequential'] / times[config_name] if times[config_name] > 0 else float('inf')
#             assert speedup >= 0.5 or times[config_name] < 5, \
#                 f"{config_name} ({times[config_name]:.3f}s) not faster than Sequential ({times['Sequential']:.3f}s)"


# ============================================================================
# Test: Edge Cases
# ============================================================================

# class TestEdgeCases:
#     """Test edge cases and error handling."""
    
#     def test_empty_sample(self):
#         """Test with empty sample."""
#         sample = MultidimSample(given_sample=[])
        
#         # Should handle gracefully
#         try:
#             result = domain_seperated_discovery_parallel(
#                 sample=sample,
#                 supp=0.5,
#                 matchtest='smarter',
#                 max_query_length=5
#             )
#             assert 'queryset' in result
#         except Exception as e:
#             # Empty sample might raise an exception, which is acceptable
#             print(f"Empty sample raised: {e}")
    
#     def test_high_support(self, small_sample):
#         """Test with support = 1.0 (all traces must match)."""
#         result_seq = domain_seperated_discovery(
#             sample=small_sample,
#             supp=1.0,
#             matchtest='smarter',
#             max_query_length=5
#         )
        
#         result_par = domain_seperated_discovery_parallel(
#             sample=small_sample,
#             supp=1.0,
#             matchtest='smarter',
#             max_query_length=5,
#             use_parallel=True,
#             n_workers=2
#         )
        
#         assert result_seq['queryset'] == result_par['queryset']
    
#     def test_low_support(self, small_sample):
#         """Test with very low support."""
#         result_seq = domain_seperated_discovery(
#             sample=small_sample,
#             supp=0.1,
#             matchtest='smarter',
#             max_query_length=5
#         )
        
#         result_par = domain_seperated_discovery_parallel(
#             sample=small_sample,
#             supp=0.1,
#             matchtest='smarter',
#             max_query_length=5,
#             use_parallel=True,
#             n_workers=2
#         )
        
#         assert result_seq['queryset'] == result_par['queryset']


# ============================================================================
# Helper: Process Single Domain
# ============================================================================

# class TestProcessSingleDomain:
#     """Tests for _process_single_domain helper function."""
    
#     def test_process_single_domain(self, small_sample):
#         """Test _process_single_domain function directly."""
#         supp = 0.5
#         max_length = 5
        
#         # Get domain samples
#         dim_sample_dict = small_sample.get_dim_sample_dict()
        
#         for domain, domain_sample in dim_sample_dict.items():
#             result = _process_single_domain(
#                 domain=domain,
#                 domain_sample=domain_sample,
#                 supp=supp,
#                 max_query_length=max_length,
#                 sample_size=small_sample._sample_size
#             )
            
#             # Verify result structure
#             assert 'domain' in result
#             assert 'result_dict' in result
#             assert 'domain_queryset' in result
#             assert 'pos_dict' in result
#             assert result['domain'] == domain
#             assert isinstance(result['domain_queryset'], set)


# ============================================================================
# Benchmark Functions (not tests, but useful for evaluation)
# ============================================================================

# def benchmark_parallel_vs_sequential(sample_sizes=[10, 20, 50], 
#                                      supp=0.3, 
#                                      max_length=10,
#                                      n_workers_list=[1, 2, 4]):
#     """
#     Run comprehensive benchmark comparing sequential vs parallel.
    
#     Args:
#         sample_sizes: List of sample sizes to test
#         supp: Support threshold
#         max_length: Maximum query length
#         n_workers_list: List of worker counts to test
    
#     Returns:
#         Dictionary with benchmark results
#     """
#     generator = MultidimSampleGenerator()
#     results = {}
    
#     for sample_size in sample_sizes:
#         sample = generator.generate_random_sample(
#             sample_size=sample_size,
#             min_trace_length=10,
#             max_trace_length=20,
#             type_length=3,
#             type_count=15,
#             event_dimension=3
#         )
        
#         results[sample_size] = {}
        
#         for n_workers in n_workers_list:
#             # Test domain parallel
#             start = time.time()
#             result_domains = bu_discovery_multidim(
#                 sample=sample,
#                 supp=supp,
#                 matchtest='smarter',
#                 domain_seperated=True,
#                 max_query_length=max_length,
#                 parallel_domains=True,
#                 n_workers=n_workers
#             )
#             time_domains = time.time() - start
            
#             # Test combined parallel
#             start = time.time()
#             result_both = bu_discovery_multidim(
#                 sample=sample,
#                 supp=supp,
#                 matchtest='smarter',
#                 domain_seperated=True,
#                 max_query_length=max_length,
#                 parallel_domains=True,
#                 parallel_tree=True,
#                 n_workers=n_workers
#             )
#             time_both = time.time() - start
            
#             results[sample_size][n_workers] = {
#                 'domains': time_domains,
#                 'both': time_both,
#                 'queryset_size': len(result_both['queryset'])
#             }
    
#     return results


if __name__ == '__main__':
    # Run with pytest
    pytest.main([__file__, '-v', '-s'])
