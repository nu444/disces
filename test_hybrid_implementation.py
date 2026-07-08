#!/usr/bin/env python3
"""
Test script for the new hybrid BFS-DFS parallel discovery implementation.

This script tests:
1. Correctness: Compare results between sequential, existing parallel, and new hybrid implementations
2. Performance: Compare runtime between implementations
"""

import logging
import sys
import os
import time
import multiprocessing as mp
from dask import delayed, compute
from dask.distributed import Client, LocalCluster
import multiprocessing as mp

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from generator_multidim import MultidimSampleGenerator
from sample_multidim import MultidimSample
from discovery_bu_multidim import (
    domain_seperated_discovery,
    domain_seperated_discovery_double_parallel,
    domain_seperated_discovery_parallel,
    domain_unified_discovery_smarter,
    domain_unified_discovery_smarter_parallel,
    domain_unified_discovery_hybrid_parallel
)

def create_test_samples():
    """Create test samples of various sizes and complexities."""
    generator = MultidimSampleGenerator()
    
    samples = {}
    
    # Tiny sample - should trigger sequential fallback in hybrid
    samples['tiny'] = generator.generate_random_sample(
        sample_size=3,
        min_trace_length=3,
        max_trace_length=5,
        type_length=2,
        type_count=5,
        event_dimension=1
    )
    
    # Small sample for quick testing
    samples['small'] = generator.generate_random_sample(
        sample_size=5,
        min_trace_length=5,
        max_trace_length=8,
        type_length=2,
        type_count=8,
        event_dimension=2
    )
    
    # Medium sample for more thorough testing
    samples['medium'] = generator.generate_random_sample(
        sample_size=8,
        min_trace_length=6,
        max_trace_length=12,
        type_length=3,
        type_count=10,
        event_dimension=2
    )

    # Large sample for more thorough testing
    samples['large'] = generator.generate_random_sample(
        sample_size=8,
        min_trace_length=6,
        max_trace_length=6,
        type_length=3,
        type_count=10,
        event_dimension=7
    )
    
    return samples

def test_correctness(sample, supp=0.5, max_query_length=10):
    """Test that all three implementations produce the same results."""
    print(f"\n=== Testing correctness on sample with {len(sample._sample)} traces ===")
    
    # Test parameters
    n_workers = min(4, mp.cpu_count())  # Use 2 workers for testing
    
    try:
        # Sequential (ground truth)
        print("Running sequential implementation...")
        start_time = time.time()
        sequential_result = domain_unified_discovery_smarter(
            sample, supp, max_query_length, find_descriptive_only=True
        )
        sequential_time = time.time() - start_time
        print(f"Sequential: {sequential_time:.3f}s")
        
        # Existing parallel
        print("Running existing parallel implementation...")
        start_time = time.time()
        parallel_result = domain_unified_discovery_smarter_parallel(
            sample, supp, max_query_length, find_descriptive_only=True, 
            n_workers=n_workers
        )
        parallel_time = time.time() - start_time
        print(f"Existing parallel: {parallel_time:.3f}s")
        
        # New hybrid parallel
        print("Running new hybrid parallel implementation...")
        start_time = time.time()
        hybrid_result = domain_unified_discovery_hybrid_parallel(
            sample, supp, max_query_length, find_descriptive_only=True, 
            n_workers=n_workers
        )
        hybrid_time = time.time() - start_time
        print(f"Hybrid parallel: {hybrid_time:.3f}s")
        
        # Compare results
        seq_queryset = sequential_result['queryset']
        par_queryset = parallel_result['queryset']
        hib_queryset = hybrid_result['queryset']
        
        print(f"\nResults comparison:")
        print(f"Sequential queryset size: {len(seq_queryset)}")
        print(f"Parallel queryset size: {len(par_queryset)}")
        print(f"Hybrid queryset size: {len(hib_queryset)}")
        
        # Check if all queries match
        seq_par_match = seq_queryset == par_queryset
        seq_hib_match = seq_queryset == hib_queryset
        par_hib_match = par_queryset == hib_queryset
        
        print(f"Sequential == Parallel: {seq_par_match}")
        print(f"Sequential == Hybrid: {seq_hib_match}")
        print(f"Parallel == Hybrid: {par_hib_match}")
        
        if not seq_par_match:
            print(f"Sequential vs Parallel mismatch:")
            print(f"Only in sequential: {seq_queryset - par_queryset}")
            print(f"Only in parallel: {par_queryset - seq_queryset}")
        
        if not seq_hib_match:
            print(f"Sequential vs Hybrid mismatch:")
            print(f"Only in sequential: {seq_queryset - hib_queryset}")
            print(f"Only in hybrid: {hib_queryset - seq_queryset}")
        
        if not par_hib_match:
            print(f"Parallel vs Hybrid mismatch:")
            print(f"Only in parallel: {par_queryset - hib_queryset}")
            print(f"Only in hybrid: {hib_queryset - par_queryset}")
            
        return seq_par_match and seq_hib_match and par_hib_match
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_performance(sample, supp=0.5, max_query_length=10, client=None):
    """Compare performance of the implementations."""
    print(f"\n=== Performance comparison on sample with {len(sample._sample)} traces ===")
    
    n_workers = min(2, mp.cpu_count())
    
    # Warm up
    # print("Warming up...")
    # domain_unified_discovery_smarter(sample, supp, max_query_length)
    # domain_seperated_discovery(sample, supp, "smarter", max_query_length)
    # domain_seperated_discovery_parallel(sample, supp, "smarter", max_query_length, n_workers=n_workers)
    # # domain_seperated_discovery_parallel(sample, supp, "smarter", max_query_length, n_workers=n_workers, parallel_tree = True, client=client)
    # # domain_unified_discovery_smarter_parallel(sample, supp, max_query_length, n_workers=n_workers, client=client)
    # domain_unified_discovery_hybrid_parallel(sample, supp, max_query_length, n_workers=n_workers, client=client)
    
    # Sequential DUC
    # print("Running sequential implementation...")
    # start_time = time.time()
    # domain_unified_discovery_smarter(sample, supp, max_query_length)
    # sequential_time = time.time() - start_time

    # # Sequential DUS
    print("Running sequential implementation...")
    start_time = time.time()
    domain_seperated_discovery(sample, supp, "smarter", max_query_length)
    sequential_separated_time = time.time() - start_time

    # # Parallel Domains
    print("Running domain parallel implementation...")
    start_time = time.time()
    domain_seperated_discovery_parallel(sample, supp, "smarter", max_query_length, n_workers=n_workers)
    domain_parallel_time = time.time() - start_time

    print("Running double domain parallel implementation...")
    start_time = time.time()
    domain_seperated_discovery_double_parallel(sample, supp, "smarter", max_query_length, use_parallel=True, n_workers=4, client=None)
    domain_double_parallel_time = time.time() - start_time

    # Parallel Domains and parallel tree
    # print("Running domain parallel implementation...")
    # start_time = time.time()
    # domain_seperated_discovery_parallel(sample, supp, "smarter", max_query_length, n_workers=n_workers, parallel_tree = True)
    # domain_tree_parallel_time = time.time() - start_time
    
    # # Existing parallel
    # print("Running existing parallel implementation...")
    # start_time = time.time()
    # domain_unified_discovery_smarter_parallel(sample, supp, max_query_length, n_workers=n_workers)
    # parallel_time = time.time() - start_time
    
    # Hybrid parallel
    print("Running hybrid parallel implementation...")
    start_time = time.time()
    domain_unified_discovery_hybrid_parallel(sample, supp, max_query_length, n_workers=n_workers, client=client)
    hybrid_time = time.time() - start_time
    
    print(f"\nPerformance Results:")
    #print(f"Sequential Combined:     {sequential_time:.3f}s")
    print(f"Sequential Separated:     {sequential_separated_time:.3f}s")
    print(f"Domain Parallel: {domain_parallel_time:.3f}s (speedup: {sequential_separated_time/domain_parallel_time:.2f}x)")
    print(f"Domain Double Parallel: {domain_double_parallel_time:.3f}s (speedup: {sequential_separated_time/domain_double_parallel_time:.2f}x)")
    #print(f"Domain and tree Parallel: {domain_tree_parallel_time:.3f}s (speedup: {sequential_time/domain_tree_parallel_time:.2f}x)")
    #print(f"Hybrid Parallel:   {hybrid_time:.3f}s (speedup: {sequential_time/hybrid_time:.2f}x)")
    
    return {
        #'sequential': sequential_time,
        'domains': domain_parallel_time,
        #'parallel': domain_tree_parallel_time,
        #'hybrid': hybrid_time
    }

def main():
    """Main test function."""
    print("Testing Hybrid BFS-DFS Parallel Discovery Implementation")
    print("=" * 60)
    
    # Create test samples
    samples = create_test_samples()
    
    # Test correctness on all sample sizes
    # correctness_passed = True
    # for sample_name, sample in samples.items():
    #     print(f"\n{'='*20} {sample_name.upper()} SAMPLE TEST {'='*20}")
    #     passed = test_correctness(sample, supp=0.5, max_query_length=8)
    #     if not passed:
    #         correctness_passed = False
    
    with LocalCluster(n_workers=4, threads_per_worker=1,
                      memory_limit='4GB', silence_logs=logging.ERROR) as cluster:
        client = Client(cluster)
        # Test performance on medium sample
        print(f"\n{'='*20} PERFORMANCE COMPARISON {'='*20}")
        performance_results = test_performance(samples['large'], supp=0.5, max_query_length=8, client=client)
        client.close()

        # Summary
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        
        # if correctness_passed:
        #     print("✓ All correctness tests passed!")
        # else:
        #     print("✗ Some correctness tests failed!")
        
        print(f"\nPerformance summary:")
        for impl, time_val in performance_results.items():
            print(f"{impl}: {time_val:.3f}s")
        
        #print(f"\nHybrid vs Sequential speedup: {performance_results['sequential']/performance_results['hybrid']:.2f}x")
        #print(f"Hybrid vs Existing Parallel speedup: {performance_results['parallel']/performance_results['hybrid']:.2f}x")

if __name__ == "__main__":
    main()