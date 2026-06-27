#!/usr/bin/env python3
"""
Debug script to understand what's happening in the hybrid implementation.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from generator_multidim import MultidimSampleGenerator
from discovery_bu_multidim import domain_unified_discovery_hybrid_parallel

def debug_hybrid():
    """Debug the hybrid implementation."""
    generator = MultidimSampleGenerator()
    
    # Create a tiny sample
    sample = generator.generate_random_sample(
        sample_size=3,
        min_trace_length=3,
        max_trace_length=5,
        type_length=2,
        type_count=5,
        event_dimension=1
    )
    
    print("Sample traces:")
    for i, trace in enumerate(sample._sample):
        print(f"  {i}: {trace}")
    
    print(f"\nCalling hybrid discovery with n_workers=2...")
    
    # Add some debugging to the function
    import discovery_bu_multidim as disco
    
    # Monkey patch to add debugging
    original_hybrid = disco.domain_unified_discovery_hybrid_parallel
    
    def debug_hybrid_parallel(sample, supp, max_query_length, only_types=False,
                              find_descriptive_only=True, all_patternset=None,
                              n_workers=None):
        print(f"Starting hybrid discovery with n_workers={n_workers}")
        
        # Call the original function but add debugging
        from dask.distributed import Client, LocalCluster, Queue
        import multiprocessing as mp
        from collections import deque
        from math import ceil
        import logging
        
        # Initialization (same as original)
        if max_query_length == -1:
            threshold = ceil(sample._sample_size * supp)
            trace_length = sorted([len(trace.split()) for trace in sample._sample])
            max_query_length = trace_length[sample._sample_size - threshold]

        query_dict = {}
        matching_dict = {}
        non_matching_dict = {}
        domain_cnt = sample._sample_event_dimension
        alphabet = set()
        gen_event = ';' * domain_cnt
        gen_event_list = [i for i in gen_event]
        att_vsdb = sample.get_att_vertical_sequence_database()
        sample_size = sample._sample_size
        vsdb = {}

        # Build patternset and vsdb (same as original)
        if all_patternset:
            patternset = {}
            for domain, dom_vsdb in att_vsdb.items():
                patternset[domain] = set()
                for key, value in dom_vsdb.items():
                    new_key = ''.join(gen_event_list[:domain] + [key] + gen_event_list[domain:])
                    vsdb[new_key] = value
                    if not only_types:
                        for item in value.keys():
                            if len(value[item]) >= 2:
                                patternset[domain].add(key)
                                break
        else:
            patternset = {}
            all_patternset_local = {}
            for domain, dom_vsdb in att_vsdb.items():
                patternset[domain] = set()
                all_patternset_local[domain] = {trace_id: set() for trace_id in range(sample_size)}
                for key, value in dom_vsdb.items():
                    new_key = ''.join(gen_event_list[:domain] + [key] + gen_event_list[domain:])
                    vsdb[new_key] = value
                    if not only_types:
                        for item in value.keys():
                            if len(value[item]) >= 2:
                                all_patternset_local[domain][item].add(key)
                                patternset[domain].add(key)

        if supp == 1.0:
            _, min_trace_length = sample.get_sample_min_trace()
            max_query_length = min(max_query_length, min_trace_length)

        sample_sized_support = ceil(sample._sample_size * supp)
        alphabet = {symbol for symbol, value in vsdb.items() if len(value) >= sample_sized_support}
        parent_dict = {}
        alphabet = sorted(alphabet)

        # Initialize root query
        from query_multidim import MultidimQuery
        query = MultidimQuery()
        query.set_query_string(gen_event)
        querystring_root = query._query_string
        matching_dict[querystring_root] = query
        parent_dict[querystring_root] = query

        # Get initial children
        children = disco._next_queries_multidim(query, alphabet, max_query_length, patternset)
        parent_dict.update({child._query_string: query for child in children})
        
        print(f"Root: {querystring_root}")
        print(f"Initial children: {len(children)}")
        for i, child in enumerate(children):
            print(f"  {i}: {child._query_string}")

        n_workers = n_workers or mp.cpu_count()
        print(f"n_workers: {n_workers}")

        # Phase 1: Sequential BFS
        bfs_queue = deque()
        current_level = children
        
        print(f"Starting BFS phase...")
        while len(current_level) < n_workers and current_level:
            print(f"  Current level size: {len(current_level)}, BFS queue size: {len(bfs_queue)}")
            next_level = []
            
            for i, q in enumerate(current_level):
                print(f"    Processing query {i}: {q._query_string}")
                q.set_query_matchtest('smarter')
                q_dict_iter_local = {}
                
                from hyper_linked_tree import HyperLinkedTree
                query_tree = HyperLinkedTree(ceil(supp*sample._sample_size),
                                            event_dimension=sample._sample_event_dimension)
                
                try:
                    matched = q.match_sample(
                        sample=sample, supp=supp, dict_iter=q_dict_iter_local,
                        patternset=all_patternset_local if all_patternset_local else patternset,
                        parent_dict=parent_dict
                    )
                    print(f"      Matched: {matched}")
                except Exception as e:
                    print(f"      Error matching: {e}")
                    matched = False
                
                if matched:
                    children_list = disco._next_queries_multidim(q, alphabet, max_query_length, patternset)
                    print(f"      Children: {len(children_list)}")
                    for j, child in enumerate(children_list):
                        print(f"        {j}: {child._query_string}")
                    next_level.extend(children_list)
                else:
                    print(f"      No children (not matched)")
            
            print(f"  Next level size: {len(next_level)}")
            current_level = next_level
        
        # Set BFS queue
        if current_level:
            bfs_queue = deque(current_level)
            print(f"BFS queue set with {len(bfs_queue)} nodes")
            for i, node in enumerate(bfs_queue):
                print(f"  {i}: {node._query_string}")
        else:
            print("BFS queue is empty - using sequential fallback")
        
        print(f"BFS queue final size: {len(bfs_queue)}")
        
        # Check fallback condition
        if not bfs_queue:
            print("Returning sequential result")
            return {"queryset": set(), "querycount": 0}  # Simplified
        
        print("Proceeding to parallel phase...")
        # We would proceed to parallel phase here, but let's stop for debugging
        return {"queryset": set(), "querycount": 0}
    
    result = debug_hybrid_parallel(sample, 0.5, 8, n_workers=2)
    print(f"Result: {result}")

if __name__ == "__main__":
    debug_hybrid()