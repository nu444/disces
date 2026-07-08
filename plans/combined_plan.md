# Plan: Combined Domain-Separated + Tree Parallelization

## Problem Statement
We need to create a new function that combines:
1. Domain-separated BFS (from `domain_seperated_discovery_parallel` at line 187)
2. Tree traversal parallelization (from `domain_unified_discovery_hybrid_parallel` at line 2449)

The key constraint: We cannot nest Dask tasks, so we need a single unified approach.

## Clarified Requirements (from User)

1. **Patternset**: Workers use domain-specific patternset, all patternsets transferred once via `client.run()`, workers select appropriate one
2. **Alphabet**: Each domain uses its own alphabet (generated from its sample)
3. **State isolation**: Domains kept completely separate; merging only at the very end (like lines 253-445 in existing code)

## Understanding the Approach

After analyzing the code and user clarifications, the design is:

1. **Domain-Separated BFS Phase**: For each domain (processed independently), perform BFS until sum of all domain frontiers ≥ n_workers
2. **Per-Domain DFS Phase**: Workers process (query, domain) pairs using domain-specific sample, alphabet, and patternset
3. **Complete Separation**: Each domain maintains its own parent_dict, dict_iter, matching_dict - no sharing between domains
4. **Final Merge**: Only at the end, merge results from all domains (similar to lines 253-445)

The critical insight: Domains are completely independent throughout BFS and DFS. Only the final result merging combines them.

## Solution Architecture

### New Function: `domain_seperated_hybrid_discovery_parallel`

This function will:

1. **Setup**: Get domain samples and pre-compute patternsets for each domain
2. **BFS Phase**: For each domain, perform BFS sequentially until sum of all domain frontiers >= n_workers
3. **DFS Phase**: Distribute all frontier nodes (tagged with their domain) to workers for parallel DFS
4. **Merge**: Combine results from all workers

### Key Design Decisions

#### 1. Domain Tracking for Queries
Since domains are completely separate, each (query, domain) pair is processed independently. We track domain explicitly with each query.

**Implementation**: Use tuples `(query, domain)` throughout to maintain domain association.

#### 2. Patternset Handling
- Pre-compute `all_domain_patternsets = {domain: patternset_dict}` before BFS
- Transfer once to all workers via `client.run()`
- Each worker uses `all_domain_patternsets[domain]` for processing queries from that domain

#### 3. Domain-Specific Everything
Each domain has:
- Its own Sample (`domain_sample`)
- Its own alphabet
- Its own patternset
- Its own parent_dict, dict_iter, matching_dict (kept separate, merged only at end)

#### 4. Worker Task Structure
Each worker receives:
- A list of `(query, domain)` pairs to process
- All domain-specific data via module globals (samples, alphabets, patternsets, etc.)

Worker logic:
```python
def _hybrid_domain_worker(seed_node_domain_pairs):
    # list of (query, domain) pairs
    for query, domain in seed_node_domain_pairs:
        # Get domain-specific data from globals
        domain_sample = all_domain_samples[domain]
        domain_alphabet = all_domain_alphabets[domain]
        domain_patternset = all_domain_patternsets[domain]
        # Perform DFS using domain-specific data
```

#### 5. BFS Coordination
Unlike `domain_unified_discovery_hybrid_parallel` which does BFS on a single unified tree, we need to:
- Run separate BFS for each domain
- Track frontier size per domain
- Stop when sum of all domain frontiers >= n_workers
- Collect all frontier nodes with domain tags

Each domain's BFS is independent and uses only that domain's data.

### Implementation Steps

#### Step 1: Implement Domain-Specific BFS
Create a helper that performs BFS for a single domain (similar to `domain_unified_discovery_hybrid_parallel` but stops when frontier is large enough):

```python
def _domain_bfs_to_size(domain_sample, supp, max_query_length, patternset, 
                       alphabet, min_frontier_size):
    """
    Perform BFS for a single domain until frontier >= min_frontier_size.
    Returns state dict with current_level (frontier), parent_dict, dict_iter, etc.
    All data is specific to this domain only.
    """
    # Similar to domain_unified_discovery_hybrid_parallel's BFS phase
    # But simpler: just BFS, no parallel DFS
    # Returns: {'current_level': [...], 'parent_dict': {...}, 'dict_iter': {...}, ...}
```

#### Step 2: Create Domain-Aware Hybrid Worker
Create a new worker that processes domain-specific (query, domain) pairs:

```python
def _hybrid_domain_worker(seed_node_domain_pairs, domain_bfs_state_snapshot):
    """
    Worker performs DFS from seed nodes with domain awareness.
    
    Each seed is a (query, domain) tuple. The worker processes each using
    domain-specific sample, alphabet, patternset, and state.
    
    Args:
        seed_node_domain_pairs: list of (query, domain) tuples
        domain_bfs_state_snapshot: dict of {domain: state_dict} with BFS-phase snapshots
    
    Returns:
        dict of {domain: result_dict} with per-domain results
    """
    import sys
    m = sys.modules[__name__]
    
    # Access domain-specific data from globals
    all_domain_samples = m._hybrid_all_domain_samples
    all_domain_alphabets = m._hybrid_all_domain_alphabets
    all_domain_patternsets = m._hybrid_all_domain_patternsets
    supp = m._hybrid_supp
    max_query_length = m._hybrid_max_query_length
    
    # Results per domain
    domain_results = {}
    
    # Group seeds by domain for efficiency
    seeds_by_domain = {}
    for query, domain in seed_node_domain_pairs:
        if domain not in seeds_by_domain:
            seeds_by_domain[domain] = []
        seeds_by_domain[domain].append(query)
    
    # Process each domain's seeds
    for domain, seeds in seeds_by_domain.items():
        domain_sample = all_domain_samples[domain]
        domain_alphabet = all_domain_alphabets[domain]
        domain_patternset = all_domain_patternsets[domain]
        
        # Get BFS-phase snapshot for this domain
        bfs_state = domain_bfs_state_snapshot[domain]
        local_parent_dict = dict(bfs_state['parent_dict'])
        local_dict_iter = dict(bfs_state['dict_iter'])
        
        # Initialize result tracking for this domain
        local_matching_dict = {}
        local_non_matching_dict = {}
        local_dict_iter_updates = {}
        local_parent_dict_updates = {}
        querycount = 0
        non_descriptive = set()
        
        stack = list(seeds)  # Start DFS from BFS frontier
        
        while stack:
            query = stack.pop()
            querystring = query._query_string
            query.set_query_matchtest('smarter')
            querycount += 1
            
            matched = query.match_sample(
                sample=domain_sample,
                supp=supp,
                dict_iter=local_dict_iter,
                patternset=domain_patternset,
                parent_dict=local_parent_dict
            )
            
            if matched:
                local_matching_dict[querystring] = query
                non_descriptive.add(local_parent_dict[querystring]._query_string)
                
                # Generate children using domain-specific data
                children_list = _next_queries_multidim(
                    query, domain_alphabet, max_query_length, domain_patternset
                )
                for child in children_list:
                    local_parent_dict[child._query_string] = query
                    stack.append(child)
            else:
                local_non_matching_dict[querystring] = query
        
        domain_results[domain] = {
            'matching_dict': local_matching_dict,
            'non_matching_dict': local_non_matching_dict,
            'parent_dict': local_parent_dict,
            'dict_iter': local_dict_iter,
            'querycount': querycount
        }
    
    return domain_results
```

#### Step 3: Create Main Combined Function
Implement `domain_seperated_hybrid_discovery_parallel()`:

```python
def domain_seperated_hybrid_discovery_parallel(
    sample, supp, matchtest, max_query_length, 
    n_workers=None, client=None
):
    """
    Combined domain-separated BFS + parallel DFS discovery.
    
    Phase 1: Domain-separated BFS until total frontier >= n_workers
    Phase 2: Parallel DFS from all frontier nodes with domain-aware processing
    Phase 3: Merge results from all domains (like domain_seperated_discovery_parallel)
    """
    # Setup
    dim_sample_dict = sample.get_dim_sample_dict()
    domain_cnt = len(dim_sample_dict)
    n_workers = n_workers or mp.cpu_count()
    
    # Pre-compute domain-specific data
    all_domain_samples = {}
    all_domain_alphabets = {}
    all_domain_patternsets = {}
    
    for domain, domain_sample in dim_sample_dict.items():
        all_domain_samples[domain] = domain_sample
        
        # Compute alphabet for this domain
        sample_sized_support = ceil(domain_sample._sample_size * supp)
        att_vsdb = domain_sample.get_att_vertical_sequence_database()
        vsdb = {}
        for key, value in att_vsdb.items():
            vsdb[key] = value
        alphabet = sorted({sym for sym, val in vsdb.items() if len(val) >= sample_sized_support})
        all_domain_alphabets[domain] = alphabet
        
        # Compute patternset for this domain
        vert_db = domain_sample.get_att_vertical_sequence_database()
        patternset_dict = {trace_id: set() for trace_id in range(sample._sample_size)}
        for key, value in vert_db.items():
            for letter, pos_dict in value.items():
                for trace_id, positions in pos_dict.items():
                    if len(positions) >= 2:
                        patternset_dict[trace_id].add(letter)
        all_domain_patternsets[domain] = patternset_dict
    
    # Phase 1: Domain-separated BFS until total frontier >= n_workers
    # Initialize BFS state for each domain
    domain_bfs_states = {}
    for domain, domain_sample in dim_sample_dict.items():
        domain_bfs_states[domain] = _domain_bfs_to_size(
            domain_sample=domain_sample,
            supp=supp,
            max_query_length=max_query_length,
            patternset=all_domain_patternsets[domain],
            alphabet=all_domain_alphabets[domain],
            min_frontier_size=n_workers  # Each domain tries to reach this
        )
    
    # Check total frontier size
    total_frontier_size = sum(len(state['current_level']) for state in domain_bfs_states.values())
    
    # If not enough, we need to continue BFS for each domain
    # But _domain_bfs_to_size already ran until each domain's frontier >= n_workers
    # So total should be >= n_workers * domain_cnt, which is definitely >= n_workers
    # Actually, we want to stop when total >= n_workers, not per domain
    
    # Let's reconsider: we want to stop BFS for ALL domains when sum of frontiers >= n_workers
    # So we need coordinated BFS
    
    # Better approach: do BFS level-by-level for all domains together
    domain_bfs_states = _init_domain_bfs_states(
        dim_sample_dict, supp, max_query_length, 
        all_domain_patternsets, all_domain_alphabets
    )
    
    total_frontier_size = sum(len(state['current_level']) for state in domain_bfs_states.values())
    
    while total_frontier_size < n_workers:
        # Process one BFS level for all domains
        for domain in dim_sample_dict.keys():
            state = domain_bfs_states[domain]
            if state['current_level']:  # Only if this domain has nodes to process
                state = _process_domain_bfs_level(
                    state, all_domain_patternsets[domain], 
                    all_domain_alphabets[domain], max_query_length
                )
                domain_bfs_states[domain] = state
        
        total_frontier_size = sum(len(state['current_level']) for state in domain_bfs_states.values())
        
        if total_frontier_size == 0:
            # All domains exhausted
            break
    
    # Collect all frontier nodes with domain tags
    all_seed_nodes = []  # list of (query, domain) pairs
    for domain, state in domain_bfs_states.items():
        for query in state['current_level']:
            all_seed_nodes.append((query, domain))
    
    # Phase 2: Ship to workers for parallel DFS
    
    # Ship domain-specific data to all workers once
    client.run(
        _set_hybrid_domain_globals,
        all_domain_samples, supp, max_query_length,
        all_domain_alphabets, all_domain_patternsets
    )
    
    # Partition seeds across workers (round-robin)
    partitions = [[] for _ in range(n_workers)]
    for i, (query, domain) in enumerate(all_seed_nodes):
        partitions[i % n_workers].append((query, domain))
    
    # Submit tasks - each worker gets its partition + BFS state snapshot
    domain_bfs_state_snapshot = {d: {
        'parent_dict': dict(s['parent_dict']),
        'dict_iter': dict(s['dict_iter'])
    } for d, s in domain_bfs_states.items()}
    
    futures = [
        client.submit(_hybrid_domain_worker, partition, domain_bfs_state_snapshot, pure=False)
        for partition in partitions
    ]
    
    wait(futures)
    worker_results = client.gather(futures)
    
    # Phase 3: Merge worker results by domain
    # Each worker returns {domain: result_dict}
    final_domain_results = {}  # {domain: merged_result}
    for worker_result in worker_results:
        for domain, result in worker_result.items():
            if domain not in final_domain_results:
                final_domain_results[domain] = result
            else:
                # Merge results from different workers for same domain
                existing = final_domain_results[domain]
                existing['matching_dict'].update(result['matching_dict'])
                existing['non_matching_dict'].update(result['non_matching_dict'])
                existing['parent_dict'].update(result['parent_dict'])
                existing['dict_iter'].update(result['dict_iter'])
                existing['querycount'] += result['querycount']
    
    # Phase 4: Merge all domain results (like domain_seperated_discovery_parallel lines 253-445)
    return _merge_all_domain_results(final_domain_results, sample, supp, matchtest, max_query_length)
```

#### Step 4: Implement Helper Functions

1. `_init_domain_bfs_states(...)`: Initialize BFS state for all domains
2. `_process_domain_bfs_level(state, patternset, alphabet, max_qry_len)`: Process one BFS level for a domain
3. `_domain_bfs_to_size(...)`: Perform BFS for a domain until frontier >= min_size
4. `_set_hybrid_domain_globals(...)`: Set worker globals with all domain data
5. `_hybrid_domain_worker(seed_pairs, bfs_state_snapshot)`: Domain-aware worker (see Step 2)
6. `_merge_all_domain_results(...)`: Merge results from all domains (like lines 253-445)

### Implementation Details

#### BFS Phase (Per Domain)
Each domain's BFS is independent and follows the same pattern as `domain_unified_discovery_hybrid_parallel`:
- Initialize with root query (general event for that domain)
- Process level by level
- For each query, match against domain's sample, generate children
- Track current_level (frontier), parent_dict, dict_iter

The only difference: we stop when the sum of all domains' frontier sizes >= n_workers.

#### DFS Phase (Per Worker)
Each worker:
- Receives a list of (query, domain) pairs
- For each pair, uses domain-specific sample, alphabet, patternset
- Performs DFS independently for each domain's queries
- Returns results grouped by domain

#### Merge Phase
After all workers complete:
1. Merge results from different workers for the same domain
2. Apply the same merging logic as `domain_seperated_discovery_parallel` (lines 253-445)
3. Return the final merged result

### Key Implementation Points

1. **`_next_queries_multidim` with domain-specific patternset**: When generating children, pass the domain's patternset to ensure correct child generation.

2. **Worker grouping by domain**: Workers group seeds by domain and process all seeds from the same domain together. This is more efficient than switching domains for each query.

3. **State isolation**: Each domain maintains completely separate state. The BFS phase state (parent_dict, dict_iter) for each domain is snapshotted and provided to workers.

4. **Result merging**: Results from different workers for the same domain are merged by dictionary updates. This works because each worker processed disjoint sets of queries.

### Questions Resolved

Based on user input:
1. **Patternset**: Each worker has all patternsets, uses domain-specific one for each query ✓
2. **Alphabet**: Each domain uses its own alphabet ✓
3. **State isolation**: Domains kept completely separate, merging only at end ✓

## Recommended Implementation Order

1. **`_set_hybrid_domain_globals`**: Set up module globals for workers with all domain-specific data

2. **`_hybrid_domain_worker`**: Implement worker that processes (query, domain) pairs with domain-specific data

3. **`_init_domain_bfs_states`**: Initialize BFS state for each domain

4. **`_process_domain_bfs_level`**: Process one BFS level for a domain

5. **`domain_seperated_hybrid_discovery_parallel`**: Main function coordinating BFS and DFS

6. **`_merge_all_domain_results`**: Merge results from all domains (reuse logic from lines 253-445)

## Files to Modify
- `/Users/nilsu/Documents/disces/src/discovery_bu_multidim.py` - Add all new functions

## Testing Strategy (User will handle)
- Test with small multi-domain samples
- Verify each domain's BFS stops when total frontier >= n_workers
- Check workers correctly use domain-specific samples, alphabets, patternsets
- Validate DFS produces expected results per domain
- Ensure final merge matches `domain_seperated_discovery_parallel` output
