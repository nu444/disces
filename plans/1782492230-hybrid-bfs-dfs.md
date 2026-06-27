# Plan: Hybrid BFS-DFS Parallel Query Discovery (ALTERNATIVE APPROACH)

## Relationship to Other Plans

**This is an ALTERNATIVE approach** to the batching + worker globals strategy documented in `1782492230-fair-brave-pixel.md`. 

- **Previous plan** (batching): Layer-based BFS with batched tasks + worker globals
- **This plan** (hybrid): Sequential BFS until threshold, then parallel DFS from each node

Do not mix these approaches. Choose one based on your tree characteristics.

---

## Context & Problem Statement

File: `src/discovery_bu_multidim.py`
Function: `domain_unified_discovery_smarter_parallel`

### The Core Problem
For **deep trees** with **limited workers** (e.g., 8-16), the layer-based parallel BFS approach has limitations:

1. **Task explosion**: A wide layer with 1000 nodes creates 1000 tasks (even with batching: ~100 tasks)
2. **Synchronization overhead**: Each level requires a synchronization barrier
3. **Underutilized parallelism**: Many tasks are ready but workers are limited
4. **Memory pressure**: Large Dask graph for wide trees

### Why Hybrid BFS-DFS is Better for This Case

| Tree Shape | Layer-Based | Hybrid BFS-DFS |
|------------|-------------|----------------|
| Shallow, wide | Good | Good |
| Deep, narrow | Poor (sync overhead) | **Excellent** |
| Deep, wide | Medium (task overhead) | **Excellent** |
| Very deep | Poor (many sync points) | **Excellent** |

**Hybrid approach wins when:**
- Tree depth >> number of workers
- You have limited workers (8-16 typical)
- Synchronization barriers are expensive
- You want minimal task overhead

---

## Approach Overview

### Phase 1: Sequential BFS (Until Threshold)
Process the tree using standard sequential BFS until we accumulate at least `n_workers` nodes in the queue. This handles the narrow top portion of the tree efficiently.

```
Level 0:    [root]              → Sequential (1 node)
Level 1:    [A, B, C]           → Sequential (3 nodes)
Level 2:    [D, E, F, G, H]     → Sequential (5 nodes)
Level 3:    [I, J, K, L, M, ...] → Now we have enough (≥ n_workers)
```

### Phase 2: Parallel DFS (From Threshold Level)
Once we have ≥ n_workers nodes in the BFS queue:

1. **Distribute nodes**: Assign each worker one node from the BFS queue as its starting point
2. **Worker behavior**: Each worker performs DFS from its starting node, exploring the entire subtree
3. **Work continuation**: When a worker finishes its DFS, it takes another node from the BFS queue
4. **Accumulate results**: Each worker maintains its own copies of `parent_dict`, `dict_iter`, `matching_dict`
5. **Termination**: Workers naturally stop when their DFS stack is empty AND the BFS queue is empty
6. **Merge**: At the end, merge all worker results

### Visual Example (n_workers = 3)

```
BFS Phase (sequential):
  root
   ↓
  [A, B, C, D, E]  ← BFS queue when we hit threshold (5 ≥ 3)

Parallel DFS Phase:
  Worker 1: A → A.1 → A.1.a → A.1.a.i → ... (DFS from A)
  Worker 2: B → B.1 → B.1.b → B.1.b.ii → ... (DFS from B)
  Worker 3: C → C.1 → C.1.c → ... (DFS from C)
  
  Worker 1 finishes subtree A:
    → Takes D from BFS queue
    → DFS from D: D → D.1 → D.1.d → ...
  
  Worker 2 finishes subtree B:
    → Takes E from BFS queue
    → DFS from E: E → E.1 → E.1.e → ...
  
  All workers eventually finish when BFS queue is empty and all DFS stacks are empty
```

---

## Detailed Implementation

### 1. Initialization (Same as Current Code)

```python
def domain_unified_discovery_smarter_parallel(sample, supp, max_query_length, 
                                              only_types=False, 
                                              find_descriptive_only=True, 
                                              all_patternset=None, 
                                              n_workers=None):
    # ... existing initialization ...
    # Build patternset, alphabet, parent_dict, etc.
    
    n_workers = n_workers or mp.cpu_count()
```

### 2. Sequential BFS Phase

```python
    # Initialize BFS queue
    bfs_queue = deque()
    
    # Start with children of root
    current_level = children  # From existing initialization
    
    # Process levels sequentially until we have enough nodes
    while len(bfs_queue) < n_workers and current_level:
        next_level = []
        
        for q in current_level:
            q.set_query_matchtest('smarter')
            q_dict_iter_local = dict(dict_iter) if dict_iter else {}
            
            matched = q.match_sample(
                sample=sample, supp=supp, dict_iter=q_dict_iter_local,
                patternset=all_patternset_local if all_patternset_local else patternset,
                parent_dict=parent_dict
            )
            
            if matched:
                matching_dict[q._query_string] = q
                children_list = _next_queries_multidim(q, alphabet, max_query_length, patternset)
                
                for child in children_list:
                    parent_dict[child._query_string] = q
                
                next_level.extend(children_list)
                
                # Add to BFS queue for parallel phase
                bfs_queue.extend(children_list)
            else:
                non_matching_dict[q._query_string] = q
        
        current_level = next_level
        querycount += len(current_level)
    
    # If tree is small (never reached n_workers nodes), return sequential result
    if not bfs_queue:
        return _finalize_results_sequential(...)
```

### 3. Setup Distributed Environment

```python
    with LocalCluster(n_workers=n_workers, threads_per_worker=1,
                      memory_limit='4GB', silence_logs=logging.ERROR) as cluster:
        client = Client(cluster)
        
        try:
            # Set immutable globals on workers (once)
            client.run(
                _set_worker_globals,
                sample, supp, alphabet, max_query_length, patternset
            )
            
            # Create distributed queue for BFS nodes
            distributed_bfs_queue = Queue()
            
            # Add all BFS queue nodes to distributed queue
            for node in bfs_queue:
                distributed_bfs_queue.put(node)
            
            # Capture current state at BFS cutoff point
            initial_parent_dict = dict(parent_dict)
            initial_dict_iter = dict(dict_iter)
            initial_matching_dict = dict(matching_dict)
            initial_non_matching_dict = dict(non_matching_dict)
```

### 4. Worker Function (The Core)

Each worker:
- Takes nodes from the distributed BFS queue
- Performs DFS from each node
- Accumulates results in local state
- Returns all accumulated results at the end

```python
            @delayed
            def worker():
                # === Worker's persistent local state ===
                local_parent_dict = dict(_parent_dict)
                local_dict_iter = dict(_dict_iter)
                local_matching_dict = dict(_matching_dict)
                local_non_matching_dict = dict(_non_matching_dict)
                local_results = []  # For query tree updates
                
                # === Worker's DFS stack ===
                stack = []
                
                while True:
                    # If stack is empty, try to get a new starting node
                    if not stack:
                        try:
                            node = _distributed_bfs_queue.get_nowait()
                            stack.append(node)
                        except QueueEmpty:
                            # No more work in BFS queue and DFS stack is empty
                            break
                    
                    # Process from stack (DFS)
                    query = stack.pop()
                    querystring = query._query_string
                    
                    # Process this query
                    query.set_query_matchtest('smarter')
                    q_dict_iter_local = dict(local_dict_iter) if local_dict_iter else {}
                    
                    matched = query.match_sample(
                        sample=_sample,
                        supp=_supp,
                        dict_iter=q_dict_iter_local,
                        patternset=_patternset,
                        parent_dict=local_parent_dict
                    )
                    
                    # Update local state
                    local_dict_iter.update(q_dict_iter_local)
                    
                    if matched:
                        local_matching_dict[querystring] = query
                        
                        # Generate children
                        children_list = _next_queries_multidim(
                            query, _alphabet, _max_query_length, _patternset
                        )
                        
                        # Update parent dict for children
                        for child in children_list:
                            local_parent_dict[child._query_string] = query
                        
                        # Add children to stack (DFS: LIFO)
                        stack.extend(children_list)
                        
                        # Record for query tree
                        local_results.append({
                            'querystring': querystring,
                            'query': query,
                            'matched': True,
                            'matched_traces': query._query_matched_traces
                        })
                    else:
                        local_non_matching_dict[querystring] = query
                        local_results.append({
                            'querystring': querystring,
                            'query': query,
                            'matched': False,
                            'matched_traces': None
                        })
                
                # Return all accumulated state
                return {
                    'parent_dict': local_parent_dict,
                    'dict_iter': local_dict_iter,
                    'matching_dict': local_matching_dict,
                    'non_matching_dict': local_non_matching_dict,
                    'results': local_results
                }
```

### 5. Launch Workers and Collect Results

```python
            # Launch exactly n_workers tasks
            tasks = [worker() for _ in range(n_workers)]
            worker_results = compute(*tasks)
            
            # Merge all worker results
            for result in worker_results:
                parent_dict.update(result['parent_dict'])
                dict_iter.update(result['dict_iter'])
                matching_dict.update(result['matching_dict'])
                non_matching_dict.update(result['non_matching_dict'])
                
                # Process results for query tree
                for r in result['results']:
                    querystring = r['querystring']
                    query = r['query']
                    matched = r['matched']
                    
                    dictionary[querystring] = matched
                    querycount += 1
                    
                    if matched:
                        non_descriptive.add(parent_dict[querystring]._query_string)
                        
                        parent_qs = parent_dict[querystring]._query_string
                        parentstring_for_tree = '' if parent_qs == gen_event else parent_qs
                        
                        parent_vertex = query_tree.find_vertex(parentstring_for_tree)
                        if not query_tree.find_vertex(querystring):
                            vertex = query_tree.insert_query_string(
                                parent_vertex, querystring, query=query,
                                search_for_parents=False
                            )
                            vertex.matched_traces = r['matched_traces']
            
            client.close()
```

### 6. Final Processing (Same as Current Code)

```python
        # Final processing (same as original)
        result_dict = {}
        if find_descriptive_only:
            queryset, query_tree = ht_descriptive_queries(query_tree, set(matching_dict.keys()))
            result_dict['queryset'] = queryset - {gen_event}
        else:
            result_dict['queryset'] = set(matching_dict.keys()) - {gen_event} - {''}

        result_dict['querycount'] = querycount
        result_dict['parent_dict'] = parent_dict
        result_dict['matching_dict'] = matching_dict
        result_dict['dict_iter'] = dict_iter
        result_dict['query_tree'] = query_tree
        result_dict['non_matching_dict'] = non_matching_dict
        result_dict['patternset'] = patternset

        return result_dict
```

### 7. Helper Functions

```python
def _set_worker_globals(sample, supp, alphabet, max_query_length, patternset):
    """Set read-only globals on each worker."""
    globals()['_sample'] = sample
    globals()['_supp'] = supp
    globals()['_alphabet'] = alphabet
    globals()['_max_query_length'] = max_query_length
    globals()['_patternset'] = patternset
```

---

## Data Flow & State Management

### State Classification

| State | Scope | Mutability | Management |
|-------|-------|------------|------------|
| `sample` | Worker | Immutable | Worker global (once) |
| `supp` | Worker | Immutable | Worker global (once) |
| `alphabet` | Worker | Immutable | Worker global (once) |
| `max_query_length` | Worker | Immutable | Worker global (once) |
| `patternset` | Worker | Immutable | Worker global (once) |
| `parent_dict` | Worker | Mutable | Local copy, accumulated, merged at end |
| `dict_iter` | Worker | Mutable | Local copy, accumulated, merged at end |
| `matching_dict` | Worker | Mutable | Local copy, accumulated, merged at end |
| `non_matching_dict` | Worker | Mutable | Local copy, accumulated, merged at end |
| BFS queue | Shared | Mutable | Distributed Queue |
| DFS stack | Worker | Mutable | Local list |

### Key Insight: Disjoint Subtrees

- All starting nodes in the BFS queue are **siblings** (same BFS level)
- Their subtrees are **disjoint** (no overlapping nodes)
- Therefore, workers can safely accumulate state independently
- Merging at the end is a simple dictionary update (no conflicts)

### Correctness Guarantees

1. **Parent availability**: BFS phase ensures all parents of nodes in the distributed queue have been processed
2. **No missed nodes**: Every node is either:
   - Processed in sequential BFS phase (before threshold)
   - Processed by a worker's DFS (after threshold)
3. **No duplicate processing**: Each node appears in exactly one place (BFS queue or DFS stack)
4. **State consistency**: Each worker has all necessary parent information in its `parent_dict`

---

## Performance Analysis

### Task Count

| Phase | Tasks | Notes |
|-------|-------|-------|
| Sequential BFS | 1 | Single-threaded |
| Parallel DFS | **n_workers** | Exactly one per worker |
| **Total** | **n_workers + 1** | Minimal overhead |

### Comparison with Other Approaches

| Metric | Current (1 task/query) | Batching (100 tasks) | Hybrid BFS-DFS |
|--------|------------------------|---------------------|----------------|
| Task count | O(tree_width) | O(max_tasks) | **O(n_workers)** |
| Synchronization barriers | O(tree_depth) | O(tree_depth) | **O(1)** |
| Data serialization | O(tree_width × large_objects) | O(max_tasks × large_objects) | **O(n_workers × large_objects)** |
| Worker idle time | High (barriers) | Medium | **Low** |
| Memory per worker | Low | Medium | Medium |
| Implementation complexity | Low | Medium | **Medium-High** |

### When Hybrid BFS-DFS Wins

**Use this approach when:**
1. Tree depth >> n_workers (e.g., depth=50, workers=8)
2. Tree has wide layers (many nodes per level)
3. Synchronization overhead is significant
4. You want minimal task creation overhead

**Avoid this approach when:**
1. Tree is very shallow (fewer levels than n_workers)
2. Tree is very narrow (fewer nodes than n_workers at all levels)
3. Load balancing is critical and subtrees vary greatly in size

---

## Edge Cases & Handling

### 1. Tree Smaller Than n_workers

If the entire tree has fewer nodes than n_workers:
- Sequential BFS processes the whole tree
- `bfs_queue` remains empty
- No parallel phase is launched
- Function returns sequential result

**Implementation:**
```python
if not bfs_queue:
    return _finalize_results_sequential(...)
```

### 2. Uneven Subtree Sizes (Load Imbalance)

If some subtrees are much larger than others, workers may finish at different times.

**Mitigation strategies:**
- **Do nothing**: Workers naturally pick up new BFS nodes when they finish
- **Work stealing** (optional enhancement): Workers can steal from each other's DFS stacks
- **Chunking**: Assign multiple nodes to each worker initially

**Current approach**: Simple — workers take one node at a time from the shared BFS queue. This provides some natural load balancing.

### 3. Empty BFS Queue Mid-DFS

A worker might be in the middle of a DFS when the BFS queue empties. This is fine:
- The worker continues processing its DFS stack
- When the stack empties, the worker checks the BFS queue again
- If BFS queue is empty, worker terminates

### 4. Query Tree Construction

Query tree updates happen during result processing (not during DFS). This is intentional:
- Avoids complex distributed tree merging
- All updates happen on the client side
- No risk of tree corruption

---

## Implementation Checklist

- [ ] Modify `domain_unified_discovery_smarter_parallel` to add sequential BFS phase
- [ ] Create distributed queue for BFS nodes
- [ ] Implement worker function with local DFS
- [ ] Add worker global setup via `client.run()`
- [ ] Implement result merging from all workers
- [ ] Handle edge case: tree smaller than n_workers
- [ ] Handle edge case: empty BFS queue
- [ ] Ensure query tree is built correctly from merged results
- [ ] Add parameter to select between strategies (`parallel_strategy='batch'` vs `'hybrid'`)
- [ ] Test with various tree shapes:
  - [ ] Shallow, wide
  - [ ] Deep, narrow
  - [ ] Deep, wide
  - [ ] Very deep
- [ ] Benchmark against current implementation and batching approach

---

## Potential Enhancements

### 1. Work Stealing (Optional)

For better load balancing when subtrees have very different sizes:

```python
@delayed
def worker():
    local_state = {...}
    stack = []
    
    while True:
        if not stack:
            # First try to get from shared queue
            try:
                node = _distributed_bfs_queue.get_nowait()
                stack.append(node)
            except QueueEmpty:
                # Try to steal from other workers
                stolen = _try_steal_from_others()
                if stolen:
                    stack.append(stolen)
                else:
                    break
        
        # Process from stack...
```

**Complexity**: Adds significant complexity. Only implement if load imbalance is a real problem.

### 2. Initial Chunking

Assign multiple nodes to each worker initially to reduce queue contention:

```python
# Instead of putting all nodes in shared queue:
for i, node in enumerate(bfs_queue):
    worker_id = i % n_workers
    worker_queues[worker_id].append(node)

# Each worker starts with its chunk
@delayed
def worker(initial_nodes):
    stack = list(initial_nodes)
    # ... rest of DFS logic ...
    # When stack empty, get from shared queue
```

**Benefit**: Reduces contention on the shared queue.

### 3. Periodic Result Flushing

For very deep trees, workers might accumulate large local state. Periodically flush to client:

```python
@delayed
def worker():
    local_state = {...}
    stack = []
    results_since_flush = 0
    
    while True:
        if not stack:
            try:
                node = _distributed_bfs_queue.get_nowait()
                stack.append(node)
            except QueueEmpty:
                break
        
        # Process query...
        results_since_flush += 1
        
        # Periodically return intermediate results
        if results_since_flush >= 100:
            # Return partial results and get new task
            intermediate = {
                'parent_dict': dict(local_state['parent_dict']),
                'dict_iter': dict(local_state['dict_iter']),
                'matching_dict': dict(local_state['matching_dict']),
                'non_matching_dict': dict(local_state['non_matching_dict']),
                'results': local_state['results'],
                'continue': True  # Signal to launch new task
            }
            local_state['results'] = []
            results_since_flush = 0
            return intermediate
    
    # Final return
    return {..., 'continue': False}
```

**Complexity**: Adds significant complexity. Only needed for extremely deep trees.

---

## Testing Strategy

### Test Cases

1. **Tiny tree** (< n_workers nodes)
   - Verify sequential BFS handles everything
   - No parallel phase launched

2. **Exact threshold** (exactly n_workers nodes at a level)
   - Verify all workers get one node
   - No nodes left in BFS queue

3. **Just over threshold** (n_workers + 1 nodes)
   - Verify one worker gets 2 nodes, others get 1
   - Load balancing works

4. **Deep, narrow tree**
   - Verify sequential BFS goes deep enough
   - Parallel DFS kicks in at right level

5. **Deep, wide tree**
   - Verify good parallelism
   - No missed nodes

6. **Uneven subtrees**
   - Verify all nodes are processed
   - Verify results are correct (no missing queries)

### Verification Checks

After each test, verify:
- [ ] Same queryset as sequential implementation
- [ ] Same matching_dict
- [ ] Same parent_dict structure
- [ ] Same query tree
- [ ] No duplicate queries
- [ ] No missing queries

---

## Parameter Tuning

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `n_workers` | CPU count | Default from multiprocessing |
| `n_workers` | 4-16 | Typical range for this algorithm |
| Queue implementation | Dask `Queue` | Built-in distributed queue |

---

## Migration Path

1. **Implement hybrid approach** as a new code path
2. **Add strategy parameter**: `parallel_strategy='batch'` (default) or `'hybrid'`
3. **Benchmark both** on representative workloads
4. **Choose default** based on typical tree shapes
5. **Document** when to use each strategy

---

## Summary

### Why This Approach

- **Minimal overhead**: Exactly n_workers tasks
- **Natural for deep trees**: No level synchronization barriers
- **Good load balancing**: Workers pick up new work when idle
- **Correct by design**: Disjoint subtrees, independent state

### Tradeoffs

| Aspect | Batching | Hybrid BFS-DFS |
|--------|----------|----------------|
| Task overhead | Medium | **Minimal** |
| Synchronization | Per level | **None** |
| Load balancing | Good | Good |
| Implementation | Simple | **Medium** |
| Debugging | Easy | Medium |
| Best for | Wide trees | **Deep trees** |

### Recommendation

- **Default to batching** for general use (simpler, good for most cases)
- **Use hybrid** when you have deep trees and want maximum efficiency
- **Benchmark both** on your specific workloads

---

## Next Steps

1. Implement the hybrid approach as described
2. Test thoroughly with various tree shapes
3. Benchmark against batching approach
4. Decide on default strategy
5. Optionally add work stealing for better load balancing

Status: Ready for implementation
