# Plan: Optimizing Parallel Query Discovery in DISCES

## Context
File: `src/discovery_bu_multidim.py`
Function: `domain_unified_discovery_smarter_parallel`

### Problem Statement
The current parallel implementation creates **one Dask task per query** at each tree level. For large trees (1000+ queries per level), this causes:
1. **Graph explosion**: Dask graph size = tree width, leading to memory issues and scheduling overhead
2. **Data duplication**: Large objects (`sample`, `patternset`, `parent_dict`, `dict_iter`) are serialized and sent with **every single task**
3. **Performance bottleneck**: Serialization overhead dominates computation time for wide trees

### Current Implementation Issues
```python
# Current code - PROBLEMATIC
@delayed
def process_query_parallel(q, q_parent_dict, q_dict_iter, q_patternset, q_all_patternset_local):
    # These large objects are copied into EVERY task
    matched = q.match_sample(sample=sample, supp=supp, dict_iter=q_dict_iter, ...)

tasks = []
for q in current_level:  # Could be 1000+ queries
    task = process_query_parallel(q, parent_dict, dict_iter, patternset, all_patternset_local)
    tasks.append(task)  # Each task carries copies of large objects
results = compute(*tasks)
```

For a tree with 1000 queries at a level:
- `parent_dict`: serialized 1000 times
- `patternset`: serialized 1000 times  
- `dict_iter`: serialized 1000 times
- Dask graph: 1000 nodes

## Finalized Solution: Batching + Worker Globals

### Core Strategy
**Two complementary optimizations:**

1. **Task Batching**: Limit total tasks to `max_tasks` (default: 100) and dynamically compute batch size
2. **Worker Globals**: Distribute large, read-mostly objects to workers once via `client.run()`

### Implementation Architecture

#### Phase 1: Immutable Data Distribution (Once at Startup)
```python
with LocalCluster(...) as cluster:
    client = Client(cluster)
    
    # Distribute truly immutable data ONCE
    client.run(
        _set_immutable_globals,
        sample, supp, alphabet, max_query_length, patternset
    )

def _set_immutable_globals(sample, supp, alphabet, max_query_length, patternset):
    globals()['_sample'] = sample
    globals()['_supp'] = supp
    globals()['_alphabet'] = alphabet
    globals()['_max_query_length'] = max_query_length
    globals()['_patternset'] = patternset
```

#### Phase 2: Mutable State Update (Per Level)
```python
while current_level:
    # Update mutable state on all workers for this level
    client.run(
        _update_worker_globals,
        parent_dict, dict_iter, all_patternset_local
    )
    
    def _update_worker_globals(parent_dict, dict_iter, all_patternset_local):
        globals()['_parent_dict'] = parent_dict
        globals()['_dict_iter'] = dict_iter
        globals()['_all_patternset_local'] = all_patternset_local
```

#### Phase 3: Batched Task Execution
```python
    num_queries = len(current_level)
    batch_size = max(1, ceil(num_queries / MAX_TASKS))  # e.g., MAX_TASKS=100
    batches = [current_level[i:i+batch_size] for i in range(0, num_queries, batch_size)]

    @delayed
    def process_batch(batch):
        results = []
        for q in batch:
            q.set_query_matchtest('smarter')
            q_dict_iter_local = dict(_dict_iter) if _dict_iter else {}  # Copy from worker global
            
            matched = q.match_sample(
                sample=_sample,           # from worker global
                supp=_supp,               # from worker global
                dict_iter=q_dict_iter_local,
                patternset=_all_patternset_local if _all_patternset_local else _patternset,
                parent_dict=_parent_dict   # from worker global
            )
            
            children_list = []
            if matched:
                children_list = _next_queries_multidim(
                    q, _alphabet, _max_query_length, _patternset
                )
            
            results.append({...})
        return results
    
    tasks = [process_batch(batch) for batch in batches]
    results = compute(*tasks)
```

### Data Classification & Distribution Strategy

| Data | Size | Mutability | Distribution Strategy |
|------|------|------------|---------------------|
| `sample` | Large | Immutable | Worker global (once) |
| `supp` | Small | Immutable | Worker global (once) |
| `alphabet` | Medium | Immutable | Worker global (once) |
| `max_query_length` | Small | Immutable | Worker global (once) |
| `patternset` | Large | Immutable | Worker global (once) |
| `parent_dict` | Large | Mutable (per level) | Worker global (per level) |
| `dict_iter` | Large | Mutable (per query) | Worker global + local copy |
| `all_patternset_local` | Large | Mutable (per level) | Worker global (per level) |
| `current_level` queries | Medium | Mutable (per level) | Batch argument |

### Performance Impact Analysis

**Before Optimization:**
- Task count: O(tree_width) = potentially thousands
- Serializations per level: O(tree_width * num_large_objects)
- For 1000 queries, 5 large objects: ~5000 serializations

**After Optimization:**
- Task count: O(MAX_TASKS) = 100 (capped)
- Serializations for immutable objects: O(1) (once total)
- Serializations for mutable objects: O(num_levels) (once per level)
- For 1000 queries across 20 levels: ~21 serializations of large objects

**Improvement: ~100-1000x reduction in serialization overhead**

### Edge Cases & Mitigations

1. **Pickling large objects**
   - `client.run()` must pickle its arguments
   - Solution: Use `cloudpickle` (Dask default), ensure custom classes have efficient `__reduce__`

2. **`dict_iter` merging**
   - Each query mutates its local copy
   - Solution: Merge updates back on client side (already in your code)

3. **Small levels**
   - For levels with few queries, `client.run()` overhead might not be worth it
   - Solution: Skip worker globals for levels with <10 queries

4. **Worker state isolation**
   - Each worker has independent globals
   - Queries in same batch run sequentially on same worker
   - Different batches can parallelize across workers
   - No conflicts because `dict_iter` copies are per-query

### Parameters & Tuning

| Parameter | Recommended Value | Notes |
|-----------|------------------|-------|
| `max_tasks` | 100 | Primary control for task count |
| `max_tasks` | `n_workers * 2` | Alternative: 2 batches per worker |
| `max_tasks` | `n_workers * 5` | More aggressive batching for wider trees |

### Implementation Checklist

- [ ] Add `max_tasks` parameter to `domain_unified_discovery_smarter_parallel`
- [ ] Create helper functions `_set_immutable_globals` and `_update_worker_globals`
- [ ] Modify the parallel loop to:
  - Set immutable globals once at startup
  - Update mutable globals per level
  - Batch queries and process in chunks
- [ ] Handle edge cases (small levels, pickling)
- [ ] Test with various tree shapes (narrow, medium, wide)
- [ ] Benchmark against current implementation

### Open Questions for Alternative Approaches

1. **Pure scattering approach**: Could we use `client.scatter()` for the large objects and pass keys to tasks?
   - Scatter returns futures, which can be passed to tasks
   - But: scattered data is tied to the client session, less flexible

2. **Dask delayed with shared arguments**: Is there a way to mark certain arguments as "shared" so Dask optimizes their distribution?
   - Not directly supported in current Dask API

3. **Alternative: Use a shared memory store** (Redis, etc.) for the large objects
   - Overkill for this use case
   - Adds external dependency

4. **Alternative: Make the algorithm itself more memory-efficient**
   - Could `patternset` be computed lazily?
   - Could `dict_iter` be structured differently?
   - Worth investigating but separate from parallelization optimization

---

## Next Steps

1. **Implement the finalized solution** (batching + worker globals)
2. **Test and benchmark** against current implementation
3. **Explore alternative approaches** as requested by user

Status: Ready for implementation or alternative discussion
