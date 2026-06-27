"""Utilities for parallel query discovery using Dask.

This module provides configuration and helper functions for parallelizing
query discovery algorithms using Dask and Dask Distributed.

All parallel execution should use the disces virtual environment:
    /Users/nilsu/Documents/disces/disces/
"""

import dask
from dask import delayed, compute
from dask.distributed import Client, LocalCluster
import multiprocessing as mp
import logging
import os


LOGGER = logging.getLogger(__name__)


class DaskConfig:
    """Configuration for Dask parallelization.
    
    All values can be overridden via environment variables:
    - DASK_WORKERS: Number of worker processes
    - DASK_THREADS_PER_WORKER: Threads per worker
    - DASK_MEMORY_LIMIT: Memory limit per worker (e.g., '4GB')
    - DASK_BATCH_SIZE: Default batch size for processing
    """
    DEFAULT_WORKERS = int(os.getenv('DASK_WORKERS', mp.cpu_count()))
    DEFAULT_THREADS_PER_WORKER = int(os.getenv('DASK_THREADS_PER_WORKER', '1'))
    DEFAULT_MEMORY_LIMIT = os.getenv('DASK_MEMORY_LIMIT', '4GB')
    DEFAULT_BATCH_SIZE = int(os.getenv('DASK_BATCH_SIZE', '100'))


def start_local_cluster(n_workers=None, threads_per_worker=None, 
                         memory_limit=None, silence_logs=True):
    """Start a local Dask cluster.
    
    Args:
        n_workers: Number of worker processes. Default: CPU count
        threads_per_worker: Threads per worker. Default: 1
        memory_limit: Memory limit per worker (e.g., '4GB'). Default: '4GB'
        silence_logs: Whether to silence Dask logs. Default: True
    
    Returns:
        Client: Connected Dask client
    
    Example:
        >>> from parallel_utils import start_local_cluster
        >>> client = start_local_cluster(n_workers=4, memory_limit='8GB')
        >>> # Use client for computations
        >>> client.close()
    """
    n_workers = n_workers or DaskConfig.DEFAULT_WORKERS
    threads_per_worker = threads_per_worker or DaskConfig.DEFAULT_THREADS_PER_WORKER
    memory_limit = memory_limit or DaskConfig.DEFAULT_MEMORY_LIMIT
    
    # Ensure at least 1 worker
    n_workers = max(1, n_workers)
    
    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=threads_per_worker,
        memory_limit=memory_limit,
        silence_logs=logging.ERROR if silence_logs else logging.INFO,
        dashboard_address=':8787'
    )
    client = Client(cluster)
    LOGGER.info(f"Dask cluster started with {n_workers} workers, "
                f"{threads_per_worker} threads/worker, "
                f"memory_limit={memory_limit}")
    return client


def get_client(n_workers=None, threads_per_worker=None, 
                memory_limit=None, silence_logs=True):
    """Get existing Dask client or start a new local one.
    
    This is the recommended way to get a Dask client. It will:
    1. Return an existing client if one is already running
    2. Start a new local cluster if no client exists
    
    Args:
        n_workers: Number of worker processes (if starting new cluster)
        threads_per_worker: Threads per worker (if starting new cluster)
        memory_limit: Memory limit per worker (if starting new cluster)
        silence_logs: Whether to silence Dask logs
    
    Returns:
        Client: Connected Dask client
    
    Example:
        >>> from parallel_utils import get_client
        >>> client = get_client()
        >>> # Use client
    """
    try:
        client = Client.current()
        LOGGER.debug("Using existing Dask client")
        return client
    except ValueError:
        LOGGER.debug("No existing Dask client found, starting new cluster")
        return start_local_cluster(
            n_workers=n_workers,
            threads_per_worker=threads_per_worker,
            memory_limit=memory_limit,
            silence_logs=silence_logs
        )


def close_client():
    """Close the current Dask client if one exists."""
    try:
        client = Client.current()
        client.close()
        LOGGER.info("Dask client closed")
    except ValueError:
        LOGGER.debug("No active Dask client to close")


class DaskContext:
    """Context manager for Dask client.
    
    Ensures proper cleanup of Dask resources.
    
    Example:
        >>> with DaskContext(n_workers=4) as client:
        ...     # Use client for computations
        ...     results = client.compute(tasks)
    """
    def __init__(self, n_workers=None, threads_per_worker=None,
                 memory_limit=None, silence_logs=True):
        self.n_workers = n_workers
        self.threads_per_worker = threads_per_worker
        self.memory_limit = memory_limit
        self.silence_logs = silence_logs
        self.client = None
        self.started_cluster = False
    
    def __enter__(self):
        try:
            self.client = Client.current()
            LOGGER.debug("Using existing Dask client")
        except ValueError:
            self.client = start_local_cluster(
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
                memory_limit=self.memory_limit,
                silence_logs=self.silence_logs
            )
            self.started_cluster = True
        return self.client
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.started_cluster and self.client is not None:
            self.client.close()
            LOGGER.info("Dask client closed")
        return False


def get_cpu_count():
    """Get the number of available CPU cores.
    
    Returns:
        int: Number of CPU cores
    """
    try:
        return mp.cpu_count()
    except NotImplementedError:
        return 1


def create_delayed_task(func, *args, **kwargs):
    """Create a delayed task for Dask.
    
    This is a convenience wrapper around dask.delayed that ensures
    proper serialization and error handling.
    
    Args:
        func: Function to delay
        *args: Positional arguments for the function
        **kwargs: Keyword arguments for the function
    
    Returns:
        Delayed: Dask delayed object
    
    Example:
        >>> @delayed
        ... def my_func(x):
        ...     return x * 2
        >>> 
        >>> task = create_delayed_task(my_func, 5)
        >>> result = task.compute()
    """
    return delayed(func)(*args, **kwargs)


def compute_with_progress(*args, **kwargs):
    """Compute Dask tasks with a progress bar.
    
    Args:
        *args: Dask collections or delayed objects to compute
        **kwargs: Additional arguments passed to dask.compute
    
    Returns:
        Results of the computation
    
    Example:
        >>> from dask import delayed
        >>> @delayed
        ... def my_func(x):
        ...     return x * 2
        >>> 
        >>> tasks = [my_func(i) for i in range(10)]
        >>> results = compute_with_progress(*tasks)
    """
    try:
        from dask.diagnostics import ProgressBar
        with ProgressBar():
            return compute(*args, **kwargs)
    except ImportError:
        LOGGER.warning("dask.diagnostics.ProgressBar not available, "
                      "computing without progress bar")
        return compute(*args, **kwargs)
