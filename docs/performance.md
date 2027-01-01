# Performance

What dominates the cost, how to spread it over cores, and how to keep memory bounded. Times marked
"144 cores" were measured on a node with two 72-core NVIDIA Grace CPUs.

## What costs what

| calculation | cost grows as | notes |
|---|---|---|
| `FisherForecast` | number of channels squared, times bins | seconds, most of it compiling on the first call |
| `MultiPatchFisher` | the same, times the number of patches | |
| `iterate_delensing`, `delens_residual_bb` | about `l_max_qe³` | seconds to an hour |
| cleaning simulated maps | simulations × bands × needlet bands × `nside³` | dominated by harmonic transforms |
| masked Wiener filter | the same transforms × iterations | dominates cut-sky forecasts unless `wiener_solver="dense"` |

Functions of `augr.optimize` are faster still inside `jax.jit`: wrap the loss once and reuse it.

## Parallelism

| workload | use | controlled by |
|---|---|---|
| σ(r) over a grid of designs | `augr.sweep` (`jax.vmap`) | |
| Python functions, external programs | `augr.parallel.process_pool`, `parallel_map` | `n_workers` |
| full-sky delensing, `backend="numpy"` | its own process pool | `AUGR_DELENS_WORKERS` (default: all cores) |
| full-sky delensing, `backend="jax"` | slices of the L grid, one per JAX device | `JAX_NUM_CPU_DEVICES`; off with `AUGR_DELENS_NO_SHARD=1` |
| simulations in `mc_cutsky_cov_traced` | slices of the ensemble, one per JAX device | GPUs, or `JAX_NUM_CPU_DEVICES`; off with `AUGR_SIM_NO_SHARD=1` |
| simulations in `mc_cutsky_bandpowers` | a process pool | `workers` |

- `JAX_NUM_CPU_DEVICES=N` must be set before Python starts. It splits one CPU into `N` devices that share the
  same threads.
- Nested levels multiply. `process_pool` pins linear algebra to one thread per worker and sets
  `AUGR_DELENS_WORKERS` and `JHT_NATIVE_THREADS` so that the product stays at the number of cores. `JAX_NUM_CPU_DEVICES` is left to
  you.
- Workers are started with `spawn`, so the function must be defined at module level, and a script needs an
  `if __name__ == "__main__":` guard.
- `parallel_imap_unordered` returns results as they finish, for saving partial work. Give it a
  `result_timeout`: a worker killed for lack of memory otherwise leaves the pool waiting forever.
  `maxtasksperchild` restarts workers whose memory grows.

## Delensing

Gradient of the full-sky residual in the noise, `backend="jax"`, 144 cores:

| `l_max_qe` | devices | time | memory |
|---|---|---|---|
| 1500 | 1 | 14.1 s | |
| 1500 | 4 | 4.1 s | |
| 3000 | 1 | 52.1 s | 8.0 GB |
| 3000 | 4 | 16.9 s | 25.3 GB |
| 3000 | 16 | 14.8 s | 93.8 GB |

Four devices are a good choice there; use fewer on a smaller machine. At `l_max_qe=1500` the flat-sky gradient
takes 175 s on the same node, because its integral over ℓ cannot be split.

`remat=True` (default) recomputes intermediate results in the backward pass, which roughly doubles the time of a
gradient and keeps its memory from growing as `l_max_qe²`: without it, tens of GB at `l_max_qe=1000`. It does
not change values. `l_batch > 1` was slower in every case measured.

## Simulated maps

- **Memory of a gradient** grows with the number of simulations unless `remat=True` (default).
- **`sim_batch`** cleans several simulations at once on each device. Leave it at 1 for the iterative Wiener
  filter, where a batch runs until its slowest member converges.
- **`needlet_batch`** of `nilc_cleaner` splits the needlet transforms to save memory. Use a divisor of
  (bands × needlet bands).
- **Static foregrounds** (`d1s1`, `d10s5`, ...) are stored once for the whole ensemble. Random ones are stored per
  simulation.
- **Dense Wiener solver**: `8 n²` bytes with `n ≈ 2 lmax²`, so 44 GB at `lmax=192` and 140 GB at 256. The
  factorization takes minutes, once per mask and noise map.

## Harmonic transforms

All transforms run on [jht](https://github.com/jrcheshire/jht), through its compiled kernels on a GPU, on Linux and on Apple
silicon Macs. `JHT_NATIVE_THREADS` limits the threads of the CPU kernels (default: all cores).

On an Apple M4 Max with 4 threads (nside 128, `lmax` 192, 8 bands) a NILC cleaning takes 0.08 s and its gradient 0.18 s.

For comparison, `AUGR_SHT_BACKEND=ducc` or `sht.sht_backend("ducc")` selects ducc0, on the CPU only, if you have installed it.
The two agree to about 1e-13. On that Mac jht takes 20% less time than ducc0 for a spin-2 transform at nside 256 and 30% more
at nside 512. A function that is already compiled keeps the library it was compiled with.

HEALPix transforms lose accuracy as `lmax` approaches `3 nside − 1`; `sht.band_limit(nside)` returns a
conservative `2 nside`. jht warns above `1.5 nside`.

To estimate the memory of a gradient, read `temp_size_in_bytes` of JAX's memory analysis; `peak_memory_in_bytes` misses most of it.

## Environment variables

| variable | default | effect |
|---|---|---|
| `AUGR_SHT_BACKEND` | `jht` | harmonic transform library; read at import |
| `AUGR_SHT_NTHREADS` | 0 (all cores) | threads of ducc0 |
| `JHT_NATIVE_THREADS` | all cores | threads of jht's compiled CPU kernels |
| `AUGR_DELENS_WORKERS` | all cores | processes of the numpy full-sky delensing; read at import |
| `AUGR_DELENS_NO_SHARD` | unset | `1`: do not split the delensing over JAX devices |
| `AUGR_SIM_NO_SHARD` | unset | `1`: do not split simulations over JAX devices |
| `JAX_NUM_CPU_DEVICES` | 1 | JAX's number of CPU devices |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` | library default | threads of linear algebra; batch systems often set them to 1 |
