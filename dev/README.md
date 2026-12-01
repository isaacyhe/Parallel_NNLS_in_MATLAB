# Development scripts

These scripts were used while developing and benchmarking the solvers. They are kept for the record. Normal use needs none of them: build, test and benchmark with the scripts in the repository root, as described in the main README.

Most of them will not run unchanged on another machine:

- Several use absolute paths from the development machine (`/home/matlab/...`) and write logs and caches to `/tmp`.
- `build_fast_omp.m`, `build_fp32_fast_omp.m`, `build_pgbb_*.m` and `build_si_all.m` build solver folders from an earlier numbering that are no longer in `src/`.
- `check_*.m`, `bench_real_data.m`, `run_test_psf.m` and `test_gpu_resident.m` read the files at the top level of `data/`.

To run one, start MATLAB in the repository root and call the script by name, so that relative paths still resolve from the root:

```matlab
addpath('dev');
run_test_psf
```

The shell driver is `dev/bench_131_driver.sh`.
