# Checking the KUKA native backend

From the project root, use a Python environment with MuJoCo 3.8.1 and the test dependencies. Set `PYTHON` to the interpreter and `EIGEN_DIR` to the Eigen include directory if needed. The dependency root contains the VAMP, Nigh and pdqsort checkouts used by the KUKA VAMP build.

```bash
bash experiments/kuka_checks/check.sh "$DEPS" strict
bash experiments/kuka_checks/check.sh "$DEPS" sanitize
```

Both builds treat warnings as errors, including conversion and shadow warnings. The first build uses GCC by default. The second uses Clang because GCC rejects the placement of inline attributes in the MuJoCo 3.8.1 sanitizer header. AddressSanitizer and UndefinedBehaviorSanitizer instrument the KUKA C++ translation units. Leak detection is disabled for the Python process, which retains interpreter and extension state at exit. Neither build replaces the installed shared library.

The strict build links GNU allocation wrappers and exercises the real Python bindings. It checks ordinary and aligned scalar and array C++ allocation calls originating in these linked objects on a wide shelf scene. The first dense path must allocate, which also checks that the wrappers are active. Repeated paths, trajectory generation, obstruction scans, ranking, drawing and isolated sweep execution must have zero direct calls in the probe. Python, NumPy, MuJoCo internals, malloc, the RRT search tree, larger models and other workloads are outside this guarantee. Bytes measure cumulative requests.

The dense checker uses one owning handle per thread. Changing model geometry, joint definitions or collision filters invalidates cached bounds and pair membership. Every query refreshes the moving obstacles and attachment transform. Unsupported cases use the scalar collision path. The `KUKA_DENSE_REUSE=0` switch exercises a fresh workspace for each call. Compare to a frozen earlier build when measuring the full speedup.
