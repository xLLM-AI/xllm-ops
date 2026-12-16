# Triton operators

Each subdirectory is one Python/Triton operator:

```
<op>/
  solution.py   prepare / prepared.run / run
  DESIGN.md     interface, algorithm, validation, stream and lifetime, memory
  README.md     dependencies and how to run the tests
  tests/        pytest coverage on the target device
```

These operators are imported from Python and are not part of the Ascend C / aclnn
build: `op_add_subdirectory` in `cmake/func.cmake` only picks directories that
contain `op_host/CMakeLists.txt`, so nothing here is compiled into the operator
package and `build.sh` is unchanged. Keep aclnn operators in their own directory
under `xllm_ops/` as before.

Run the tests with the operator directory on `PYTHONPATH`:

```bash
cd xllm_ops/triton/<op> && PYTHONPATH=. python -m pytest tests -q
```
