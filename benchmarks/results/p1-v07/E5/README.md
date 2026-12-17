# E5 — Supported ONNX imports and CPU FV demonstration

Status: ready.

Export every measured value/error for the two shipped 20-sample Float32-export
ONNX fixtures, plus CPU FV convergence, gradient norm and contraction-versus-
dual gradient error. The figure shows import errors and the FV gradient check.
The original test is included first, including unsupported-operation rejection
and independently encoded MatMul/Gemm graphs; its failures are preserved.

Dependency: ProtoBuf weak dependency loaded in the campaign environment.
No GPU or LBM import support is implied. The imported law runs in the same
12×12 CPU FV setup as the test. The entry point adds the missing measured
export using public functions; no original test is changed.
Sources: test/platform/onnx_law_test.jl:9–17 (fixture reader),
:43–55 (import calls and bound), :100–117 (FV solve/gradient).
No API or path is guessed. Float64 evaluation of Float32 fixtures is recorded.
Wall time: unknown in EVIDENCE.md.
Numerical and Julia parsing checks were not run.
