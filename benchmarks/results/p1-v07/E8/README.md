# E8 — GPU parity with explicit scope

Status: ready.

Include all four retained GPU test files with GPU required and CPU smoke modes
disabled. Export their numerical logger payloads: LBM forward/network gradient,
3D operator products, GMRES/K-step network gradients, FV contracted network
gradient and cavity gradient maps. The source tests retain their frozen bounds.
FV network terms and the transposed solve are separate checks. Float32 operator
products are recorded as informational, without a success bound.
The shared figure displays the worst Float64 error divided by its bound in
each check family; all configurations remain in CSV and zeros stay exact.

The existing transposed-solve assertion prints no measured residual. A new
12×12 direct-cuDSS cavity check repeats that public call sequence and exports
its actual residual; no pass is converted into a fake zero error.
Sources: test/analytical/nn_law_lbm_gpu.jl:49–73;
test/analytical/gnf3d_adjoint_gpu.jl:63–115;
test/analytical/nn_law_gpu.jl:55–82;
test/analytical/incns_fv_adjoint_gpu.jl:83–110.
The additional transpose setup uses the same nu field, Newton bounds, random
seed and residual definition as the latter at N=12 instead of N=64.

Dependency: CUDA/CUDSS and test dependencies; no missing export remains.
No API or path is guessed. The source NN test also executes its 12-size
Jacobian cost table; the source LBM test also executes its timing section.
Historical NN file durations: 4m55.8s and 58.7s (EVIDENCE.md, NN/NL);
combined row time unknown. A100/H100, full GPU recommended.
Numerical and Julia parsing checks were not run.
