# Validation: gradients

How the gradients KrakeNN returns are checked: each one is compared with finite
differences of the converged flow, or with an independent derivative of the same
discrete equations. How to compute them is in the examples
[Gradient of a viscosity law](../../examples/viscosity_law_gradient.md) and
[Drag and heat-transfer sensitivity to a shape](../../examples/shape_sensitivity.md).

## Lattice Boltzmann

| Case | Gradient | Reference | Page |
|---|---|---|---|
| Obstacle channel, Carreau–Yasuda law | misfit w.r.t. law parameters | finite differences | [law gradient](gnf-adjoint-gradient.md) |
| Confined cylinder; heated cavity | drag w.r.t. radius; Nusselt w.r.t. wall | finite differences | [shape](ad-shape-sensitivity.md) |
| Oldroyd-B cylinder | polymer drag w.r.t. radius | finite differences | [shape, viscoelastic](ad-shape-sensitivity-viscoelastic.md) |

## Finite volumes: tests

The forward checks of the same solver are on the [finite-volume page](fv.md).

::: details Adjoint of the Newton solver (13 files)

| Test | What it checks |
|---|---|
| [`incns_fv_adjoint`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint.jl) | adjoint against finite differences and tangent |
| [`incns_fv_adjoint_gpu`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_adjoint_gpu.jl) | GPU adjoint equals CPU |
| [`incns_fv_law_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_law_test.jl) | law-parameter gradient against duals and differences |
| [`incns_fv_law_contraction_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_law_contraction_test.jl) | full gradients against central differences |
| [`incns_fv_densenet_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_densenet_test.jl) | network weight gradients against differences |
| [`incns_fv_thermal_adjoint_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_thermal_adjoint_test.jl) | thermal law gradient against duals and differences |
| [`incns_fv3d_adjoint_test`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv3d_adjoint_test.jl) | 3D PIV misfit gradient against differences |
| [`plane_piv_3d`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/plane_piv_3d.jl) | PIV-plane operator: exactness, adjoint, gradient |
| [`incns_fv_immersed_m3_adjoint`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_m3_adjoint.jl) | force and torque derivatives w.r.t. shape |
| [`incns_fv_immersed_shape`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_shape.jl) | shape derivatives against finite differences |
| [`incns_fv_immersed_walls_derivatives`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_immersed_walls_derivatives.jl) | wall Jacobian; law gradient with energy |
| [`incns_fv_slip_derivatives`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/analytical/incns_fv_slip_derivatives.jl) | slip-parameter gradient |
| [`fv_die_shape_gradcheck`](https://github.com/lauguimel/KrakeNN.jl/blob/dev/platform/test/fv_die_shape_gradcheck.jl) | pressure drop and velocity profile derivatives against central differences for a 2D die |

:::

::: details How this is tested

A gradient check perturbs one parameter by a small step, solves the flow again to
convergence and compares the change of the objective with the computed gradient
(central finite differences). The finite-volume tests also compare with forward-mode
dual numbers on the same discrete equations, which must agree to round-off. The
lattice Boltzmann pages give the tolerance used for each case. GPU files compare the GPU
gradient with the CPU one and run only when a CUDA GPU is present.

:::
