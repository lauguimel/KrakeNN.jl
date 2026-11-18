# Validation

Each result KrakeNN computes is compared with something known: an exact solution, a
published benchmark, another solver, or finite differences for a gradient. The cases are
grouped by solver; each group page lists them in one table.

```@raw html
<div class="kraken-cards">
  <a class="kraken-card text" href="./lbm">
    <div class="kraken-card-body">
      <h3>Lattice Boltzmann</h3>
      <p>Time-dependent flows: exact solutions, published benchmarks, OpenFOAM and RheoTool comparisons.</p>
    </div>
  </a>
  <a class="kraken-card text" href="./fv">
    <div class="kraken-card-body">
      <h3>Finite volumes</h3>
      <p>Steady Newton solver: exact discrete solutions, manufactured solutions, energy, walls, slip, 3D.</p>
    </div>
  </a>
  <a class="kraken-card text" href="./gradients">
    <div class="kraken-card-body">
      <h3>Gradients</h3>
      <p>Adjoint and automatic-differentiation gradients compared with finite differences of the converged flow.</p>
    </div>
  </a>
  <a class="kraken-card text" href="./gpu-certification">
    <div class="kraken-card-body">
      <h3>Execution and performance</h3>
      <p>Throughput on CPU and GPU, and comparisons with other lattice Boltzmann codes.</p>
    </div>
  </a>
</div>
```

What works with what, with one test behind each claim: [Capabilities](../../capabilities.md).

::: details How this is tested

The test suite (`test/runtests.jl`) runs every check on CPU; GPU checks run only on a
machine with a CUDA GPU and are recorded on the case page. A table of pass or fail per
test, generated from the last full run, is not built yet.

:::
