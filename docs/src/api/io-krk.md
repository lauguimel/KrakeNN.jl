# KRK I/O API

The KRK I/O API documents expression parsing, `.krk` setup loading and sanity checks, the generic simulation runner, and the Units-side bridge for parsing lattice-unit planning blocks.

```@autodocs
Modules = [KrakeNN]
Pages = [
    "io/expression.jl",
    "io/krk/parser.jl",
    "io/krk/directives.jl",
    "io/krk/diagnostics.jl",
    "io/krk/rheology.jl",
    "io/krk/setup_lbm.jl",
    "io/krk/units_bridge.jl",
    "simulation_runner.jl",
]
Order = [:constant, :type, :function]
```

```@autodocs
Modules = [KrakeNN.Units]
Pages = [
    "units/krk_binding.jl",
]
Order = [:constant, :type, :function]
```
