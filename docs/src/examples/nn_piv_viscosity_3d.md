# Viscosity law from PIV in a 3D duct

A fluid of unknown viscosity flows through a square duct past a small bar on the floor.
A camera records particle-image velocimetry (PIV) on three planes. A small neural
network takes the place of the viscosity law, and its weights are fitted until the
simulated flow matches the measured planes. The law is never written down: it is read
from the flow.

![A neural-network viscosity law fitted to PIV of a 3D duct flow](../assets/showcases/piv_fit_3d.gif)

Each frame is one iteration of the fit. Left: the PIV measurement. Right, top: the 3D
duct and the simulated plane. Right, bottom: the viscosity against shear rate (dashed:
the hidden law, cyan: the network) and the misfit to the measurement. The shaded band
is the range of shear rates present in the measured planes: the law is learned there,
and only there.

## The case

- Flow: steady, incompressible, in a periodic square duct driven by a uniform body
  force, with a rectangular bar on the floor. Solver: steady finite volumes (Newton),
  on GPU.
- Hidden law: a Carreau–Yasuda law, used only to make the synthetic measurement.
- Measurement: three PIV planes (one through the bar, one in its wake, one along the
  duct), averaged over windows of two cells, with Gaussian noise, plus the flow rate.
  Vectors whose window touches the bar are dropped, as a camera would lose them.
- Unknown: the weights of a small network that gives the viscosity as a function of
  the shear rate. The network is built so that the stress always increases with the
  shear rate.
- Start: a Newtonian law with twice the true low-shear viscosity.

## How the fit works

Each iteration solves the steady flow with the current network, compares it with the
PIV planes, and computes the gradient of the misfit with respect to every network weight
with one extra linear solve (the discrete adjoint). A quasi-Newton optimiser (BFGS)
then updates the weights. The general loop is described in
[How a fit works](../users/how-a-fit-works.md); the network itself in
[Networks as laws](../users/networks-as-laws.md).

The network enters the solver through the same slot as a classical law:

```julia
using KrakeNN

# A one-input network (H hidden units, L hidden layers) for ν(γ̇).
# `shift` and `s` centre and scale ln γ̇ on the shear rates of the flow.
law = LearnedViscosity(TinyMLP{1,H,L}(; shift = (shift,), scale = (s,));
                       nu_ref = ν_start * exp(shift), monotone = true, epsilon = 1e-3)
θ0 = law_init(law)                       # initial weights
visc = FVLawViscosity(law, copy(θ0))     # the law slot of the finite-volume solver
```

The full script, with the duct, the synthetic PIV and the optimiser, is
`docs/showcase/piv_fit/piv_fit_showcase.jl`; `render_piv_fit.jl` in the same folder
draws the frames. The case cannot be written as a `.krk` file: fits are driven from
Julia.

## What to keep in mind

- The measurement is synthetic and made with the same solver as the fit. It shows how
  the method works, not how it behaves on a real experiment.
- The law is constrained only over the shear rates the planes see. Outside the shaded
  band, the network is free and its curve means nothing.
