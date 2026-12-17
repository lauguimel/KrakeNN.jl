# Compute a steady flow past a cylinder

```@raw html
<figure class="kraken-result-figure">
  <img src="../examples/cylinder_umag.png" alt="Speed in a channel around a circular cylinder, with a slower region downstream"/>
  <figcaption>KrakeNN computes the steady velocity field around a cylinder in a channel.</figcaption>
</figure>
```

Status: **stable** · Team demonstration.

A cylinder diverts the channel flow and leaves a slower region downstream. Lattice Boltzmann advances particle distributions on a grid to obtain the velocity field. Prescribed inflow and fixed walls define this forward calculation, which predicts a flow from known inputs. This picture shows a steady case rather than the oscillating wake used in other animations.

[Example](../examples/06_cylinder_2d.md) · [Validation](../users/benchmarks/cylinder-2d.md) · [Reference](../api/drivers.md)

Next: [Example](../examples/06_cylinder_2d.md) to follow the complete case, or [Results](index.md) to choose another result.
