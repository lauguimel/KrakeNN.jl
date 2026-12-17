# Compute a channel flow with stress memory

```@raw html
<figure class="kraken-result-figure">
  <img src="../users/benchmarks/ve-constitutive-models-poiseuille.png" alt="Velocity and polymer-deformation profiles for viscoelastic constitutive models in a channel"/>
  <figcaption>The channel calculation couples fluid motion to stress carried by deformed polymers.</figcaption>
</figure>
```

Status: **in development** · Team demonstration.

A viscoelastic fluid retains stress from earlier deformation. Finite volumes transport polymer deformation over cells, coupled to lattice Boltzmann for the fluid motion in this channel. A constitutive model relates that deformation to the additional stress. The channel result should not be read as a coupled extension-flow result: the separate cross-slot comparison imposes the velocity.

[Example](../users/benchmarks/ve-constitutive-models.md#Reproduce) · [Validation](../users/benchmarks/ve-constitutive-models.md#In-a-channel-flow-Poiseuille) · [Reference](../api/physics-viscoelastic.md)

Next: [Reproduce the channel](../users/benchmarks/ve-constitutive-models.md#Reproduce) to find its complete driver, or [Results](index.md) to choose another result.
