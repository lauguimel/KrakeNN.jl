# Compute drag on an imported sphere

```@raw html
<figure class="kraken-result-figure">
  <img src="../users/benchmarks/sphere-drag-3d.png" alt="Sphere drag under grid refinement, compared with a reference curve and a less confined case"/>
  <figcaption>KrakeNN computes the force on a sphere imported as a triangulated surface.</figcaption>
</figure>
```

Status: **in development** · Team demonstration.

Drag is the force exerted by the fluid on the sphere. The surface file represents the sphere by connected triangles. Lattice Boltzmann advances particle distributions on a spatial grid around that surface. Grid resolution and the distance to the surrounding boundaries both affect the comparison with an isolated sphere.

[Example](../users/tutorials/sphere-drag-3d.md) · [Validation](../users/benchmarks/sphere-drag-3d.md) · [Reference](../api/geometry.md)

Next: [Example](../users/tutorials/sphere-drag-3d.md) to follow the complete case, or [Results](index.md) to choose another result.
