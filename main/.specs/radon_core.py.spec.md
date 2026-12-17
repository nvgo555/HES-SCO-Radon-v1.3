---
predictable: spec
---
## Specification Details
- **ID:** SPEC-001
- **Name:** radon_core.py

### Description
`radon_core.py` — Radon_core. This project's call graph records DIRECT calls only, so a function passed to a container, destructured into an exported binding, or reached through a dynamic lookup is not one it can see. Within that limit it records no call to this module. At least one of its operations is exported. `RadonManifoldCast` carries `dim_E`, `dim_H`, `dim_S`, `manifold_H` and `manifold_S`; `IntrinsicMobiusLinear` carries `manifold` and `linear`; and 4 more shapes. 1 requirement: 1 violated.

### Types

`RadonManifoldCast` — Declares 2 operations: `__init__`() and `forward`(`x_raw`).

`IntrinsicMobiusLinear` — Declares 2 operations: `__init__`(`manifold`, `in_features`, `out_features`) and `forward`(`x`).

`EpiplexityGate` — Declares 2 operations: `__init__`(`dim_total`) and `forward`(`z_E`, `z_H`, `z_S`).

`RadonSystem2Engine` — Declares 2 operations: `__init__`() and `forward`(`x_raw`, `thinking_budget`, `lr`).

`RadonMemoryCore` — Declares 2 operations: `__init__`(`dim_H`) and `update_worldview`(`z_batch`, `lr`).

`RadonUnifiedAgent` — Declares 3 operations: `__init__`(), `lorentz_to_poincare`(`z_H`) and `forward`(`x`, `use_system2`).

### Notation

A requirement is a condition an operation needs in order not to fail in the way its own row names — an operation with several failures carries a row for each, and meeting one says nothing about the others. Some a caller supplies, others the operation establishes and checks itself. Nobody has checked the callers.

`implemented` — the operation exists in the code; every machine-written row carries it.

Tags: `[implemented, violated]` — the analysis found a case where the condition fails.
`[violated]` on the card above and `[implemented, violated]` on a row below are one state. Ids in the machine-managed sections below are assigned per run and are not stable references; cite the requirement's sentence.

### Analysis

#### RadonMemoryCore.update_worldview <!-- predictable:group -->

##### ANL-0001 [implemented, violated]
The divisor must not be zero.

<!-- predictable:analysis -->

<!-- predictable:subject=RadonMemoryCore.update_worldview -->

<!-- predictable:vc=il1.arithmetic -->

- **Code locations:** [radon_core.py:208-217](../radon_core.py#L208-L217)

<!-- predictable:code-locations=.predictable-code/specs/locations/SPEC-001/ANL-0001.md -->
