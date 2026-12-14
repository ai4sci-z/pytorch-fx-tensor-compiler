# Design overview

## Compilation path

```text
PyTorch callable
    -> TorchDynamo capture and guards
    -> FX graph
    -> project backend analysis and rewrite
         |-> value IR -> Triton source -> Triton/LLVM/PTX -> GPU kernel
         `-> rewritten mixed FX graph -> TorchInductor
```

FX is PyTorch's graph representation. A node represents a tensor operation and edges represent values consumed by later operations. A backend first checks whether the selected region has supported semantics, shape, dtype, stride, and side-effect behavior. Unsupported graph regions remain on the PyTorch/Inductor route.

## Pointwise lowering

`pointwise_partition.py` selects eligible operations and dependency-connected regions in mixed graphs. External values become subgraph inputs, and values used outside the region are marked as live outputs. Mutable operations and unsupported nodes form partition boundaries.

`pointwise_codegen.py` builds a value IR with explicit operands and outputs. Common-subexpression elimination reuses equivalent pure computations. Dead-code elimination removes values that are not needed by a live output. The emitter generates Triton loads, arithmetic, masks, and stores from the optimized plan.

Broadcast indexing maps a logical iteration coordinate to each input's shape and stride. Mixed-shape outputs use an output-specific address projection. A narrow output writes only from the thread whose broadcasted coordinates are zero, so each physical element has one writer.

## Reduction lowering and scheduling

The row-program backend lowers selected reductions, including stable softmax, into a multi-stage value program. Stable softmax subtracts the row maximum before exponentiation. Row scheduling chooses how many rows and columns each Triton program instance covers. Separate masks handle incomplete rows and columns.

## Qwen decode rewrite

`qwen_grouped_attention.py` matches a specific repeated key/value expansion pattern under guards for tensor shape, dtype, mask sharing, layout, and graph dependencies. When the configured split-KV policy accepts the decode shape, the rewrite selects the implementation in `qwen_split_attention.py`.

Split-KV divides the historical key/value positions into chunks. Each chunk computes local online-softmax statistics and a weighted-value accumulator. A second kernel rescales and combines those statistics using a shared global maximum. The merge reconstructs the full attention result while exposing more parallel chunks for single-token decode.

The guard covers the recorded fixed-shape inference path. Other shapes and graph patterns continue through their configured fallback.
