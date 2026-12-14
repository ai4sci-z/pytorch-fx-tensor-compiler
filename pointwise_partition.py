"""Extract pure pointwise regions and compose their Triton kernels with Inductor."""

import math

import torch
import triton
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from minicompiler import original_forward, requires_eager_fx, supported_inference_context
from pointwise_codegen import (
    _MAX_ELEMENTS,
    _MAX_SUM_WIDTH,
    _UnsupportedGraph,
    _analyze,
    _contiguous_strides,
    _emit,
    _is_sum,
    _materialize,
    _opcode,
    _row_opcode,
    _row_reduction,
    _softmax_operand,
    _supported_tensor,
    _sum_options,
)


def _metadata(node, *, gapped_strides=False):
    value = node.meta.get("example_value")
    if not isinstance(value, torch.Tensor) or not _supported_tensor(
        value, require_contiguous=not gapped_strides,
    ):
        return None
    if any(type(size) is not int or size == 0 for size in value.shape):
        return None
    strides = value.stride()
    if any(type(stride) is not int for stride in strides):
        return None
    if value.numel() > _MAX_ELEMENTS:
        return None
    if gapped_strides:
        return value if all(step > 0 for step in strides) else None
    return value if strides == _contiguous_strides(value.shape) else None


def _candidate(node, static_broadcast, row_sum, gapped_strides, row_program):
    result = _metadata(node, gapped_strides=gapped_strides)
    if result is None or result.requires_grad:
        return False
    if row_program:
        try:
            operand = _softmax_operand(node)
        except _UnsupportedGraph:
            return False
        if operand is not None:
            value = _metadata(operand)
            return (value is not None and value.device == result.device and value.ndim == 2
                    and value.shape[1] <= _MAX_SUM_WIDTH)
    if (row_sum and _is_sum(node)) or (row_program and _row_reduction(node) is not None):
        try:
            _sum_options(node)
        except _UnsupportedGraph:
            return False
        operand = node.args[0]
        value = _metadata(operand) if isinstance(operand, torch.fx.Node) else None
        return (value is not None and value.ndim == 2 and value.device == result.device
                and value.shape[1] <= _MAX_SUM_WIDTH)
    opcode = _row_opcode(node) if row_program else _opcode(node)
    if opcode is None:
        return False
    for argument in node.all_input_nodes:
        value = _metadata(argument, gapped_strides=gapped_strides)
        if value is None or value.device != result.device:
            return False
        if not static_broadcast and value.shape != result.shape:
            return False
    return True


def _regions(nodes, *, static_broadcast=False, row_sum=False, multi_output=False, gapped_strides=False,
             row_program=False):
    """Keep unknown effects outside regions and order live outputs by FX position."""
    stretch = []
    for node in nodes:
        if _candidate(node, static_broadcast, row_sum, gapped_strides, row_program):
            stretch.append(node)
            continue
        if stretch:
            pending = set(stretch)
            for root in reversed(stretch):
                if root not in pending:
                    continue
                component = {root}
                work = [root]
                while work:
                    current = work.pop()
                    adjacent = set(current.all_input_nodes) | set(current.users)
                    discovered = (adjacent & pending) - component
                    component.update(discovered)
                    work.extend(discovered)
                pending.difference_update(component)
                members = tuple(member for member in stretch if member in component)
                outputs = tuple(member for member in members if any(
                    user not in component for user in member.users
                ))
                enough_ops = len(members) >= 2 or (row_program and _softmax_operand(root) is not None)
                if enough_ops and 1 <= len(outputs) <= (4 if multi_output else 1):
                    yield members, outputs
        stretch.clear()


def _extract(nodes, outputs):
    graph = Graph()
    members = set(nodes)
    inputs = tuple(dict.fromkeys(
        argument for node in nodes for argument in node.all_input_nodes if argument not in members
    ))
    copied = {node: graph.placeholder(f"arg{index}") for index, node in enumerate(inputs)}
    for node in nodes:
        copied[node] = graph.node_copy(node, copied.__getitem__)
    graph.output(tuple(copied[result] for result in outputs))
    return inputs, GraphModule({}, graph)


def _trace_launch(kernel, plan, examples, *, num_warps):
    def launch(*tensors):
        first = tensors[0]
        block = 256
        if plan.uses_row_grid:
            grid, size = plan.layout.output_shape
            block = triton.next_power_of_2(size)
            outputs = tuple(torch.empty(shape, dtype=first.dtype, device=first.device)
                            for shape in plan.output_shapes)
        elif plan.strided_layout is not None:
            layout = plan.strided_layout
            outputs = (torch.empty_strided(layout.shape, layout.output_strides,
                                           dtype=first.dtype, device=first.device),)
            size = math.prod(layout.shape)
            grid = triton.cdiv(size, block)
        elif plan.layout is None:
            outputs = (torch.empty_like(first, memory_format=torch.contiguous_format),)
            size = first.numel()
            grid = triton.cdiv(size, block)
        else:
            outputs = tuple(torch.empty(shape, dtype=first.dtype, device=first.device)
                            for shape in plan.output_shapes)
            size = math.prod(plan.layout.output_shape)
            grid = triton.cdiv(size, block)
        inputs = tuple(tensors[index] for index in plan.loads)
        torch.library.wrap_triton(kernel)[(grid,)](
            *inputs, *outputs, size, BLOCK=block, num_warps=num_warps, enable_fp_fusion=False,
        )
        return outputs

    traced = make_fx(launch, tracing_mode="fake")(*examples)
    for node in traced.graph.nodes:
        if node.target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
            # Inductor uses these fake arguments to enforce exact strides.
            node.meta["eager_input_vals"] = torch.fx.map_arg(
                (node.args, node.kwargs), lambda arg: arg.meta.get("val"),
            )
    return traced


def _needs_eager(inputs):
    return (
        requires_eager_fx(inputs)
        or not supported_inference_context()
        or torch._C._are_functorch_transforms_active()
        or is_in_torch_dispatch_mode()
        or bool(torch.overrides._get_current_function_mode_stack())
        or any(isinstance(value, torch.Tensor) and (
            value._is_zerotensor() or (torch.is_grad_enabled() and value.requires_grad)
        ) for value in inputs)
    )


class PointwisePartitionBackend:
    """Compile static, pure FP32 regions while Inductor handles the surrounding graph."""

    def __init__(self, *, region_indices=None, preserve_reduction_fusion=True, static_broadcast=False,
                 row_sum=False, specialize_row_width=True, multi_output=False, mixed_output_shapes=False,
                 gapped_strides=False, row_program=False, row_program_warps=4):
        if mixed_output_shapes and not (static_broadcast and multi_output):
            raise ValueError("mixed output shapes require static broadcasting and multi-output partitioning")
        if gapped_strides and (static_broadcast or row_sum or multi_output):
            raise ValueError("gapped strides require a single-output, equal-shape region")
        if row_program and (row_sum or gapped_strides):
            raise ValueError("row programs require the static contiguous path")
        if type(row_program_warps) is not int or row_program_warps not in (2, 4, 8):
            raise ValueError("row_program_warps must be 2, 4, or 8")
        if not row_program and row_program_warps != 4:
            raise ValueError("row_program_warps requires row_program=True")
        # These options allow the benchmark to force legal partitions.
        self.region_indices = None if region_indices is None else frozenset(region_indices)
        self.preserve_reduction_fusion = preserve_reduction_fusion
        self.static_broadcast = static_broadcast
        self.row_sum = row_sum
        self.specialize_row_width = specialize_row_width
        self.multi_output = multi_output
        self.mixed_output_shapes = mixed_output_shapes
        self.gapped_strides = gapped_strides
        self.row_program = row_program
        self.row_program_warps = row_program_warps
        self.decisions = []
        self.sources = {}
        self._kernels = {}

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        decisions = {"candidates": [], "regions": [], "original_fx": str(gm.graph)}
        self.decisions.append(decisions)
        if _needs_eager(example_inputs) or any(
            node.op == "call_function" and node.target is torch._C._set_grad_enabled
            for node in gm.graph.nodes
        ):
            decisions["reason"] = "requires_eager_semantics"
            return eager
        if torch.version.cuda is None or torch.version.hip is not None:
            decisions["reason"] = "requires_nvidia_cuda"
            return torch._inductor.compile(gm, example_inputs)

        graph = Graph()
        copied = {}
        graph.output(graph.graph_copy(gm.graph, copied))
        for nodes, outputs in _regions(gm.graph.nodes, static_broadcast=self.static_broadcast or self.row_program,
                                       row_sum=self.row_sum, multi_output=self.multi_output,
                                       gapped_strides=self.gapped_strides, row_program=self.row_program):
            inputs, region = _extract(nodes, outputs)
            examples = tuple(_metadata(node, gapped_strides=self.gapped_strides) for node in inputs)
            try:
                plan = _analyze(region, examples, static_broadcast=self.static_broadcast,
                                row_sum=self.row_sum, multi_output=self.multi_output,
                                mixed_output_shapes=self.mixed_output_shapes, gapped_strides=self.gapped_strides,
                                row_program=self.row_program)
            except _UnsupportedGraph:
                continue
            result_shape = _metadata(outputs[0], gapped_strides=self.gapped_strides).shape
            if plan.layout is not None and plan.output_shapes != tuple(_metadata(out).shape for out in outputs):
                continue
            index = len(decisions["candidates"])
            members = set(nodes)
            record = {
                "index": index,
                "nodes": [node.name for node in nodes],
                "inputs": [node.name for node in inputs],
                "output": outputs[0].name,
                "shape": list(result_shape),
                "adjacent_sums": list(dict.fromkeys(
                    node.name for node in (*inputs, *(user for output in outputs for user in output.users))
                    if node not in members and _is_sum(node)
                )),
            }
            if len(outputs) > 1:
                record["outputs"] = [output.name for output in outputs]
            decisions["candidates"].append(record)
            if self.region_indices is not None and index not in self.region_indices:
                record["decision"] = "excluded_by_region_filter"
                continue
            if self.preserve_reduction_fusion and record["adjacent_sums"]:
                record["decision"] = "preserve_inductor_sum_fusion"
                continue
            record["decision"] = "extract"
            name, source = _emit(plan, specialize_row_width=self.specialize_row_width)
            if name not in self._kernels:
                self._kernels[name] = _materialize(name, source)
                self.sources[name] = source
            launch = _trace_launch(self._kernels[name], plan, examples, num_warps=self.row_program_warps)
            placeholders = (node for node in launch.graph.nodes if node.op == "placeholder")
            launch_inputs = dict(zip(placeholders, (copied[node] for node in inputs), strict=True))
            # All external users occur after the pure stretch that contains this component.
            with graph.inserting_before(copied[nodes[-1]]):
                replacements = graph.graph_copy(launch.graph, launch_inputs)
            members = {copied[node] for node in nodes}
            for output, replacement in zip(outputs, replacements, strict=True):
                copied[output].replace_all_uses_with(replacement, delete_user_cb=lambda user: user not in members)
                copied[output] = replacement
            regions = decisions["regions"]
            regions.append({**record, "kernel": name, "value_ir": plan.trace()})
            if self.row_program:
                regions[-1]["num_warps"] = self.row_program_warps

        if decisions["regions"]:
            # Only erase nodes from accepted pure regions. Preserve unrelated effects.
            replaced = {name for record in decisions["regions"] for name in record["nodes"]}
            for node in reversed(tuple(graph.nodes)):
                if node.name in replaced and not node.users:
                    graph.erase_node(node)
            rewritten = GraphModule(gm, graph)
            rewritten.graph.lint()
            decisions["lowered_fx"] = str(rewritten.graph)
        else:
            rewritten = gm
            decisions["reason"] = "no_region_selected" if decisions["candidates"] else "no_eligible_region"

        options = None
        if decisions["regions"]:
            options = {"triton_kernel_default_layout_constraint": "needs_fixed_stride_order"}
        compiled = torch._inductor.compile(rewritten, example_inputs, options=options)

        def run(*args):
            return eager(*args) if _needs_eager(args) else compiled(*args)

        return run
