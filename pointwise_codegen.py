"""Lower pure FP32 pointwise FX graphs to a generated Triton kernel."""

import hashlib
import linecache
import math
import operator
import struct
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._python_dispatch import is_in_torch_dispatch_mode

from minicompiler import original_forward, supported_inference_context


_FUNCTIONS = {
    operator.add: "add", torch.add: "add",
    operator.sub: "sub", torch.sub: "sub",
    operator.mul: "mul", torch.mul: "mul",
    torch.relu: "relu",
}
_BINARY = {"add": "+", "sub": "-", "mul": "*"}
_METHODS = frozenset((*_BINARY, "relu"))
_ROW_FUNCTIONS = {torch.exp: "exp", operator.truediv: "div", torch.div: "div", torch.true_divide: "div"}
_ROW_METHODS = {"exp": "exp", "div": "div", "true_divide": "div"}
_MAX_INPUTS = 16
_MAX_OPERATIONS = 64
_MAX_ELEMENTS = (1 << 31) - 1
_MAX_SUM_WIDTH = 4096
_MAX_ROW_TILE_ELEMENTS = 4096
_Shape = tuple[int | None, ...]


@triton.jit
def _maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@dataclass(frozen=True)
class PointwiseSchedule:
    block: int = 256
    num_warps: int = 4
    rows_per_program: int = 1

    def __post_init__(self):
        if type(self.block) is not int or not 32 <= self.block <= 1024 or self.block & (self.block - 1):
            raise ValueError("block must be a power of two between 32 and 1024")
        if type(self.num_warps) is not int or self.num_warps not in (1, 2, 4, 8):
            raise ValueError("num_warps must be 1, 2, 4, or 8")
        if 32 * self.num_warps > self.block:
            raise ValueError("schedule requires at least one element per thread")
        if type(self.rows_per_program) is not int or self.rows_per_program not in (1, 2, 4, 8):
            raise ValueError("rows_per_program must be 1, 2, 4, or 8")


@dataclass(frozen=True)
class _FP32Literal:
    bits: int


@dataclass(frozen=True)
class _Instruction:
    result: int
    opcode: str
    operands: tuple[int | _FP32Literal, ...]


def _contiguous_strides(shape):
    strides = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


@dataclass(frozen=True)
class _StaticLayout:
    input_shapes: tuple[_Shape, ...]
    output_shape: _Shape

    def offset(self, index):
        return self.project(self.input_shapes[index])

    def project(self, shape):
        if shape == self.output_shape:
            return "idx"
        terms = []
        output_strides = _contiguous_strides(self.output_shape)
        axes = zip(shape, _contiguous_strides(shape), self.output_shape[-len(shape):],
                   output_strides[-len(shape):], strict=True)
        for size, stride, extent, output_stride in axes:
            if size != 1:
                terms.append(f"((idx // {output_stride}) % {extent}) * {stride}")
        return " + ".join(terms) or "tl.full((BLOCK,), 0, tl.int32)"

    def store_mask(self, shape):
        # A broadcast output coordinate has one writer with all expanded axes set to zero.
        padded = (1,) * (len(self.output_shape) - len(shape)) + shape
        predicates = ["valid"]
        for size, extent, stride in zip(
            padded, self.output_shape, _contiguous_strides(self.output_shape), strict=True,
        ):
            if size == 1 and extent != 1:
                predicates.append(f"((idx // {stride}) % {extent} == 0)")
        return " & ".join(predicates)

    def row_offset(self, index):
        shape = self.input_shapes[index]
        if shape == self.output_shape:
            return "idx"
        if shape[-1] != 1:
            return "cols"
        if len(shape) == 2 and shape[0] != 1:
            return "tl.full((BLOCK,), 0, tl.int32) + row"
        return "tl.full((BLOCK,), 0, tl.int32)"

    def tiled_row_offset(self, index, rows_per_program):
        shape = self.input_shapes[index]
        if shape == self.output_shape:
            return "idx"
        if shape[-1] != 1:
            offset = "cols[None, :]"
        elif len(shape) == 2 and shape[0] != 1:
            offset = "row[:, None]"
        else:
            return f"tl.full(({rows_per_program}, BLOCK), 0, tl.int32)"
        return f"tl.broadcast_to({offset}, ({rows_per_program}, BLOCK))"


@dataclass(frozen=True)
class _SymbolicLayout:
    # True means the axis varies. Leading absent axes act as singleton axes.
    input_axes: tuple[tuple[bool, ...], ...]
    output_axes: tuple[bool, ...]

    def active_axes(self, index):
        axes = self.input_axes[index]
        padding = len(self.output_axes) - len(axes)
        return tuple(padding + axis for axis, varies in enumerate(axes) if varies)

    def indexed_inputs(self, loads):
        output = tuple(axis for axis, varies in enumerate(self.output_axes) if varies)
        return tuple(index for index in loads if self.active_axes(index) != output)

    def indexed_axes(self, loads):
        return tuple(dict.fromkeys(
            axis for index in self.indexed_inputs(loads) for axis in self.active_axes(index)
        ))

    def divisor_axes(self, loads):
        axes = self.indexed_axes(loads)
        dimensions = tuple(axis for axis in axes if any(self.output_axes[:axis]))
        strides = tuple(axis for axis in axes if any(self.output_axes[axis + 1:]))
        return dimensions, strides

    def input_steps(self, loads):
        return tuple((index, axis) for index in self.indexed_inputs(loads)
                     for axis in self.active_axes(index)[:-1])

    def divisor_arguments(self, loads):
        dimensions, strides = self.divisor_axes(loads)
        return (*(f"dim{axis}" for axis in dimensions), *(f"stride{axis}" for axis in strides))

    def offset_arguments(self, loads, reciprocal):
        divisors = self.divisor_arguments(loads)
        steps = tuple(f"step{index}_{axis}" for index, axis in self.input_steps(loads))
        reciprocals = tuple(f"inv_{name}" for name in divisors) if reciprocal else ()
        return (*divisors, *steps, *reciprocals)

    def reciprocal_coordinates(self, loads):
        statements = []
        for axis in self.indexed_axes(loads):
            quotient = "idx_u32"
            if any(self.output_axes[axis + 1:]):
                divisor = f"stride{axis}"
                approximate = f"q{axis}"
                quotient = f"flat{axis}"
                statements.extend((
                    f"    {approximate} = tl.umulhi(idx_u32, inv_{divisor}.to(tl.uint32))",
                    f"    {quotient} = {approximate} + (idx_u32 - {approximate} * {divisor} >= {divisor}).to(tl.uint32)",
                ))
            coordinate = f"coord{axis}"
            if any(self.output_axes[:axis]):
                divisor = f"dim{axis}"
                statements.extend((
                    f"    rem{axis} = {quotient} - tl.umulhi({quotient}, inv_{divisor}.to(tl.uint32)) * {divisor}",
                    f"    {coordinate} = tl.where(rem{axis} >= {divisor}, rem{axis} - {divisor}, rem{axis})",
                ))
            else:
                statements.append(f"    {coordinate} = {quotient}")
        return statements

    def offset(self, index, reciprocal):
        if index not in self.indexed_inputs((index,)):
            return "idx"
        axes = self.active_axes(index)
        terms = []
        for axis in axes:
            if reciprocal:
                coordinate = f"coord{axis}"
            else:
                quotient = f"idx // stride{axis}" if any(self.output_axes[axis + 1:]) else "idx"
                coordinate = f"({quotient}) % dim{axis}" if any(self.output_axes[:axis]) else quotient
            terms.append(f"({coordinate}) * step{index}_{axis}" if axis != axes[-1] else f"({coordinate})")
        return " + ".join(terms) or "tl.full((BLOCK,), 0, tl.int32)"

    def runtime_shape(self, tensors, loads):
        rank = len(self.output_axes)
        shape = [1] * rank
        for index in loads:
            tensor = tensors[index]
            padding = rank - tensor.ndim
            for axis in self.active_axes(index):
                size = tensor.shape[axis - padding]
                if shape[axis] not in (1, size):
                    return None
                shape[axis] = size
        shape = tuple(shape)
        return shape if math.prod(shape) <= _MAX_ELEMENTS else None

    def runtime_offsets(self, tensors, loads, shape, reciprocal):
        output_strides = _contiguous_strides(shape)
        dimension_axes, stride_axes = self.divisor_axes(loads)
        divisors = (*(shape[axis] for axis in dimension_axes),
                    *(output_strides[axis] for axis in stride_axes))
        steps = tuple(tensors[index].stride(axis - (len(shape) - tensors[index].ndim))
                      for index, axis in self.input_steps(loads))
        # Each divisor is at least 2. The high product with floor(2**32 / d)
        # underestimates the quotient by at most 1 for a uint32 numerator.
        reciprocals = tuple((1 << 32) // divisor for divisor in divisors) if reciprocal else ()
        return (*divisors, *steps, *reciprocals)


@dataclass(frozen=True)
class _StridedLayout:
    shape: tuple[int, ...]
    input_strides: tuple[tuple[int, ...], ...]
    output_strides: tuple[int, ...]
    order: tuple[int, ...]

    @classmethod
    def from_inputs(cls, tensors, output):
        shape = tuple(tensors[0].shape)
        if (len(shape) > 4 or any(type(size) is not int or size < 2 for size in shape)
                or math.prod(shape) > _MAX_ELEMENTS):
            raise _UnsupportedGraph("strided lowering requires static rank 1–4 with non-singleton axes")
        strides = tuple(tuple(tensor.stride()) for tensor in tensors)
        if (any(tuple(tensor.shape) != shape for tensor in tensors)
                or any(type(step) is not int or step <= 0 for stride in strides for step in stride)):
            raise _UnsupportedGraph("strided lowering requires equal shapes and positive static strides")
        order = tuple(sorted(range(len(shape)), key=strides[0].__getitem__))
        for stride in strides:
            span = 1
            for axis in order:
                if stride[axis] < span:
                    raise _UnsupportedGraph("input stride order differs or input elements overlap")
                span += (shape[axis] - 1) * stride[axis]
            if span > _MAX_ELEMENTS:
                raise _UnsupportedGraph("strided input span exceeds the index range")
        dense = [0] * len(shape)
        step = 1
        for axis in order:
            dense[axis] = step
            step *= shape[axis]
        dense = tuple(dense)
        if not isinstance(output, torch.Tensor) or tuple(output.shape) != shape or output.stride() != dense:
            raise _UnsupportedGraph("FX result layout differs from the inferred dense order")
        return cls(shape, strides, dense, order)

    def index_code(self, loads):
        projected = [index for index in loads if self.input_strides[index] != self.output_strides]
        coordinates = []
        if projected:
            for axis in self.order:
                stride = self.output_strides[axis]
                quotient = f"idx // {stride}" if stride != 1 else "idx"
                coord = quotient if axis == self.order[-1] else f"({quotient}) % {self.shape[axis]}"
                coordinates.append(f"    coord{axis} = {coord}")
        offsets = {
            index: " + ".join(
                f"coord{axis} * {self.input_strides[index][axis]}" for axis in self.order
            )
            for index in projected
        }
        return coordinates, offsets


@dataclass(frozen=True)
class _Plan:
    input_positions: tuple[int, ...]
    loads: tuple[int, ...]
    instructions: tuple[_Instruction, ...]
    results: tuple[int, ...]
    layout: _StaticLayout | None = None
    cse_eliminated: int = 0
    sum_keepdim: bool | None = None
    symbolic_layout: _SymbolicLayout | None = None
    result_shapes: tuple[tuple[int, ...], ...] = ()
    strided_layout: _StridedLayout | None = None
    row_program_shape: _Shape | None = None
    dynamic_row_input: int | None = None

    @property
    def uses_row_grid(self):
        return self.sum_keepdim is not None or self.row_program_shape is not None

    @property
    def output_shape(self):
        if self.row_program_shape is not None:
            return self.row_program_shape
        if self.layout is None:
            return None
        shape = self.layout.output_shape
        if self.sum_keepdim is None:
            return shape
        rows, _ = shape
        return (rows, 1) if self.sum_keepdim else (rows,)

    @property
    def output_shapes(self):
        return self.result_shapes or (self.output_shape,) * len(self.results)

    def trace(self):
        record = {
            "input_positions": list(self.input_positions),
            "loads": list(self.loads),
            "result": self.results[0],
            "cse_eliminated": self.cse_eliminated,
            "instructions": [
                {
                    "result": instruction.result,
                    "opcode": instruction.opcode,
                    "operands": [
                        {"fp32_bits": f"0x{operand.bits:08x}"}
                        if isinstance(operand, _FP32Literal) else {"value": operand}
                        for operand in instruction.operands
                    ],
                }
                for instruction in self.instructions
            ],
        }
        if len(self.results) > 1:
            record["results"] = list(self.results)
        if self.dynamic_row_input is not None:
            record["dynamic_row"] = {
                "input": self.dynamic_row_input,
                "input_shapes": self.layout.input_shapes,
                "iteration_shape": self.layout.output_shape,
            }
        elif self.layout is not None:
            record["static_layout"] = {
                "input_shapes": self.layout.input_shapes,
                "output_shape": self.layout.output_shape,
            }
            if self.result_shapes:
                record["static_layout"]["result_shapes"] = self.result_shapes
        if self.symbolic_layout is not None:
            record["symbolic_layout"] = {
                "input_axes": self.symbolic_layout.input_axes,
                "output_axes": self.symbolic_layout.output_axes,
            }
        if self.strided_layout is not None:
            record["strided_layout"] = {
                "shape": self.strided_layout.shape,
                "input_strides": self.strided_layout.input_strides,
                "output_strides": self.strided_layout.output_strides,
                "order": self.strided_layout.order,
            }
        if self.sum_keepdim is not None:
            record["row_sum"] = {"axis": -1, "keepdim": self.sum_keepdim}
        if self.row_program_shape is not None:
            record["row_program"] = {"axis": -1, "result_shape": self.row_program_shape}
        return record


class _UnsupportedGraph(Exception):
    pass


def _literal(value):
    if type(value) is int and abs(value) <= (1 << 24):
        value = float(value)
    if type(value) is not float or not math.isfinite(value):
        raise _UnsupportedGraph("expected a bounded Python scalar literal")
    try:
        bits, = struct.unpack("<I", struct.pack("<f", value))
    except OverflowError as error:
        raise _UnsupportedGraph("scalar literal overflows FP32") from error
    return _FP32Literal(bits)


def _supported_tensor(value, *, require_contiguous=True):
    return (
        value.is_cuda and value.dtype == torch.float32 and value.layout == torch.strided
        and not value.is_nested and value.ndim >= 1
        and (not require_contiguous or value.is_contiguous())
        and not value.is_neg() and not value.is_conj()
        and not value._is_zerotensor()
    )


def _opcode(node):
    if node.op == "call_function":
        opcode = _FUNCTIONS.get(node.target)
    elif node.op == "call_method" and node.target in _METHODS:
        opcode = node.target
    else:
        return None
    if opcode is None or node.kwargs or len(node.args) != (1 if opcode == "relu" else 2):
        return None
    return opcode


def _row_opcode(node):
    opcode = _opcode(node)
    if opcode is not None:
        return opcode
    if node.op == "call_function":
        opcode = _ROW_FUNCTIONS.get(node.target)
    elif node.op == "call_method":
        opcode = _ROW_METHODS.get(node.target)
    if opcode is None or node.kwargs or len(node.args) != (1 if opcode == "exp" else 2):
        return None
    return opcode


def _sum_options(node):
    kwargs = node.kwargs
    if not node.args or len(node.args) > 3 or set(kwargs) - {"dim", "keepdim"}:
        raise _UnsupportedGraph("row sum needs an explicit last axis and optional keepdim")
    if (len(node.args) >= 2 and "dim" in kwargs) or (len(node.args) == 3 and "keepdim" in kwargs):
        raise _UnsupportedGraph("duplicate sum arguments")
    dim = node.args[1] if len(node.args) >= 2 else kwargs.get("dim")
    keepdim = node.args[2] if len(node.args) == 3 else kwargs.get("keepdim", False)
    if type(dim) is not int or dim not in (-1, 1) or type(keepdim) is not bool:
        raise _UnsupportedGraph("row sum supports only dim=-1 or dim=1 and boolean keepdim")
    return keepdim


def _is_sum(node):
    return ((node.op == "call_method" and node.target == "sum")
            or (node.op == "call_function" and node.target is torch.sum and node.kwargs.get("out") is None))


def _row_reduction(node):
    if _is_sum(node):
        return "row_sum"
    if (node.op == "call_method" and node.target == "amax"
            or node.op == "call_function" and node.target is torch.amax):
        return "row_amax"
    return None


def _softmax_operand(node):
    is_method = node.op == "call_method" and node.target == "softmax"
    if not is_method and not (node.op == "call_function" and node.target in (torch.softmax, F.softmax)):
        return None
    kwargs = dict(node.kwargs)
    names = ("input", "dim", "_stacklevel", "dtype") if node.target is F.softmax else ("input", "dim")
    if len(node.args) > len(names) or (is_method and not node.args):
        raise _UnsupportedGraph("unsupported softmax arguments")
    for name, argument in zip(names, node.args):
        if name in kwargs:
            raise _UnsupportedGraph("duplicate softmax argument")
        kwargs[name] = argument
    operand = kwargs.pop("input", None)
    dim = kwargs.pop("dim", None)
    dtype = kwargs.pop("dtype", None)
    if node.target is F.softmax and type(kwargs.get("_stacklevel", 3)) is int:
        kwargs.pop("_stacklevel", None)
    if (kwargs or not isinstance(operand, torch.fx.Node) or type(dim) is not int or dim not in (-1, 1)
            or (dtype is not None and dtype is not torch.float32)):
        raise _UnsupportedGraph("softmax needs an explicit last axis and FP32 output")
    return operand


def _check_row_max_uses(instructions, results):
    # CUDA eager and Triton can choose different signs when amax ties on zero.
    # Subtraction can carry that difference into another zero. Exp maps both signs to one.
    signed_zero_values = set()
    for instruction in instructions:
        opcode = instruction.opcode
        if opcode != "exp" and any(operand in signed_zero_values for operand in instruction.operands):
            if opcode != "sub":
                raise _UnsupportedGraph("row amax must reach exp through subtraction or directly")
            signed_zero_values.add(instruction.result)
        if opcode == "row_amax":
            signed_zero_values.add(instruction.result)
    if signed_zero_values.intersection(results):
        raise _UnsupportedGraph("row amax output requires exp to normalize the sign of zero")


def _row_shape(value):
    # None denotes a runtime row count. Never evaluate a symbolic equality here.
    shape = tuple(value.shape)
    if len(shape) == 2 and isinstance(shape[0], torch.SymInt):
        shape = (None, shape[1])
    if len(shape) > 2 or any(size is not None and (type(size) is not int or size < 1) for size in shape):
        raise _UnsupportedGraph("dynamic row programs need static positive reduction widths")
    strides = value.stride()
    if (any(type(stride) is not int for stride in strides)
            or strides != _contiguous_strides(tuple(1 if size is None else size for size in shape))):
        raise _UnsupportedGraph("dynamic row programs need canonical contiguous strides")
    return shape


def _broadcast_row_shapes(shapes):
    rank = max(map(len, shapes))
    padded = ((1,) * (rank - len(shape)) + shape for shape in shapes)
    result = []
    for sizes in zip(*padded, strict=True):
        varying = set(sizes) - {1}
        if len(varying) > 1:
            raise _UnsupportedGraph("incompatible dynamic row broadcast dimensions")
        result.append(next(iter(varying), 1))
    return tuple(result)


def _shape_exceeds_index_range(shape):
    return None not in shape and math.prod(shape) > _MAX_ELEMENTS


def _analyze(gm, example_inputs, *, static_broadcast=False, row_sum=False, multi_output=False,
             symbolic_broadcast=False, mixed_output_shapes=False, dense_permutation=False, gapped_strides=False,
             row_program=False, dynamic_rows=False):
    gm.graph.lint()
    nodes = tuple(gm.graph.nodes)
    placeholders = tuple(node for node in nodes if node.op == "placeholder")
    if len(placeholders) != len(example_inputs):
        raise _UnsupportedGraph("FX placeholder count differs from backend inputs")

    output = nodes[-1]
    if (output.op != "output" or output.kwargs or len(output.args) != 1
            or type(output.args[0]) is not tuple or not 1 <= len(output.args[0]) <= (4 if multi_output else 1)):
        raise _UnsupportedGraph("unsupported number or structure of FX graph outputs")
    output_nodes = output.args[0]
    if len(output_nodes) > 1:
        static_broadcast = True
    sums = tuple(node for node in nodes if _is_sum(node)) if row_sum else ()
    if len(sums) > 1:
        raise _UnsupportedGraph("only one row sum can be generated per region")
    sum_node = sums[0] if sums else None
    sum_keepdim = None
    if sum_node is not None:
        if len(output_nodes) > 1:
            raise _UnsupportedGraph("row sum requires a single output")
        sum_keepdim = _sum_options(sum_node)
    if sum_node is not None or row_program:
        static_broadcast = True

    values = {}
    input_positions = []
    shapes = []
    input_axes = []
    for position, (node, value) in enumerate(zip(placeholders, example_inputs)):
        # Dynamo passes shape symbols separately even when no FX operation uses them.
        if not node.users and isinstance(value, torch.SymInt):
            continue
        if dynamic_rows and type(node.meta.get("example_value")) is FakeTensor:
            value = node.meta["example_value"]
        if (type(value) not in (torch.Tensor, FakeTensor)
                or not _supported_tensor(value, require_contiguous=not (
                    dense_permutation or gapped_strides or dynamic_rows
                ))):
            raise _UnsupportedGraph(f"unsupported input at position {position}")
        if dynamic_rows:
            shapes.append(_row_shape(value))
        elif static_broadcast:
            shape = tuple(value.shape)
            if (len(shape) > 4 or any(type(size) is not int or size < 1 for size in shape)
                    or value.stride() != _contiguous_strides(shape)):
                raise _UnsupportedGraph("broadcast needs static rank 1–4 with canonical strides")
            shapes.append(shape)
        if symbolic_broadcast:
            if value.ndim > 4:
                raise _UnsupportedGraph("symbolic broadcast needs rank 1–4")
            # Dynamo specializes 0/1, so ordinary backed size symbols vary above 1.
            input_axes.append(tuple(not (type(size) is int and size == 1) for size in value.shape))
        values[node] = len(input_positions)
        input_positions.append(position)
    if not 1 <= len(input_positions) <= _MAX_INPUTS:
        raise _UnsupportedGraph("input count outside code generation bounds")

    instructions = []
    expressions = {}
    cse_eliminated = 0
    row_values = set()
    reduction_shape = None
    reduction_count = 0
    for node in nodes:
        if node.op in ("placeholder", "output"):
            continue
        if len(instructions) + cse_eliminated >= _MAX_OPERATIONS:
            raise _UnsupportedGraph("operation count exceeds code generation bound")
        result = len(input_positions) + len(instructions)
        softmax = _softmax_operand(node) if row_program else None
        if softmax is not None:
            if softmax not in values:
                raise _UnsupportedGraph("softmax operand is outside the tensor value graph")
            operand = values[softmax]
            shape = shapes[operand]
            if (operand in row_values or len(shape) != 2 or shape[1] > _MAX_SUM_WIDTH
                    or _shape_exceeds_index_range(shape)
                    or (reduction_shape is not None and reduction_shape != shape)):
                raise _UnsupportedGraph("softmax must reduce a rank-2 vector in the shared iteration domain")
            # API variants accepted by _softmax_operand have the same axis and dtype.
            expression = ("softmax", (operand,))
            if expression in expressions:
                values[node] = expressions[expression]
                cse_eliminated += 1
                continue
            reduction_count += 2
            if reduction_count > 4 or len(instructions) + cse_eliminated + 5 > _MAX_OPERATIONS:
                raise _UnsupportedGraph("softmax expansion exceeds row program bounds")
            reduction_shape = shape
            reduced_shape = (shape[0], 1)
            instructions.extend((
                _Instruction(result, "row_amax", (operand,)),
                _Instruction(result + 1, "sub", (operand, result)),
                _Instruction(result + 2, "exp", (result + 1,)),
                _Instruction(result + 3, "row_sum", (result + 2,)),
                _Instruction(result + 4, "div", (result + 2, result + 3)),
            ))
            shapes.extend((reduced_shape, shape, shape, reduced_shape, shape))
            row_values.update((result, result + 3))
            values[node] = result + 4
            expressions[expression] = result + 4
            continue
        reduction = _row_reduction(node) if row_program else ("row_sum" if node is sum_node else None)
        if reduction is not None:
            keepdim = _sum_options(node)
            argument = node.args[0]
            if not isinstance(argument, torch.fx.Node) or argument not in values:
                raise _UnsupportedGraph("reduction operand is outside the tensor value graph")
            operand = values[argument]
            shape = shapes[operand]
            if len(shape) != 2 or shape[1] > _MAX_SUM_WIDTH or _shape_exceeds_index_range(shape):
                raise _UnsupportedGraph("row reduction needs a rank-2 operand within the width and index bounds")
            if operand in row_values or (reduction_shape is not None and reduction_shape != shape):
                raise _UnsupportedGraph("row reductions must share one vector iteration domain")
            expression = (reduction, (operand, keepdim))
            if expression in expressions:
                values[node] = expressions[expression]
                cse_eliminated += 1
                continue
            reduction_count += 1
            if row_program and reduction_count > 4:
                raise _UnsupportedGraph("row program supports up to four reductions")
            reduction_shape = shape
            instructions.append(_Instruction(result, reduction, (operand,)))
            shapes.append((shape[0], 1) if keepdim else (shape[0],))
            values[node] = result
            row_values.add(result)
            expressions[expression] = result
            continue
        opcode = _row_opcode(node) if row_program else _opcode(node)
        if opcode is None:
            raise _UnsupportedGraph(f"unsupported FX operation {node.op} {node.target}")
        if opcode == "div" and not isinstance(node.args[1], torch.fx.Node):
            # CUDA eager can multiply by a rounded reciprocal for a scalar divisor.
            raise _UnsupportedGraph("row program division requires a tensor divisor")
        operands = []
        for arg in node.args:
            if isinstance(arg, torch.fx.Node):
                if arg not in values:
                    raise _UnsupportedGraph("operand is outside the tensor value graph")
                operands.append(values[arg])
            else:
                operands.append(_literal(arg))
        tensor_operands = {operand for operand in operands if type(operand) is int}
        if not tensor_operands:
            raise _UnsupportedGraph("operation has no tensor operand")
        is_row_value = tensor_operands <= row_values
        if tensor_operands & row_values and not is_row_value:
            if not row_program:
                raise _UnsupportedGraph("row sum epilogue cannot consume unreduced tensors")
            if any(len(shapes[arg]) != 2 for arg in tensor_operands & row_values):
                raise _UnsupportedGraph("row scalar broadcast requires keepdim=True")
        if is_row_value and row_program and len({shapes[arg] for arg in tensor_operands}) != 1:
            raise _UnsupportedGraph("row scalar operands must agree on keepdim")
        operands = tuple(operands)
        # Preserve operand order and literal bits, including the sign of zero.
        expression = (opcode, operands)
        if expression in expressions:
            values[node] = expressions[expression]
            cse_eliminated += 1
            continue
        if static_broadcast:
            operand_shapes = tuple(shapes[arg] for arg in operands if type(arg) is int)
            if dynamic_rows:
                shape = _broadcast_row_shapes(operand_shapes)
            else:
                try:
                    shape = torch.broadcast_shapes(*operand_shapes)
                except RuntimeError as error:
                    raise _UnsupportedGraph("incompatible broadcast dimensions") from error
            if _shape_exceeds_index_range(shape):
                raise _UnsupportedGraph("broadcast result exceeds index range")
            shapes.append(tuple(shape))
        instructions.append(_Instruction(result, opcode, operands))
        if is_row_value:
            row_values.add(result)
        expressions[expression] = result
        values[node] = result

    if any(not isinstance(node, torch.fx.Node) or node not in values for node in output_nodes):
        raise _UnsupportedGraph("output is outside the tensor value graph")
    results = tuple(values[node] for node in output_nodes)
    if sum_node is None and any(result < len(input_positions) for result in results):
        raise _UnsupportedGraph("output aliases an input")
    if sum_node is not None and results[0] not in row_values:
        raise _UnsupportedGraph("output must depend on the row reduction")
    result_shapes = ()
    if not row_program and len(results) > 1 and any(shapes[result] != shapes[results[0]] for result in results):
        if not mixed_output_shapes:
            raise _UnsupportedGraph("multiple outputs must have the same shape")
        result_shapes = tuple(shapes[result] for result in results)
        try:
            iteration_shape = tuple(torch.broadcast_shapes(*result_shapes))
        except RuntimeError as error:
            raise _UnsupportedGraph("region outputs do not share a broadcast domain") from error
        if iteration_shape not in result_shapes:
            raise _UnsupportedGraph("no region output spans the broadcast domain")

    # Validate all operations first, then eliminate dead pure computations.
    live = set(results)
    live_instructions = []
    for instruction in reversed(instructions):
        if instruction.result in live:
            live_instructions.append(instruction)
            live.update(operand for operand in instruction.operands if type(operand) is int)
    loads = tuple(index for index in range(len(input_positions)) if index in live)
    row_program_shape = None
    dynamic_row_input = None
    if row_program:
        if not any(inst.opcode in ("row_sum", "row_amax") for inst in live_instructions):
            raise _UnsupportedGraph("row program needs a live reduction")
        _check_row_max_uses(reversed(live_instructions), results)
        rows, width = reduction_shape
        for index in loads:
            shape = shapes[index]
            padded = (1,) * (2 - len(shape)) + shape
            if len(padded) != 2 or padded[0] not in (1, rows) or padded[1] not in (1, width):
                raise _UnsupportedGraph("row program inputs must broadcast into its iteration domain")
        row_program_shape = shapes[results[0]]
        if any(result not in row_values and shapes[result] != reduction_shape for result in results):
            raise _UnsupportedGraph("row program vector output must span its iteration domain")
        if len(results) > 1:
            if rows is None:
                raise _UnsupportedGraph("multiple row program outputs require a static iteration domain")
            result_shapes = tuple(shapes[result] for result in results)
        if rows is None:
            dynamic_row_input = next((index for index in loads if shapes[index][0] is None), None)
            if dynamic_row_input is None or row_program_shape[0] is not None:
                raise _UnsupportedGraph("dynamic row programs need a live input and result with symbolic rows")
        elif dynamic_rows and any(shape[0] is None for shape in shapes[:len(input_positions)]):
            raise _UnsupportedGraph("symbolic input rows must share the row program iteration domain")
    layout = None
    if static_broadcast:
        domain = reduction_shape or (iteration_shape if result_shapes else shapes[results[0]])
        layout = _StaticLayout(tuple(shapes[:len(input_positions)]), domain)
    symbolic_layout = None
    if symbolic_broadcast:
        rank = max(len(input_axes[index]) for index in loads)
        padded = ((False,) * (rank - len(input_axes[index])) + input_axes[index] for index in loads)
        output_axes = tuple(map(any, zip(*padded, strict=True)))
        symbolic_layout = _SymbolicLayout(tuple(input_axes), output_axes)
    strided_layout = None
    if gapped_strides:
        tensors = tuple(example_inputs[position] for position in input_positions)
        strided_layout = _StridedLayout.from_inputs(tensors, output_nodes[0].meta.get("example_value"))
    return _Plan(tuple(input_positions), loads, tuple(reversed(live_instructions)), results, layout,
                 cse_eliminated=cse_eliminated, sum_keepdim=sum_keepdim, symbolic_layout=symbolic_layout,
                 result_shapes=result_shapes, strided_layout=strided_layout, row_program_shape=row_program_shape,
                 dynamic_row_input=dynamic_row_input)


def _format_operand(operand, scalar):
    if type(operand) is int:
        return f"v{operand}"
    shape = "()" if scalar else "(BLOCK,)"
    return f"tl.full({shape}, 0x{operand.bits:08x}, tl.uint32).to(tl.float32, bitcast=True)"


def _emit(plan, *, specialize_row_width=False, reciprocal_indexing=False, rows_per_program=1):
    outputs = ("out",) if len(plan.results) == 1 else tuple(f"out{index}" for index in range(len(plan.results)))
    symbolic = plan.symbolic_layout
    dimensions = symbolic.offset_arguments(plan.loads, reciprocal_indexing) if symbolic is not None else ()
    runtime_scalars = ["n", *dimensions]
    tiled_rows = rows_per_program > 1
    if tiled_rows:
        runtime_scalars.append("n_rows")
    arguments = [*(f"x{index}" for index in plan.loads), *outputs, *runtime_scalars, "BLOCK: tl.constexpr"]
    if not plan.uses_row_grid:
        statements = [
            "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
            "    valid = idx < n",
        ]
        if reciprocal_indexing and dimensions:
            statements.append("    idx_u32 = idx.to(tl.uint32)")
            statements.extend(symbolic.reciprocal_coordinates(plan.loads))
    else:
        width = str(plan.layout.output_shape[1]) if specialize_row_width else "n"
        if tiled_rows:
            statements = [
                f"    row = tl.program_id(0) * {rows_per_program} + tl.arange(0, {rows_per_program})",
                "    cols = tl.arange(0, BLOCK)",
                f"    idx = row[:, None] * {width} + cols[None, :]",
                "    valid_rows = row < n_rows",
                f"    valid = valid_rows[:, None] & (cols[None, :] < {width})",
            ]
        else:
            statements = [
                "    row = tl.program_id(0)",
                "    cols = tl.arange(0, BLOCK)",
                f"    idx = row * {width} + cols",
                f"    valid = cols < {width}",
            ]
    strided_offsets = {}
    if plan.strided_layout is not None:
        coordinates, strided_offsets = plan.strided_layout.index_code(plan.loads)
        statements.extend(coordinates)
    for index in plan.loads:
        if tiled_rows:
            offset = plan.layout.tiled_row_offset(index, rows_per_program)
        elif plan.uses_row_grid:
            offset = plan.layout.row_offset(index)
        elif symbolic is not None:
            offset = symbolic.offset(index, reciprocal_indexing)
        elif plan.layout is not None:
            offset = plan.layout.offset(index)
        else:
            offset = strided_offsets.get(index, "idx")
        statements.append(f"    v{index} = tl.load(x{index} + {offset}, valid, other=0.0)")
    reduction_axis = 1 if tiled_rows else 0
    keep_dims = ", keep_dims=True" if tiled_rows else ""
    scalar_values = set()
    for instruction in plan.instructions:
        if instruction.opcode in ("row_sum", "row_amax"):
            operand, = instruction.operands
            if instruction.opcode == "row_sum":
                operation = f"tl.sum(tl.where(valid, v{operand}, 0.0), axis={reduction_axis}{keep_dims})"
            else:
                operation = (f"tl.reduce(tl.where(valid, v{operand}, -float('inf')), "
                             f"{reduction_axis}, _maximum_with_nan{keep_dims})")
            statements.append(f"    v{instruction.result} = {operation}")
            scalar_values.add(instruction.result)
            continue
        scalar = all(operand in scalar_values for operand in instruction.operands if type(operand) is int)
        if scalar:
            scalar_values.add(instruction.result)
        operands = tuple(_format_operand(operand, scalar) for operand in instruction.operands)
        if instruction.opcode == "relu":
            x, = operands
            operation = f"tl.where({x} < 0.0, 0.0, {x})"
        elif instruction.opcode == "exp":
            x, = operands
            operation = f"libdevice.exp({x})"
        elif instruction.opcode == "div":
            x, y = operands
            operation = f"tl.div_rn({x}, {y})"
        else:
            x, y = operands
            operation = f"{x} {_BINARY[instruction.opcode]} {y}"
        statements.append(f"    v{instruction.result} = {operation}")
    for output, result, shape in zip(outputs, plan.results, plan.output_shapes, strict=True):
        if plan.uses_row_grid and result in scalar_values:
            if tiled_rows:
                statements.append(f"    tl.store({output} + row, tl.reshape(v{result}, ({rows_per_program},)), valid_rows)")
            else:
                statements.append(f"    tl.store({output} + row, v{result})")
            continue
        offset, mask = "idx", "valid"
        if not plan.uses_row_grid and plan.result_shapes and shape != plan.layout.output_shape:
            offset = plan.layout.project(shape)
            mask = plan.layout.store_mask(shape)
        statements.append(f"    tl.store({output} + {offset}, v{result}, {mask})")
    body = "\n".join(statements)
    args = ", ".join(arguments)
    digest = hashlib.sha256(f"{args}\n{body}".encode()).hexdigest()[:20]
    name = f"pointwise_{digest}"
    source = f"@triton.jit(do_not_specialize={runtime_scalars!r})\ndef {name}({args}):\n{body}\n"
    return name, source


def _materialize(name, source):
    # Triton's JIT retrieves the generated function through inspect.getsource.
    filename = f"<project5:{name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    from triton.language.extra.cuda import libdevice

    namespace = {"__name__": __name__, "triton": triton, "tl": tl, "libdevice": libdevice,
                 "_maximum_with_nan": _maximum_with_nan}
    exec(compile(source, filename, "exec", dont_inherit=True), namespace)
    return namespace[name]


def _runtime_supported(tensors, layout=None, symbolic_layout=None, *, dense_permutation=False,
                       strided_layout=None, dynamic_row_input=None):
    if (not supported_inference_context() or torch._C._are_functorch_transforms_active()
            or is_in_torch_dispatch_mode() or torch.overrides._get_current_function_mode_stack()):
        return False
    first = tensors[0]
    grad_enabled = torch.is_grad_enabled()
    if not all(type(tensor) is torch.Tensor
               and _supported_tensor(tensor, require_contiguous=not (dense_permutation or strided_layout))
               and tensor.device == first.device
               and (not grad_enabled or not tensor.requires_grad) for tensor in tensors):
        return False
    if dynamic_row_input is not None:
        row_tensor = tensors[dynamic_row_input]
        if row_tensor.ndim != 2 or row_tensor.shape[0] < 1:
            return False
        rows = row_tensor.shape[0]
        return all(
            tensor.shape == tuple(rows if size is None else size for size in shape)
            and tensor.stride() == _contiguous_strides(tensor.shape)
            for tensor, shape in zip(tensors, layout.input_shapes, strict=True)
        )
    if layout is not None:
        return all(tensor.shape == shape and tensor.stride() == _contiguous_strides(shape)
                   for tensor, shape in zip(tensors, layout.input_shapes, strict=True))
    if strided_layout is not None:
        return all(tensor.shape == strided_layout.shape and tensor.stride() == stride
                   for tensor, stride in zip(tensors, strided_layout.input_strides, strict=True))
    if symbolic_layout is not None:
        return all(
            all(size > 0 for size in tensor.shape)
            and tuple(size != 1 for size in tensor.shape) == axes
            and tensor.stride() == _contiguous_strides(tensor.shape)
            and tensor.numel() <= _MAX_ELEMENTS
            for tensor, axes in zip(tensors, symbolic_layout.input_axes, strict=True)
        )
    if not all(tensor.shape == first.shape for tensor in tensors):
        return False
    elements = first.numel()
    if not 0 < elements <= _MAX_ELEMENTS:
        return False
    strides = first.stride()
    if not all(tensor.stride() == strides for tensor in tensors):
        return False
    if dense_permutation and all(size > 1 for size in first.shape):
        # Equal dense strides let the kernel traverse every operand in physical order.
        axes = sorted(range(first.ndim), key=strides.__getitem__)
    else:
        # Singleton axes can have ambiguous stride order. Require canonical strides.
        axes = range(first.ndim - 1, -1, -1)
    expected_stride = 1
    for axis in axes:
        if strides[axis] != expected_stride:
            return False
        expected_stride *= first.shape[axis]
    return True


def _row_grid_within_index_bounds(rows, width, block, grid, rows_per_program):
    # Cover the logical extent and the largest linear offset in a masked lane.
    padded_rows = grid * rows_per_program
    return (rows * width <= _MAX_ELEMENTS
            and (padded_rows - 1) * width + block - 1 <= _MAX_ELEMENTS)


class PointwiseCodegenBackend:
    """Use as a torch.compile backend with CUDA FP32 inference tensors."""

    def __init__(self, *, schedule=PointwiseSchedule(), capture_compiled=False, static_broadcast=False,
                 row_sum=False, specialize_row_width=True, symbolic_broadcast=False,
                 reciprocal_indexing=False, dense_permutation=False, gapped_strides=False, row_program=False,
                 dynamic_rows=False):
        if symbolic_broadcast and (static_broadcast or row_sum):
            raise ValueError("symbolic broadcasting requires the pointwise path with runtime shapes")
        if reciprocal_indexing and not symbolic_broadcast:
            raise ValueError("reciprocal indexing requires symbolic broadcasting")
        if dense_permutation and (static_broadcast or symbolic_broadcast or row_sum):
            raise ValueError("dense permutation requires the equal-shape pointwise path")
        if gapped_strides and (static_broadcast or symbolic_broadcast or row_sum or dense_permutation):
            raise ValueError("gapped strides require the static equal-shape pointwise path")
        if row_program and (row_sum or symbolic_broadcast or dense_permutation or gapped_strides):
            raise ValueError("row programs require static contiguous shapes")
        if schedule.rows_per_program != 1 and not row_program:
            raise ValueError("rows_per_program requires row_program=True")
        if dynamic_rows and not row_program:
            raise ValueError("dynamic_rows requires row_program=True")
        self.schedule = schedule
        self.capture_compiled = capture_compiled
        self.static_broadcast = static_broadcast
        self.symbolic_broadcast = symbolic_broadcast
        self.reciprocal_indexing = reciprocal_indexing
        self.dense_permutation = dense_permutation
        self.gapped_strides = gapped_strides
        self.row_sum = row_sum
        self.row_program = row_program
        self.dynamic_rows = dynamic_rows
        self.specialize_row_width = specialize_row_width
        self.compiled_kernels = {}
        self.compiled_variants = {}
        self.generated = 0
        self.fallback = 0
        self.runtime_fallback = 0
        self.triton_calls = 0
        self.sources = {}
        self.decisions = []
        self._kernels = {}

    def __call__(self, gm, example_inputs):
        eager = original_forward(gm)
        fx = str(gm.graph)
        schedule = self.schedule
        rows_per_program = schedule.rows_per_program
        try:
            if torch.version.cuda is None or torch.version.hip is not None:
                raise _UnsupportedGraph("expected an NVIDIA CUDA build of PyTorch")
            plan = _analyze(gm, example_inputs, static_broadcast=self.static_broadcast,
                            row_sum=self.row_sum, symbolic_broadcast=self.symbolic_broadcast,
                            dense_permutation=self.dense_permutation, gapped_strides=self.gapped_strides,
                            row_program=self.row_program, dynamic_rows=self.dynamic_rows)
            if plan.uses_row_grid:
                rows, width = plan.layout.output_shape
                sum_block = triton.next_power_of_2(width)
                row_grid = triton.cdiv(rows, rows_per_program) if rows is not None else None
                if rows_per_program > 1 and rows_per_program * sum_block > _MAX_ROW_TILE_ELEMENTS:
                    raise _UnsupportedGraph("row tile exceeds the element limit")
                if rows_per_program > 1 and rows is not None and not _row_grid_within_index_bounds(
                    rows, width, sum_block, row_grid, rows_per_program,
                ):
                    raise _UnsupportedGraph("padded row tile exceeds the index range")
        except _UnsupportedGraph as error:
            self.fallback += 1
            self.decisions.append({"accepted": False, "reason": str(error), "fx": fx})
            return eager

        reciprocal = self.reciprocal_indexing
        name, source = _emit(plan, specialize_row_width=self.specialize_row_width,
                             reciprocal_indexing=reciprocal, rows_per_program=rows_per_program)
        if name not in self._kernels:
            self._kernels[name] = _materialize(name, source)
            self.sources[name] = source
        kernel = self._kernels[name]
        self.generated += 1
        self.decisions.append({
            "accepted": True,
            "name": name,
            "fx": fx,
            "input_positions": list(plan.input_positions),
            "tensor_loads": len(plan.loads),
            "tensor_stores": 1,
            "operations": [instruction.opcode for instruction in plan.instructions],
            "value_ir": plan.trace(),
            "schedule": {"block": schedule.block, "num_warps": schedule.num_warps},
        })
        if plan.uses_row_grid:
            self.decisions[-1]["schedule"].update(
                block=sum_block, specialized_row_width=self.specialize_row_width,
            )
            if rows_per_program > 1:
                self.decisions[-1]["schedule"].update(rows_per_program=rows_per_program, grid=row_grid)
            if plan.dynamic_row_input is not None:
                self.decisions[-1]["schedule"]["dynamic_grid"] = True
        if self.dense_permutation:
            self.decisions[-1]["layout_policy"] = "common_dense_permutation"

        def run(*args):
            tensors = tuple(args[position] for position in plan.input_positions)
            symbolic = plan.symbolic_layout
            if not _runtime_supported(tensors, plan.layout, symbolic,
                                      dense_permutation=self.dense_permutation, strided_layout=plan.strided_layout,
                                      dynamic_row_input=plan.dynamic_row_input):
                self.runtime_fallback += 1
                return eager(*args)
            first = tensors[0]
            extra = ()
            if plan.uses_row_grid:
                output_shape, count = plan.output_shape, rows
                grid, extent, block = row_grid, width, sum_block
                if plan.dynamic_row_input is not None:
                    count = tensors[plan.dynamic_row_input].shape[0]
                    grid = triton.cdiv(count, rows_per_program)
                    if not _row_grid_within_index_bounds(count, width, block, grid, rows_per_program):
                        self.runtime_fallback += 1
                        return eager(*args)
                    output_shape = (count, *plan.output_shape[1:])
                out = torch.empty(output_shape, dtype=first.dtype, device=first.device)
                if rows_per_program > 1:
                    extra = (count,)
            else:
                if symbolic is not None:
                    shape = symbolic.runtime_shape(tensors, plan.loads)
                    if shape is None:
                        self.runtime_fallback += 1
                        return eager(*args)
                    extra = symbolic.runtime_offsets(tensors, plan.loads, shape, reciprocal)
                    out = torch.empty(shape, dtype=first.dtype, device=first.device)
                elif plan.strided_layout is not None:
                    out = torch.empty_strided(plan.strided_layout.shape, plan.strided_layout.output_strides,
                                              dtype=first.dtype, device=first.device)
                elif plan.layout is None:
                    out = torch.empty_like(first)
                else:
                    out = torch.empty(plan.layout.output_shape, dtype=first.dtype, device=first.device)
                extent, block = out.numel(), schedule.block
                grid = triton.cdiv(extent, block)
            inputs = tuple(tensors[index] for index in plan.loads)
            with torch.cuda.device(first.device):
                compiled = kernel[(grid,)](
                    *inputs, out, extent, *extra, BLOCK=block,
                    num_warps=schedule.num_warps, enable_fp_fusion=False,
                )
            if self.capture_compiled:
                self.compiled_kernels[(name, schedule)] = compiled
                self.compiled_variants[(name, compiled.hash)] = compiled
            self.triton_calls += 1
            return (out,)

        return run
