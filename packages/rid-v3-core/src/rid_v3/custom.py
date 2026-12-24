"""Validated custom derivative registration for RID v3.

Custom operations may provide a Tensor-valued differentiable VJP in addition
to their packed first-order VJP/JVP. Higher-order rules must be composed from
RID Tensor operations.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import wraps

from .autograd import record_operation
from .tensor import Tensor, _Float64Workspace

VJP = Callable[[Tensor, tuple[Tensor, ...], Tensor], tuple[Tensor | None, ...]]
JVP = Callable[[tuple[Tensor | None, ...], tuple[Tensor, ...], Tensor], Tensor]
DifferentiableJVP = Callable[[tuple[Tensor | None, ...], tuple[Tensor, ...], Tensor], Tensor]


def _validate_vjp_result(operation_name, gradients, inputs, engine):
    if not isinstance(gradients, tuple) or len(gradients) != len(inputs):
        raise RuntimeError(
            f"{operation_name} VJP must return one Tensor or None per input"
        )
    checked = []
    for index, (parent, gradient) in enumerate(zip(inputs, gradients, strict=True)):
        if not parent.requires_grad:
            if gradient is not None:
                raise RuntimeError(
                    f"{operation_name} VJP returned a gradient for non-grad input {index}"
                )
            checked.append(None)
            continue
        if not isinstance(gradient, Tensor):
            raise RuntimeError(
                f"{operation_name} VJP must return a Tensor for grad input {index}"
            )
        if (
            gradient.shape != parent.shape
            or gradient.engine is not engine
            or gradient.dtype is not parent.dtype
        ):
            raise RuntimeError(
                f"{operation_name} VJP gradient {index} has invalid shape, engine, or dtype"
            )
        checked.append(gradient)
    return tuple(checked)


def custom_op(*, vjp: VJP, jvp: JVP | None = None,
              differentiable_vjp: VJP | None = None,
              differentiable_jvp: DifferentiableJVP | None = None,
              name: str | None = None):
    """Register checked VJP/JVP rules and an optional graph-building VJP.

    The differentiable VJP receives (upstream, inputs, output), exactly like
    the packed VJP, but returns RID Tensor expressions so derivatives of the
    custom derivative can be recorded. Omitting it preserves first-order-only
    behavior and remains fail-closed under grad(create_graph=True).
    """
    if not callable(vjp):
        raise TypeError("custom_op vjp must be callable")
    if jvp is not None and not callable(jvp):
        raise TypeError("custom_op jvp must be callable or None")
    if differentiable_vjp is not None and not callable(differentiable_vjp):
        raise TypeError("custom_op differentiable_vjp must be callable or None")
    if differentiable_jvp is not None and not callable(differentiable_jvp):
        raise TypeError("custom_op differentiable_jvp must be callable or None")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("custom_op name must be a non-empty string")

    def decorate(function):
        operation_name = name or function.__name__

        @wraps(function)
        def wrapped(*inputs, **kwargs):
            if not inputs or any(not isinstance(item, Tensor) for item in inputs):
                raise TypeError(f"{operation_name} inputs must be positional Tensors")
            if any(isinstance(value, Tensor) for value in kwargs.values()):
                raise TypeError(f"{operation_name} Tensor inputs must be passed positionally")
            engine = inputs[0].engine
            if any(item.engine is not engine for item in inputs):
                raise ValueError(f"{operation_name} inputs must share one TensorEngine")
            output = function(*inputs, **kwargs)
            if not isinstance(output, Tensor):
                raise TypeError(f"{operation_name} forward function must return a Tensor")
            if output.engine is not engine:
                raise ValueError(f"{operation_name} output must use the input TensorEngine")
            if any(output is item for item in inputs):
                raise ValueError(f"{operation_name} must return a new Tensor, not an input alias")
            if output.requires_grad:
                def packed_vjp(upstream):
                    upstream_tensor = Tensor.from_flat(upstream, output.shape, engine=engine)
                    gradients = _validate_vjp_result(
                        operation_name, vjp(upstream_tensor, tuple(inputs), output),
                        tuple(inputs), engine,
                    )
                    packed = []
                    try:
                        for gradient in gradients:
                            packed.append(
                                None if gradient is None else
                                _Float64Workspace.from_values(
                                    engine, gradient.numel,
                                    (gradient._read_flat(i) for i in range(gradient.numel)),
                                )
                            )
                        return tuple(packed)
                    except BaseException:
                        for workspace in packed:
                            if workspace is not None:
                                workspace.release()
                        raise

                def graph_vjp(upstream):
                    return _validate_vjp_result(
                        operation_name,
                        differentiable_vjp(upstream, tuple(inputs), output),
                        tuple(inputs), engine,
                    )

                def packed_jvp(tangents):
                    if jvp is None:
                        raise RuntimeError(
                            f"{operation_name} has no JVP rule; forward-mode differentiation is unsupported"
                        )
                    tangent_tensors = tuple(
                        None if tangent is None else Tensor.from_flat(
                            tangent, parent.shape, engine=engine,
                        )
                        for parent, tangent in zip(inputs, tangents, strict=True)
                    )
                    result = jvp(tangent_tensors, tuple(inputs), output)
                    if not isinstance(result, Tensor):
                        raise RuntimeError(f"{operation_name} JVP must return a Tensor")
                    if (result.shape != output.shape or result.engine is not engine
                            or result.dtype is not output.dtype):
                        raise RuntimeError(
                            f"{operation_name} JVP result has invalid shape, engine, or dtype"
                        )
                    return _Float64Workspace.from_values(
                        engine, result.numel,
                        (result._read_flat(i) for i in range(result.numel)),
                    )

                def graph_jvp(tangent_tensors):
                    if differentiable_jvp is None:
                        raise RuntimeError(
                            f"{operation_name} has no differentiable JVP rule"
                        )
                    result = differentiable_jvp(
                        tangent_tensors, tuple(inputs), output
                    )
                    if not isinstance(result, Tensor):
                        raise RuntimeError(
                            f"{operation_name} differentiable JVP must return a Tensor"
                        )
                    if (result.shape != output.shape or result.engine is not engine
                            or result.dtype is not output.dtype):
                        raise RuntimeError(
                            f"{operation_name} differentiable JVP has invalid shape, engine, or dtype"
                        )
                    return result

                record_operation(
                    output, tuple(inputs), packed_vjp,
                    packed_jvp if jvp is not None else None,
                    differentiable_vjp=(
                        graph_vjp if differentiable_vjp is not None else None
                    ),
                    differentiable_jvp=(
                        graph_jvp if differentiable_jvp is not None else None
                    ),
                )
            return output
        return wrapped
    return decorate
