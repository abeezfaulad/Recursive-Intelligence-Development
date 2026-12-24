"""Validated first-order custom derivative registration for RID v3.

Custom derivative rules return RID Tensor objects, never internal scratch
buffers. Higher-order custom derivatives are intentionally not advertised.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import wraps

from .autograd import record_operation
from .tensor import Tensor, _Float64Workspace

VJP = Callable[[Tensor, tuple[Tensor, ...], Tensor], tuple[Tensor | None, ...]]
JVP = Callable[[tuple[Tensor | None, ...], tuple[Tensor, ...], Tensor], Tensor]


def custom_op(
    *, vjp: VJP, jvp: JVP | None = None, name: str | None = None,
):
    """Decorate a Tensor function with checked first-order VJP/JVP rules.

    The VJP receives (upstream_gradient, inputs, output) and returns one
    Tensor-or-None per input. The JVP receives (input_tangents, inputs,
    output) and returns one Tensor. Rules must not mutate their inputs.
    """
    if not callable(vjp):
        raise TypeError("custom_op vjp must be callable")
    if jvp is not None and not callable(jvp):
        raise TypeError("custom_op jvp must be callable or None")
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
                    upstream_tensor = Tensor.from_flat(
                        upstream, output.shape, engine=engine,
                    )
                    gradients = vjp(upstream_tensor, tuple(inputs), output)
                    if not isinstance(gradients, tuple) or len(gradients) != len(inputs):
                        raise RuntimeError(
                            f"{operation_name} VJP must return one Tensor or None per input"
                        )
                    packed = []
                    try:
                        for index, (parent, gradient) in enumerate(zip(inputs, gradients, strict=True)):
                            if not parent.requires_grad:
                                if gradient is not None:
                                    raise RuntimeError(
                                        f"{operation_name} VJP returned a gradient for non-grad input {index}"
                                    )
                                packed.append(None)
                                continue
                            if not isinstance(gradient, Tensor):
                                raise RuntimeError(
                                    f"{operation_name} VJP must return a Tensor for grad input {index}"
                                )
                            if (gradient.shape != parent.shape or gradient.engine is not engine
                                    or gradient.dtype is not parent.dtype):
                                raise RuntimeError(
                                    f"{operation_name} VJP gradient {index} has invalid shape, engine, or dtype"
                                )
                            packed.append(_Float64Workspace.from_values(
                                engine, gradient.numel,
                                (gradient._read_flat(i) for i in range(gradient.numel)),
                            ))
                        return tuple(packed)
                    except BaseException:
                        for workspace in packed:
                            if workspace is not None:
                                workspace.release()
                        raise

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
                        raise RuntimeError(f"{operation_name} JVP result has invalid shape, engine, or dtype")
                    return _Float64Workspace.from_values(
                        engine, result.numel,
                        (result._read_flat(i) for i in range(result.numel)),
                    )

                record_operation(
                    output, tuple(inputs), packed_vjp,
                    packed_jvp if jvp is not None else None,
                )
            return output

        return wrapped
    return decorate
