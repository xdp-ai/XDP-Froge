"""PyTorch-like Tensor wrapper over `mymodel._C.Tensor`."""

from . import _backend as _C


class Tensor:
    def __init__(self, inner):
        self._inner = inner

    @property
    def shape(self):
        return tuple(self._inner.shape)

    @property
    def dtype(self) -> str:
        return self._inner.dtype

    def to(self, *, dtype: str = None, device: str = None) -> "Tensor":
        t = self._inner
        if dtype is not None:
            t = t.to_dtype(dtype)
        if device is not None:
            t = t.to_device(device)
        return Tensor(t)

    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return Tensor(self._inner.reshape(list(shape)))

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        return Tensor(self._inner.transpose(dim0, dim1))

    def silu(self) -> "Tensor":
        return Tensor(self._inner.silu())

    def gelu(self) -> "Tensor":
        return Tensor(self._inner.gelu())

    def softmax(self) -> "Tensor":
        return Tensor(self._inner.softmax_last_dim())

    def mean(self) -> "Tensor":
        return Tensor(self._inner.mean_all())

    def item(self) -> float:
        return self._inner.item()

    def tolist(self):
        return self._inner.to_list()

    def __add__(self, other: "Tensor") -> "Tensor":
        return Tensor(self._inner.add(other._inner))

    def __sub__(self, other: "Tensor") -> "Tensor":
        return Tensor(self._inner.sub(other._inner))

    def __mul__(self, other: "Tensor") -> "Tensor":
        return Tensor(self._inner.mul(other._inner))

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return Tensor(self._inner.matmul(other._inner))

    def __repr__(self) -> str:
        return repr(self._inner)


def zeros(shape, dtype: str = "f32", device: str = "cpu") -> Tensor:
    if _C is None:
        raise RuntimeError("Rust backend not available; Tensor ops require the compiled _backend module")
    return Tensor(_C.Tensor.zeros(list(shape), dtype, device))


def ones(shape, dtype: str = "f32", device: str = "cpu") -> Tensor:
    if _C is None:
        raise RuntimeError("Rust backend not available; Tensor ops require the compiled _backend module")
    return Tensor(_C.Tensor.ones(list(shape), dtype, device))


def randn(shape, mean: float = 0.0, std: float = 1.0, device: str = "cpu") -> Tensor:
    if _C is None:
        raise RuntimeError("Rust backend not available; Tensor ops require the compiled _backend module")
    return Tensor(_C.Tensor.randn(list(shape), mean, std, device))


def tensor(data, shape, dtype: str = "f32", device: str = "cpu") -> Tensor:
    if _C is None:
        raise RuntimeError("Rust backend not available; Tensor ops require the compiled _backend module")
    if dtype == "u32":
        return Tensor(_C.Tensor.from_u32(list(data), list(shape), device))
    return Tensor(_C.Tensor.from_f32(list(data), list(shape), device))


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    if _C is None:
        raise RuntimeError("Rust backend not available; Tensor ops require the compiled _backend module")
    return Tensor(_C.Tensor.cross_entropy(logits._inner, targets._inner))
