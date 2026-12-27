def choose_dtype(cuda_available, capability_major=None):
    """bf16 only on compute capability >= 8 (Ampere and newer); fp16 on other CUDA GPUs; fp32 on CPU."""
    if not cuda_available:
        return "fp32"
    if capability_major is not None and capability_major >= 8:
        return "bf16"
    return "fp16"


def choose_attn(has_sdpa):
    return "sdpa" if has_sdpa else "eager"


def detect():
    try:
        import torch
    except ImportError:
        return {"cuda": False, "dtype": "fp32", "attn_impl": "eager", "device": "cpu"}
    cuda = torch.cuda.is_available()
    major = torch.cuda.get_device_capability(0)[0] if cuda else None
    return {"cuda": cuda, "dtype": choose_dtype(cuda, major), "attn_impl": choose_attn(hasattr(torch.nn.functional, "scaled_dot_product_attention")),
            "device": "cuda" if cuda else "cpu"}
