"""Architecture-agnostic `AutoModel` loader backed by Rust `ModelRegistry`."""

from . import _backend as _C
from .tensor import Tensor


def supported_model_types():
    if _C is None:
        return ["llama", "mistral", "qwen2"]
    return list(_C.supported_model_types())


class CausalLM:
    def __init__(self, inner):
        self._inner = inner

    @property
    def model_type(self) -> str:
        return self._inner.model_type

    @property
    def num_layers(self) -> int:
        return self._inner.num_layers

    @property
    def hidden_size(self) -> int:
        return self._inner.hidden_size

    def __call__(self, input_ids: Tensor) -> Tensor:
        return self.forward(input_ids)

    def forward(self, input_ids: Tensor) -> Tensor:
        return Tensor(self._inner.forward(input_ids._inner))

    def generate_ids(self, prompt_ids, max_new_tokens: int = 64, eos_token_id=None):
        return list(self._inner.generate_ids(list(prompt_ids), max_new_tokens, eos_token_id))

    def generate_ids_sampled(
        self,
        prompt_ids,
        max_new_tokens: int = 64,
        eos_token_id=None,
        temperature: float = 1.0,
        top_p: float = 0.9,
        seed: int = 0,
    ):
        return list(
            self._inner.generate_ids_sampled(
                list(prompt_ids),
                max_new_tokens,
                eos_token_id,
                temperature,
                top_p,
                seed,
            )
        )

    def inject_lora(self, targets, r: int = 8, alpha: float = 16.0, dropout: float = 0.0) -> int:
        return self._inner.inject_lora(list(targets), r, alpha, dropout)

    def merge_lora(self) -> None:
        self._inner.merge_lora()

    def expand_layers(self, add_layers: int = 1) -> int:
        return self._inner.expand_layers(add_layers)

    def merge_and_grow(self, add_layers: int = 1) -> int:
        return self._inner.merge_and_grow(add_layers)

    def save_safetensors(self, path: str) -> None:
        self._inner.save_safetensors(str(path))

    def save_lora_safetensors(self, path: str) -> None:
        self._inner.save_lora_safetensors(str(path))

    def load_lora_safetensors(self, path: str) -> int:
        return self._inner.load_lora_safetensors(str(path))

    def init_adamw(self, lr: float = 1e-4, weight_decay: float = 0.01) -> int:
        return self._inner.init_adamw(lr, weight_decay)

    def train_step(self, input_ids: Tensor, targets: Tensor, lr: float) -> float:
        return self._inner.train_step(input_ids._inner, targets._inner, lr)

    def grpo_step(self, prompts, completions, advantages, lr=1e-5, kl_beta=0.02) -> float:
        return self._inner.grpo_step(
            [list(prompt) for prompt in prompts],
            [list(completion) for completion in completions],
            list(advantages),
            lr,
            kl_beta,
        )

    def save_optimizer_state(self, path: str) -> None:
        self._inner.save_optimizer_state(str(path))

    def load_optimizer_state(self, path: str) -> None:
        self._inner.load_optimizer_state(str(path))

    def save_scaler_state(self, path: str) -> None:
        self._inner.save_scaler_state(str(path))

    def load_scaler_state(self, path: str) -> None:
        self._inner.load_scaler_state(str(path))

    def scaler_state_json(self) -> str:
        return self._inner.scaler_state_json()

    def load_scaler_state_json(self, state: str) -> None:
        self._inner.load_scaler_state_json(state)


class AutoModel:
    @staticmethod
    def from_pretrained(model_dir: str, dtype: str = "f16", device: str = "cpu") -> CausalLM:
        if _C is None:
            raise RuntimeError("Rust backend not available; cannot load model")
        return CausalLM(_C.Model.load(str(model_dir), dtype, device))
