from abc import ABC, abstractmethod


class ModelBackend(ABC):
    def __init__(self, profile):
        self.profile = profile

    @abstractmethod
    def prepare(self, model_dir):
        """Load tokenizer and model with the profile's dtype and attention implementation."""

    @abstractmethod
    def train(self, model_dir, data_path, out_dir, steps, val_path=None):
        """Train a LoRA adapter. Returns the adapter directory."""

    @abstractmethod
    def merge(self, base_dir, adapter_dir, out_dir):
        """Merge the adapter into the base weights. Returns the merged directory."""

    @abstractmethod
    def export(self, merged_dir, out_dir):
        """Copy the merged model and tokenizer to out_dir. Returns out_dir."""
