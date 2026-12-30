"""Automatic modality detection and lightweight loaders for multimodal datasets.

Supported modalities:
- `text`:  .txt, .jsonl, .json, .csv, .parquet, .bin
- `image`: .png, .jpg, .jpeg, .webp, .bmp
- `video`: .mp4, .mkv, .avi, .mov, .webm
- `audio`: .wav, .mp3, .flac, .ogg, .m4a
- `3d`:    .obj, .stl, .ply, .glb, .gltf, .off
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List

MODALITY_EXTENSIONS: Dict[str, tuple[str, ...]] = {
    "text": (".txt", ".jsonl", ".json", ".csv", ".parquet", ".bin"),
    "image": (".png", ".jpg", ".jpeg", ".webp", ".bmp"),
    "video": (".mp4", ".mkv", ".avi", ".mov", ".webm"),
    "audio": (".wav", ".mp3", ".flac", ".ogg", ".m4a"),
    "3d": (".obj", ".stl", ".ply", ".glb", ".gltf", ".off"),
}

_EXT_TO_MODALITY: Dict[str, str] = {
    ext: mod for mod, exts in MODALITY_EXTENSIONS.items() for ext in exts
}


def detect_modality(path: str | Path) -> str:
    """Detect the data modality from a file path extension. Returns `'unknown'` if unrecognized."""
    ext = Path(path).suffix.lower()
    return _EXT_TO_MODALITY.get(ext, "unknown")


def scan_multimodal_dir(directory: str | Path) -> Dict[str, List[str]]:
    """Recursively scan a directory and group files by detected modality."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    grouped: Dict[str, List[str]] = defaultdict(list)
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        modality = detect_modality(item)
        if modality != "unknown":
            grouped[modality].append(str(item))
    return dict(grouped)


def load_audio_waveform(path: str | Path):
    """Load an audio file as `(waveform, sample_rate)` using `soundfile` (optional dependency)."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError(
            "Audio loading requires `soundfile`. Install with: pip install soundfile"
        ) from exc
    return sf.read(str(path), dtype="float32")


def load_3d_mesh_info(path: str | Path) -> dict:
    """Load basic geometry stats for a 3D mesh file using `trimesh` (optional dependency)."""
    try:
        import trimesh
    except ImportError as exc:
        raise ImportError(
            "3D model loading requires `trimesh`. Install with: pip install trimesh"
        ) from exc
    mesh = trimesh.load(str(path), force="mesh")
    return {
        "path": str(path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": mesh.bounds.tolist(),
    }
