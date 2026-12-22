"""Exact public GGUF and VAE files. Sizes are rounded decimal GB on disk."""

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class File:
    repo: str
    filename: str
    gb: float
    sha256: str

    def present(self, root):
        path = root / self.filename
        return path.is_file() and path.stat().st_size > 0

    def verify(self, candidate):
        with candidate.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {candidate}. Move it aside and retry fetch.")

    def fetch(self, root: Path) -> None:
        path = root / self.filename
        candidate = path
        if not path.exists():
            from huggingface_hub import hf_hub_download

            try:
                candidate = Path(hf_hub_download(self.repo, self.filename, local_dir=root / ".incoming"))
            except Exception as exc:
                raise RuntimeError(f"Could not download {self.filename}: {exc}") from exc
        self.verify(candidate)
        if candidate != path:
            path.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(path)
        print(f"Verified {path}")


KLEIN4 = File(
    "unsloth/FLUX.2-klein-4B-GGUF",
    "flux-2-klein-4b-Q4_K_M.gguf",
    2.6,
    "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15",
)
KLEIN5 = File(
    "unsloth/FLUX.2-klein-4B-GGUF",
    "flux-2-klein-4b-Q5_K_M.gguf",
    3.07,
    "58c01c75fee2272eadb127f53e26dd05a5a8e7f812e37c36fa44603301f91e54",
)
QWEN = File(
    "unsloth/Qwen3-4B-GGUF",
    "Qwen3-4B-Q4_K_M.gguf",
    2.5,
    "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
)
FLUX2_VAE = File(
    "Comfy-Org/Flux-2-Klein-4B",
    "split_files/vae/flux2-vae.safetensors",
    0.336,
    "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
)


@dataclass(frozen=True)
class Model:
    diffusion: File
    encoder: File
    vae: File
    steps: int
    cfg: float
    editing: bool

    def __post_init__(self):
        if not self.editing:
            raise ValueError("Every image model must support native instruction editing")

    @property
    def files(self) -> tuple[File, File, File]:
        return self.diffusion, self.encoder, self.vae


MODELS = {
    "klein-q4": Model(KLEIN4, QWEN, FLUX2_VAE, 4, 1.0, editing=True),
    "klein-q5": Model(KLEIN5, QWEN, FLUX2_VAE, 4, 1.0, editing=True),
}
