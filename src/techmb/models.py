"""VLM wrappers. One image + one prompt in, one string out.

    vlm = build_model("Qwen3.5-4B", device="cuda")
    text = vlm.generate(image, prompt)

Zero-shot, greedy, nothing cached between questions (paper section 4). Chat
templates are left as they ship. docs/code-notes.md#model-loading
"""
import pathlib
from dataclasses import dataclass
from typing import Optional, Union

import torch
from PIL import Image

# A stop bound, not a decoding parameter: the HF repos ship no generation
# length, and transformers then falls back to max_length=20.
MAX_NEW_TOKENS = 2048

WEIGHTS_DIR = pathlib.Path(__file__).resolve().parents[2] / "weights"

# name -> (hf id, local weights dir, wrapper kind, arm)
#
# Qwen3.5-4B and Gemma-4-E2B are the supported pair (README). The rest are kept
# so the committed cross-model tables in results/ still render.
MODELS = {
    "Qwen3.5-4B":     ("Qwen/Qwen3.5-4B",
                       "Qwen3.5-4B", "transformers", "scale"),
    "Gemma-4-E2B":    ("google/gemma-4-E2B-it",
                       "gemma-4-E2B-it", "transformers", "scale"),
    "SmolVLM2":       ("HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                       "SmolVLM2-2.2B-Instruct", "transformers", "reproduction"),
    "InternVL2.5-8B": ("OpenGVLab/InternVL2_5-8B",
                       "InternVL2_5-8B", "internvl", "reproduction"),
    "InternVL2-4B":   ("OpenGVLab/InternVL2-4B",
                       "InternVL2-4B", "internvl", "reproduction"),
    "Qwen3.6-27B":    ("Qwen/Qwen3.6-27B",
                       "Qwen3.6-27B", "transformers", "scale"),
    "Gemma-4-31B":    ("google/gemma-4-31b-it",
                       "gemma-4-31b-it", "transformers", "scale"),
}

ARM = {name: spec[3] for name, spec in MODELS.items()}


def weights_path(name: str) -> pathlib.Path:
    """Local snapshot if present, else the hub id. Weights are pinned in
    models.lock.yaml; loading from disk keeps remote code editable."""
    _, local, _, _ = MODELS[name]
    p = WEIGHTS_DIR / local
    return p if p.is_dir() else MODELS[name][0]


@dataclass
class GenConfig:
    max_new_tokens: int = MAX_NEW_TOKENS
    do_sample: bool = False


class VLM:
    """Common interface: one image + one prompt in, one string out."""

    name: str
    hf_id: str

    def generate(self, image: Image.Image, prompt: str) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name} ({self.hf_id})>"


class TransformersVLM(VLM):
    """Any model transformers exposes as image-text-to-text with a chat template."""

    def __init__(self, name: str, hf_id: str,
                 source: Union[str, pathlib.Path], device: str = "cuda",
                 gen: Optional[GenConfig] = None,
                 enable_thinking: Optional[bool] = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name, self.hf_id = name, hf_id
        self.gen = gen or GenConfig()
        self._device = device
        # None -> the template's own mode; False -> thinking off.
        self.enable_thinking = enable_thinking
        src = str(source)
        self._processor = AutoProcessor.from_pretrained(src)
        # Left padding is required for batched decoder-only generation.
        if getattr(self._processor, "tokenizer", None) is not None:
            self._processor.tokenizer.padding_side = "left"
        # No device_map="auto" -- it offloads to CPU on a tight fit and turns an
        # OOM into a 10x slowdown. docs/code-notes.md#model-loading
        self._model = AutoModelForImageTextToText.from_pretrained(
            src, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True).to(device).eval()

    def _template_kwargs(self) -> dict:
        return {} if self.enable_thinking is None else {
            "enable_thinking": self.enable_thinking}

    @torch.no_grad()
    def generate(self, image: Image.Image, prompt: str) -> str:
        return self.generate_batch([image], [prompt])[0]

    @torch.no_grad()
    def generate_batch(self, images: list, prompts: list) -> list:
        conversations = [[{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": p},
        ]}] for img, p in zip(images, prompts)]
        inputs = self._processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
            **self._template_kwargs()).to(self._device)
        out = self._model.generate(**inputs,
                                   max_new_tokens=self.gen.max_new_tokens,
                                   do_sample=self.gen.do_sample)
        new = out[:, inputs["input_ids"].shape[1]:]     # slice the shared prompt
        return [self._processor.decode(row, skip_special_tokens=True).strip()
                for row in new]


class InternVLModel(VLM):
    """InternVL2.5 via its own remote code. docs/code-notes.md#internvl-tiling"""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, name: str, hf_id: str,
                 source: Union[str, pathlib.Path], device: str = "cuda",
                 gen: Optional[GenConfig] = None, max_tiles: int = 12):
        from transformers import AutoModel, AutoTokenizer

        self.name, self.hf_id = name, hf_id
        self.gen = gen or GenConfig()
        self._device = device
        self.max_tiles = max_tiles
        src = str(source)
        self._tokenizer = AutoTokenizer.from_pretrained(
            src, trust_remote_code=True, use_fast=False)
        self._model = AutoModel.from_pretrained(
            src, torch_dtype=torch.bfloat16, trust_remote_code=True,
            low_cpu_mem_usage=True).to(device).eval()

    def _transform(self, size: int):
        import torchvision.transforms as T
        return T.Compose([
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(self.IMAGENET_MEAN, self.IMAGENET_STD),
        ])

    def _tile(self, image: Image.Image, size: int = 448):
        """Pick the aspect ratio closest to the image's, split into that many
        size x size tiles, prepend a thumbnail of the whole drawing."""
        w, h = image.size
        ar = w / h
        best, best_diff, best_area = (1, 1), float("inf"), 0
        for n in range(1, self.max_tiles + 1):
            for i in range(1, n + 1):
                if n % i:
                    continue
                j = n // i
                diff = abs(ar - i / j)
                area = i * j * size * size
                if diff < best_diff or (diff == best_diff and area > best_area):
                    best, best_diff, best_area = (i, j), diff, area
        cols, rows = best

        resized = image.resize((size * cols, size * rows))
        tiles = [resized.crop((c * size, r * size, (c + 1) * size, (r + 1) * size))
                 for r in range(rows) for c in range(cols)]
        if len(tiles) > 1:
            tiles.append(image.resize((size, size)))   # global thumbnail

        tf = self._transform(size)
        return torch.stack([tf(t) for t in tiles])

    @torch.no_grad()
    def generate(self, image: Image.Image, prompt: str) -> str:
        pixel_values = self._tile(image).to(torch.bfloat16).to(self._device)
        cfg = dict(max_new_tokens=self.gen.max_new_tokens,
                   do_sample=self.gen.do_sample)
        return self._model.chat(self._tokenizer, pixel_values,
                                "<image>\n" + prompt, cfg).strip()

    @torch.no_grad()
    def generate_batch(self, images: list, prompts: list) -> list:
        # batch_chat takes every row's tiles concatenated plus num_patches_list,
        # so mixed tile counts cost no padding.
        tiles = [self._tile(img) for img in images]
        num_patches_list = [t.shape[0] for t in tiles]
        pixel_values = torch.cat(tiles, dim=0).to(torch.bfloat16).to(self._device)
        cfg = dict(max_new_tokens=self.gen.max_new_tokens,
                   do_sample=self.gen.do_sample)
        responses = self._model.batch_chat(
            self._tokenizer, pixel_values, ["<image>\n" + p for p in prompts],
            cfg, num_patches_list=num_patches_list)
        return [r.strip() for r in responses]


def build_model(name: str, device: str = "cuda",
                gen: Optional[GenConfig] = None,
                enable_thinking: Optional[bool] = None,
                max_tiles: Optional[int] = None,
                model_dir: Optional[Union[str, pathlib.Path]] = None) -> VLM:
    # Inapplicable flags raise rather than being ignored: an ignored flag files
    # a run as an arm it never was. docs/code-notes.md#internvl-tiling
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; expected one of {sorted(MODELS)}")
    hf_id, _, kind, _ = MODELS[name]
    source = weights_path(name)
    if kind == "internvl":
        if enable_thinking is not None:
            raise ValueError(f"{name!r} has no <think> tag in its chat template "
                             "-- --no-think does not apply to internvl models.")
        if model_dir is not None:
            raise ValueError(f"{name!r} loads through InternVL's own remote-code "
                             "path -- --model-dir does not apply.")
        # Below 1 the tiling loop never runs and the drawing silently collapses
        # to a single 448px tile.
        if max_tiles is not None and max_tiles < 1:
            raise ValueError(f"max_tiles must be >= 1, got {max_tiles}")
        mt = 12 if max_tiles is None else max_tiles
        return InternVLModel(name, hf_id, source, device=device, gen=gen,
                             max_tiles=mt)
    if max_tiles is not None:
        raise ValueError(f"{name!r} does not use InternVL tiling "
                         "-- --max-tiles does not apply.")
    if model_dir is not None:
        source = model_dir
    return TransformersVLM(name, hf_id, source, device=device, gen=gen,
                           enable_thinking=enable_thinking)
