"""Model backends. All run locally with open weights, so a run costs nothing.

Each backend exposes ``name`` and ``generate``. Heavy libraries (``torch``,
``transformers``, ``librosa``) are imported only when a backend is created; install
them with ``pip install "prosodic_transcription[bench]"``.
"""

from __future__ import annotations

from typing import Any, Protocol

__all__ = ["AudioModel", "Qwen2AudioModel", "TextModel", "TransformersTextModel"]

_MISSING = 'Model backends need the "bench" extra: pip install "prosodic_transcription[bench]"'


class TextModel(Protocol):
    """A model that answers a text prompt."""

    name: str

    def generate(self, prompt: str) -> str: ...


class AudioModel(Protocol):
    """A model that answers a text prompt about an audio file."""

    name: str

    def generate(self, prompt: str, audio_path: str) -> str: ...


class TransformersTextModel:
    """Instruction-tuned text model from the Hugging Face Hub, decoded greedily."""

    def __init__(self, model_id: str, *, max_new_tokens: int = 8, load_in_4bit: bool = False):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(_MISSING) from exc
        self.name = model_id
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            kwargs["device_map"] = {"": 0}  # 4-bit layers cannot be offloaded to the CPU
        self._model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self._max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self._model.device)
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class Qwen2AudioModel:
    """Qwen2-Audio-7B-Instruct, an open audio-native model, decoded greedily."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2-Audio-7B-Instruct",
        *,
        max_new_tokens: int = 8,
        load_in_4bit: bool = True,
    ):
        try:
            import librosa
            import torch
            from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        except ImportError as exc:
            raise ImportError(_MISSING) from exc
        self.name = model_id
        self._torch = torch
        self._librosa = librosa
        self._processor = AutoProcessor.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            kwargs["device_map"] = {"": 0}  # 4-bit layers cannot be offloaded to the CPU
        self._model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, **kwargs)
        self._max_new_tokens = max_new_tokens

    def generate(self, prompt: str, audio_path: str) -> str:
        rate = self._processor.feature_extractor.sampling_rate
        audio, _ = self._librosa.load(audio_path, sr=rate)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": audio_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        inputs = self._processor(
            text=text, audio=[audio], sampling_rate=rate, return_tensors="pt", padding=True
        ).to(self._model.device)
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens, do_sample=False
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        return self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
