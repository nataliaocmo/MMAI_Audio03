"""Qwen3-ASR inference and named-entity context helpers."""

from typing import Any, Optional, Tuple

import numpy as np
import torch
from transformers import AutoProcessor

MODEL_NAME = "Qwen/Qwen3-ASR-1.7B-hf"


def load_asr_model(
    model_name: str = MODEL_NAME, device: str = "cuda"
) -> Tuple[Any, Any]:
    """Load the Qwen3-ASR processor and model, supporting CPU-only inference.

    Also supports a local PEFT LoRA adapter directory (containing adapter_config.json).
    In that case, set ase_model in the config or pass ase_model::adapter_path
    as model_name is not supported; instead pass the adapter path as model_name and
    provide base_model via the QWEN_ASR_BASE_MODEL env var, or place adapter_config.json
    next to the adapter (PEFT standard) so the base model is resolved automatically.
    """
    try:
        from transformers import AutoModelForMultimodalLM
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3-ASR requires a Transformers version that provides "
            "AutoModelForMultimodalLM; the workshop uses transformers>=5.13.0."
        ) from exc

    import os, json
    adapter_config = os.path.join(model_name, "adapter_config.json") if os.path.isdir(model_name) else None
    is_adapter = adapter_config is not None and os.path.exists(adapter_config)

    if is_adapter:
        with open(adapter_config, encoding="utf-8") as fh:
            base_model = json.load(fh).get("base_model_name_or_path") or os.environ.get("QWEN_ASR_BASE_MODEL")
        if not base_model:
            raise ValueError(
                f"Adapter at {model_name} has no base_model_name_or_path; set QWEN_ASR_BASE_MODEL."
            )
        from peft import PeftModel
        processor = AutoProcessor.from_pretrained(model_name)
        load_kwargs = {"device_map": "cpu"} if device.lower() == "cpu" else {"device_map": "auto"}
        model = AutoModelForMultimodalLM.from_pretrained(base_model, **load_kwargs)
        model = PeftModel.from_pretrained(model, model_name)
        # Keep as adapter (no merge) for faithful eval; merge for deployment via scripts/merge_lora_adapter.py
    else:
        processor = AutoProcessor.from_pretrained(model_name)
        if device.lower() == "cpu":
            model = AutoModelForMultimodalLM.from_pretrained(model_name)
            model = model.to("cpu")
        else:
            model = AutoModelForMultimodalLM.from_pretrained(
                model_name, device_map="auto"
            )
    model.eval()
    return processor, model


def transcribe_sample(
    audio_array: np.ndarray,
    sampling_rate: int,
    processor: Any,
    model: Any,
    language: str = "en",
    prompt: Optional[str] = None,
    max_new_tokens: int = 256,
) -> str:
    """Transcribe one waveform using the Qwen3-ASR request pattern."""
    audio = np.asarray(audio_array, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    target_sr = getattr(
        getattr(processor, "feature_extractor", None), "sampling_rate", 16000
    )
    if int(sampling_rate) != target_sr:
        import librosa

        audio = librosa.resample(
            audio, orig_sr=int(sampling_rate), target_sr=target_sr
        )

    kwargs = {"audio": audio}
    if prompt:
        kwargs["prompt"] = prompt
    if language:
        kwargs["language"] = language

    inputs = processor.apply_transcription_request(**kwargs).to(
        model.device, model.dtype
    )
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    return processor.decode(
        generated_ids, return_format="transcription_only"
    )[0].strip()


def load_spacy_model() -> Any:
    """Load the English transformer NER model, falling back to the small model."""
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "Entity-conditioned evaluation requires spaCy and an English model "
            "(en_core_web_trf or en_core_web_sm)."
        ) from exc

    try:
        return spacy.load("en_core_web_trf")
    except OSError:
        try:
            return spacy.load("en_core_web_sm")
        except OSError as exc:
            raise RuntimeError(
                "Install en_core_web_trf or en_core_web_sm to run entity-conditioned "
                "evaluation."
            ) from exc


def extract_entities(text: str, nlp: Any) -> Optional[str]:
    """Return unique named entities in source order, or None when absent."""
    seen = set()
    entities = []
    for entity in nlp(text).ents:
        if entity.text not in seen:
            entities.append(entity.text)
            seen.add(entity.text)
    return ", ".join(entities) if entities else None