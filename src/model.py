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

    Supports:
    - HF/base model name or local merged model dir (transformers>=5.13.0 path, or qwen-asr fallback)
    - local PEFT LoRA adapter directory (contains adapter_config.json)

    For adapter dirs, base model is read from adapter_config.json (`base_model_name_or_path`)
    or from QWEN_ASR_BASE_MODEL env var.
    """
    import os, json

    try:
        from transformers import AutoModelForMultimodalLM as _AutoModelForMultimodalLM
    except ImportError:
        _AutoModelForMultimodalLM = None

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
        if _AutoModelForMultimodalLM is not None:
            load_kwargs = {"device_map": "cpu"} if device.lower() == "cpu" else {"device_map": "auto"}
            model = _AutoModelForMultimodalLM.from_pretrained(base_model, **load_kwargs)
        else:
            # Fallback for training envs that have qwen-asr/transformers 4.57.6 but not AutoModelForMultimodalLM.
            from qwen_asr import Qwen3ASRModel
            wrapper = Qwen3ASRModel.from_pretrained(base_model, device_map=("cpu" if device.lower() == "cpu" else "auto"))
            model = wrapper.model
            # prefer adapter's processor if present; else wrapper processor
            try:
                processor = AutoProcessor.from_pretrained(model_name)
            except Exception:
                processor = wrapper.processor
        model = PeftModel.from_pretrained(model, model_name)
        model.eval()
        return processor, model

    # Plain model (HF id or merged local dir)
    if _AutoModelForMultimodalLM is not None:
        processor = AutoProcessor.from_pretrained(model_name)
        if device.lower() == "cpu":
            model = _AutoModelForMultimodalLM.from_pretrained(model_name).to("cpu")
        else:
            model = _AutoModelForMultimodalLM.from_pretrained(model_name, device_map="auto")
        model.eval()
        return processor, model

    # Fallback: qwen-asr package (compatible with transformers==4.57.6 env)
    from qwen_asr import Qwen3ASRModel
    wrapper = Qwen3ASRModel.from_pretrained(
        model_name,
        device_map=("cpu" if device.lower() == "cpu" else "auto"),
    )
    wrapper.model.eval()
    return wrapper.processor, wrapper.model


def _normalize_language_name(language: Optional[str]) -> Optional[str]:
    """Map short codes from this repo to the names used by qwen-asr prompts."""
    if not language:
        return None
    value = str(language).strip()
    mapping = {
        "en": "English",
        "eng": "English",
        "en-us": "English",
        "en_us": "English",
        "de": "German",
        "deu": "German",
        "de-de": "German",
        "de_de": "German",
    }
    return mapping.get(value.lower(), value)


def transcribe_sample(
    audio_array: np.ndarray,
    sampling_rate: int,
    processor: Any,
    model: Any,
    language: str = "en",
    prompt: Optional[str] = None,
    max_new_tokens: int = 256,
) -> str:
    """Transcribe one waveform using Qwen3-ASR.

    Primary path: transformers>=5.13.0 processor.apply_transcription_request().
    Fallback path: qwen-asr / transformers 4.57.6 chat-template + processor(batch).
    """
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

    model_device = getattr(model, "device", None)
    if model_device is None:
        model_device = next(model.parameters()).device
    model_dtype = getattr(model, "dtype", torch.float32)

    if hasattr(processor, "apply_transcription_request"):
        kwargs = {"audio": audio}
        if prompt:
            kwargs["prompt"] = prompt
        if language:
            kwargs["language"] = language

        inputs = processor.apply_transcription_request(**kwargs).to(
            model_device, model_dtype
        )
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        if hasattr(processor, "decode") and "return_format" in processor.decode.__code__.co_varnames:
            return processor.decode(
                generated_ids, return_format="transcription_only"
            )[0].strip()
        return processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

    # qwen-asr / transformers 4.57.6 fallback (same prompt built by qwen_asr package)
    context = prompt or ""
    force_language = _normalize_language_name(language)
    messages = [
        {"role": "system", "content": context},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    if force_language:
        text = text + f"language {force_language}<asr_text>"

    inputs = processor(text=[text], audio=[audio], return_tensors="pt", padding=True)
    inputs = inputs.to(model_device, model_dtype)

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    if hasattr(output_ids, "sequences"):
        output_ids = output_ids.sequences
    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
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