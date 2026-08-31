"""Model/tokenizer loading and HF repo introspection (never hardcode revisions)."""

import logging

log = logging.getLogger(__name__)


def load_tokenizer(cfg_model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg_model.id, revision=str(cfg_model.revision))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    donor = cfg_model.get("chat_template_from") if hasattr(cfg_model, "get") else None
    if tok.chat_template is None and donor:
        # base checkpoints ship no template; borrow the family's instruct template so
        # post-training data renders exactly as the model would first see it
        tok.chat_template = AutoTokenizer.from_pretrained(str(donor)).chat_template
        log.info("chat template borrowed from %s", donor)
    return tok


def load_model(cfg_model, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, str(cfg_model.dtype))
    model = AutoModelForCausalLM.from_pretrained(
        cfg_model.id,
        revision=str(cfg_model.revision),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device).eval().requires_grad_(False)
    log.info("loaded %s rev=%s layers=%d hidden=%d", cfg_model.id, cfg_model.revision,
             model.config.num_hidden_layers, model.config.hidden_size)
    return model


def decoder_layers(model):
    """Post-block residual stream = output[0] of each of these modules."""
    return model.model.layers


def list_revisions(model_id: str) -> list[str]:
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(model_id)
    return [b.name for b in refs.branches] + [t.name for t in refs.tags]


def chat_prefix(tok, system: str | None, user: str) -> str:
    """Rendered prompt up to (and including) the assistant generation header.

    Assistant-content char offsets are computed against this prefix: the full
    scoring text is prefix + content, so the content span is [len(prefix), end).
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
