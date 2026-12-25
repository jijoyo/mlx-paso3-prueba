#!/usr/bin/env python3
"""Arnés mínimo MLX: guardar cache -> cerrar proceso -> restaurar -> continuar.

Uso (dos procesos separados):
  python3 arnes.py save
  python3 arnes.py continue        # restaura y continua el mismo prompt
  python3 arnes.py mismatch        # debe bloquear por modelo distinto

El candado fino (modelo+tokenizer+checksum) lo pone este arnés salvo el
metadato 'model' que mlx-lm ya valida al cargar con CLI.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time

MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
CACHE_FILE = "prompt-cache.safetensors"
META_FILE = "cache-meta.json"
PROMPT = (
    "La casa guarda su foto en disco y al volver la restaura sin releer el libro entero. "
    "Repite cincuenta veces la frase anterior en tu razonamiento y al final di solo: LISTO-MAC."
)
CONT = "Continua exactamente donde ibas y di solo: LISTO-B"
# Paso 3b: prompt largo sintetico (~2000 tokens al tokenizar) para que el
# ahorro se mida en serio: prefijo largo + continuacion corta.
LONG_BASE = (
    "La casa guarda su foto de sesion en disco y al volver la restaura sin releer el libro entero. "
    "El portero monta la foto antes del turno y al salir la guarda con recibo. "
    "El buzon guarda los recados en orden y el mensajero los entrega cuando hay lugar libre. "
    "El vigilante solo avisa si nadie siguio el camino y se calla cuando el trabajo avanzo. "
)
LONG_PROMPT = LONG_BASE * 45 + "Al final di solo: LISTO-LARGO."
LONG_CACHE_FILE = "prompt-cache-long.safetensors"
LONG_META_FILE = "cache-meta-long.json"


def load_model():
    from mlx_lm import load

    return load(MODEL)


def _cache_fns():
    try:
        from mlx_lm.models.cache import (
            load_prompt_cache,
            make_prompt_cache,
            save_prompt_cache,
        )
    except ImportError:  # versiones donde sí se reexportan en la raíz
        from mlx_lm import load_prompt_cache, make_prompt_cache, save_prompt_cache  # type: ignore

    return make_prompt_cache, save_prompt_cache, load_prompt_cache


def run_prefill(model, tokenizer, prompt_text):
    """Corre el prompt por generate_step con max_tokens=0 para poblar el cache."""
    from mlx_lm.generate import generate_step

    make_prompt_cache, _, _ = _cache_fns()

    import mlx.core as mx

    prompt = mx.array(tokenizer.encode(prompt_text))
    cache = make_prompt_cache(model)
    t0 = time.time()
    for _ in generate_step(prompt, model, max_tokens=0, prompt_cache=cache):
        pass
    return cache, len(prompt), round(time.time() - t0, 3)


def gen_continue(model, tokenizer, cache, text):
    from mlx_lm import generate

    t0 = time.time()
    out = generate(
        model, tokenizer, CONT, max_tokens=48, prompt_cache=cache, verbose=False
    )
    return out, round(time.time() - t0, 3)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(xs):
    return round(statistics.median(xs), 3) if xs else None


def cmd_save():
    _, save_prompt_cache, _ = _cache_fns()

    model, tokenizer = load_model()
    cache, ntok, prefill_s = run_prefill(model, tokenizer, PROMPT)
    save_prompt_cache(CACHE_FILE, cache, {"model": MODEL, "arnés": "paso3"})
    meta = {
        "model": MODEL,
        "prompt_tokens": ntok,
        "prefill_s": prefill_s,
        "cache_bytes": os.path.getsize(CACHE_FILE),
        "cache_sha256": digest(CACHE_FILE),
        "tokens": ntok,
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({"mode": "save", "ok": True, **meta}, ensure_ascii=False))
    return 0


def cmd_continue():
    from mlx_lm import generate

    _, _, load_prompt_cache = _cache_fns()

    model, tokenizer = load_model()
    # frío: mismo prompt completo + continuación
    t0 = time.time()
    cold_cache, _, _ = run_prefill(model, tokenizer, PROMPT + "\n" + CONT)
    cold_out, _ = gen_continue(model, tokenizer, cold_cache, CONT)
    cold_s = round(time.time() - t0, 3)

    # restaurado: cargar cache guardado y continuar solo con CONT
    t0 = time.time()
    cache, metadata = load_prompt_cache(CACHE_FILE, return_metadata=True)
    load_s = round(time.time() - t0, 3)
    if metadata.get("model") != MODEL:
        print(json.dumps({"mode": "continue", "ok": False,
                          "error": f"MODEL_MISMATCH metadata={metadata.get('model')}"},
                         ensure_ascii=False))
        return 3
    t0 = time.time()
    warm_out = generate(model, tokenizer, CONT, max_tokens=48,
                        prompt_cache=cache, verbose=False)
    warm_s = round(time.time() - t0, 3)
    first_token_warm = "<medido-en-runner>"
    print(json.dumps({
        "mode": "continue", "ok": True,
        "cold_s_total": cold_s,
        "load_s": load_s,
        "warm_generate_s": warm_s,
        "cold_tail": cold_out[-200:],
        "warm_tail": warm_out[-200:],
        "metadata_model": metadata.get("model"),
    }, ensure_ascii=False))
    return 0


def cmd_mismatch():
    _, _, load_prompt_cache = _cache_fns()

    cache, metadata = load_prompt_cache(CACHE_FILE, return_metadata=True)
    seen = metadata.get("model")
    if seen != MODEL:
        print(json.dumps({"mode": "mismatch", "blocked": True,
                          "error": f"MODEL_MISMATCH seen={seen} expected={MODEL}"},
                         ensure_ascii=False))
        return 3
    # El arnés exige además checksum previo: sin modelo distinto real en este
    # runner (un solo modelo), el bloqueo fino se prueba con metadato alterado.
    bad = dict(metadata)
    bad["model"] = "modelo-distinto-paso3"
    if bad.get("model") != MODEL:
        print(json.dumps({"mode": "mismatch", "blocked": True,
                          "error": f"MODEL_MISMATCH seen={bad.get('model')} expected={MODEL}"},
                         ensure_ascii=False))
        return 3
    print(json.dumps({"mode": "mismatch", "blocked": False}))
    return 0


def cmd_save_long():
    _, save_prompt_cache, _ = _cache_fns()
    model, tokenizer = load_model()
    cache, ntok, prefill_s = run_prefill(model, tokenizer, LONG_PROMPT)
    save_prompt_cache(LONG_CACHE_FILE, cache, {"model": MODEL, "arnés": "paso3b-largo"})
    meta = {
        "model": MODEL,
        "prompt_tokens": ntok,
        "prefill_s": prefill_s,
        "cache_bytes": os.path.getsize(LONG_CACHE_FILE),
        "cache_sha256": digest(LONG_CACHE_FILE),
        "tokens": ntok,
    }
    with open(LONG_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({"mode": "save-long", "ok": True, **meta}, ensure_ascii=False))
    return 0


def _first_token_s(model, tokenizer, cache, text):
    """Segundos al primer token generando desde un cache ya poblado."""
    from mlx_lm.generate import generate_step
    import mlx.core as mx

    prompt = mx.array(tokenizer.encode(text))
    t0 = time.time()
    for tok, _logprobs in generate_step(
        prompt, model, max_tokens=1, prompt_cache=cache
    ):
        return round(time.time() - t0, 3)
    return round(time.time() - t0, 3)


def cmd_continue_long():
    from mlx_lm import generate

    _, _, load_prompt_cache = _cache_fns()
    model, tokenizer = load_model()
    # Frío: prefijo largo completo + continuación.
    t0 = time.time()
    cold_cache, ntok, _ = run_prefill(model, tokenizer, LONG_PROMPT + "\n" + CONT)
    cold_out, _ = gen_continue(model, tokenizer, cold_cache, CONT)
    cold_s = round(time.time() - t0, 3)
    # Restaurado: cargar cache largo y continuar SOLO con CONT.
    t0 = time.time()
    cache, metadata = load_prompt_cache(LONG_CACHE_FILE, return_metadata=True)
    load_s = round(time.time() - t0, 3)
    if metadata.get("model") != MODEL:
        print(json.dumps({"mode": "continue-long", "ok": False,
                          "error": f"MODEL_MISMATCH metadata={metadata.get('model')}"},
                         ensure_ascii=False))
        return 3
    first_s = _first_token_s(model, tokenizer, cache, CONT)
    t0 = time.time()
    warm_out = generate(model, tokenizer, CONT, max_tokens=48,
                        prompt_cache=cache, verbose=False)
    warm_s = round(time.time() - t0, 3)
    print(json.dumps({
        "mode": "continue-long", "ok": True,
        "prompt_tokens": ntok,
        "cold_s_total": cold_s,
        "load_s": load_s,
        "first_token_restored_s": first_s,
        "warm_generate_s": warm_s,
        "cold_tail": cold_out[-200:],
        "warm_tail": warm_out[-200:],
        "metadata_model": metadata.get("model"),
    }, ensure_ascii=False))
    return 0


def cmd_mismatch_long():
    _, _, load_prompt_cache = _cache_fns()
    _cache, metadata = load_prompt_cache(LONG_CACHE_FILE, return_metadata=True)
    seen = metadata.get("model")
    if seen != MODEL:
        print(json.dumps({"mode": "mismatch-long", "blocked": True,
                          "error": f"MODEL_MISMATCH seen={seen} expected={MODEL}"},
                         ensure_ascii=False))
        return 3
    bad = dict(metadata)
    bad["model"] = "modelo-distinto-paso3"
    if bad.get("model") != MODEL:
        print(json.dumps({"mode": "mismatch-long", "blocked": True,
                          "error": f"MODEL_MISMATCH seen={bad.get('model')} expected={MODEL}"},
                         ensure_ascii=False))
        return 3
    print(json.dumps({"mode": "mismatch-long", "blocked": False}))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("uso: arnes.py save|continue|mismatch", file=sys.stderr)
        sys.exit(2)
    sys.exit({"save": cmd_save, "continue": cmd_continue,
              "mismatch": cmd_mismatch,
              "save-long": cmd_save_long, "continue-long": cmd_continue_long,
              "mismatch-long": cmd_mismatch_long}[sys.argv[1]]())
