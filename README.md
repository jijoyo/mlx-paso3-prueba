# Paso 3 — prueba MLX desechable (arnés mínimo)

Prueba aislada en runner prestado de GitHub (`macos-latest`, M1 3 núcleos / 7 GB):
guardar prompt cache MLX → cerrar proceso → restaurar en proceso nuevo →
continuar el mismo prompt, medir frío contra restaurado y bloquear modelo distinto.

- Modelo: `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (278 MB).
- Sin código de casa, sin secretos, sin mensajes a nadie. Repo desechable:
  se borra al cerrar el gate si el Capitán no lo conserva.
- Evidencia por corrida: `cache-meta.json` (tokens, bytes, sha256, segundos de prefill)
  y el `prompt-cache.safetensors` como artefacto (7 días).
