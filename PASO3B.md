# Paso 3b — MLX con prompt largo (misma M1 prestada, modelo chico)

Mismo repo desechable `jijoyo/mlx-paso3-prueba`. Solo cambia el arnés:
prompt largo sintético (~2,000 tokens) en vez de 46, y se mide por separado
prefill frío, carga de caché y primer token restaurado.

Uso en el runner:
  python3 arnes.py save-long
  python3 arnes.py continue-long
  python3 arnes.py mismatch-long
