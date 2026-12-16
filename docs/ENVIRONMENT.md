# Çalışma Ortamı (A2 ölçümü)

## Donanım (ölçülen)

| Öğe | Değer |
|---|---|
| CPU | Intel i7-1255U |
| RAM | ~15.69 GB (Win32 TotalVisibleMemorySize) |
| GPU | NVIDIA GeForce MX550, 2048 MiB |
| Driver | 596.71 |
| CUDA (nvidia-smi) | 13.2 |
| Disk C serbest | ~15 GB (kurulum sonrası değişebilir) |

## Python seçimi

- Sistemde yalnız **Python 3.14.4** yüklü (`py -0p`).
- NumPy / SciPy / pandas / scikit-learn / torch(cu130) / transformers için **cp314 wheel** mevcut.
- Bu nedenle A2 ML ortamı **Python 3.14.4** ile izole `.venv` üzerinde kuruldu.
- Ek Python sürümü kurulumu **gerekmedi** (onay istenmedi).

## Sanal ortam

```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Torch CUDA kurulumu (gerçekte kullanılan indeks):

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Sistem Python’u ve global `pip install` kullanılmaz.

## BERTurk notu

- Checkpoint: `dbmdz/bert-base-turkish-cased`
- MX550 2GB: sınırlı batch/seq; grad accumulation önerilir
- Smoke: GPU ve CPU forward/backward OK (A2 kanıtı)
- Smoke checkpoint gerçek R9’da kullanılmaz
