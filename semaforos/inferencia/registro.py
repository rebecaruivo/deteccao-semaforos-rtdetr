"""Registro da execução: contagens, tempos, versões e pesos, para o resultado ser reproduzível."""
import hashlib
import importlib.metadata
import os
import platform
from collections import Counter

import cv2
import numpy as np


class Estatisticas:
    """Contagens por inferência. Quadros pulados não entram, para não contar a mesma cena duas vezes."""

    def __init__(self):
        self.semaforos = []
        self.faixa, self.referencia, self.motivo, self.estado = Counter(), Counter(), Counter(), Counter()

    def contar(self, cena):
        self.semaforos.append(len(cena.semaforos))
        self.faixa[cena.referencia.status_faixa] += 1
        self.referencia[cena.referencia.origem] += 1
        self.motivo[cena.alvo.motivo.split(' (')[0]] += 1
        if cena.alvo.id is not None:
            self.estado[cena.cor_do_alvo] += 1

    def resumo(self):
        return {
            "traffic_light_detections": {
                "total": int(sum(self.semaforos)),
                "inferences_with_any": int(sum(n > 0 for n in self.semaforos)),
            },
            "per_inference_counts": {
                "lane_status": dict(self.faixa), "target_reference": dict(self.referencia),
                "target_reason": dict(self.motivo), "target_state": dict(self.estado),
            },
        }


def file_sha256(path):
    """SHA-256 do arquivo de pesos (ou de todos os arquivos, se for uma pasta exportada)."""
    files = [path] if os.path.isfile(path) else sorted(
        os.path.join(root, f) for root, _, names in os.walk(path) for f in names)
    digest = hashlib.sha256()
    for f in files:
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                digest.update(chunk)
    return digest.hexdigest()


def environment_info():
    versions = {"python": platform.python_version(), "opencv": cv2.__version__}
    for pkg in ["ultralytics", "torch", "torchvision", "numpy", "openvino", "onnxruntime", "lap"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    cpu = platform.processor()
    if os.path.exists('/proc/cpuinfo'):
        with open('/proc/cpuinfo') as fh:
            cpu = next((l.split(':', 1)[1].strip() for l in fh if l.startswith('model name')), cpu)
    return {"versions": versions, "platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count()}


def timing_stats(values_s):
    if not values_s:
        return None
    ms = np.array(values_s) * 1000
    return {"n": len(ms), "mean_ms": round(float(ms.mean()), 1), "p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p95_ms": round(float(np.percentile(ms, 95)), 1), "max_ms": round(float(ms.max()), 1)}


def tempo_real(tempos_quadro, fps):
    """Tempo real exige que cada quadro seja processado dentro do intervalo entre quadros do vídeo.

    O tempo medido inclui faixa, inferência+tracking, cor e desenho; não inclui leitura/gravação
    do vídeo nem a janela de exibição.
    """
    stats = timing_stats(tempos_quadro)
    if not stats:
        return None
    intervalo_ms = 1000 / fps
    return {
        "frame_interval_ms": round(intervalo_ms, 1),
        "processing_fps": round(len(tempos_quadro) / sum(tempos_quadro), 2),
        "mean_within_interval": stats["mean_ms"] <= intervalo_ms,
        "p95_within_interval": stats["p95_ms"] <= intervalo_ms,
    }
