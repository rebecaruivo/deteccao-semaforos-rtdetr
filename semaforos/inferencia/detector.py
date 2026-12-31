"""Adaptador do RT-DETR: o único lugar que conhece a API do Ultralytics.

O restante do projeto recebe `Deteccao` e não sabe qual biblioteca está por trás. Isso permite
testar o sistema com um detector falso, sem GPU e sem pesos.
"""
import os

import numpy as np

from semaforos.dominio import CLASSES_DE_SEMAFORO, CORES, Deteccao

# Ordem de preferência quando --model não é informado: primeiro o modelo treinado no
# LISA (classes Green/Red/Yellow), depois o pré-treinado COCO (classe "traffic light").
# Dentro de cada um, a versão exportada mais rápida para CPU. Os modelos INT8 ficam de
# fora: a quantização padrão do RT-DETR zerou as detecções nos testes,
# então só são usados se passados explicitamente em --model.
MODEL_CANDIDATES = [
    'runs/detect/train/weights/best_openvino_model',
    'runs/detect/train/weights/best.onnx',
    'runs/detect/train/weights/best.pt',
    'rtdetr-l_openvino_model',
    'rtdetr-l_openvino_model_640',
    'rtdetr-l.onnx',
]
DEFAULT_MODEL = 'rtdetr-l.pt'


class ModeloSemSemaforo(ValueError):
    """O modelo carregado não tem nenhuma classe de semáforo."""


def pick_model(explicit):
    if explicit:
        return explicit
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return path
    print("⚠️ Modelo compilado ou treinado não encontrado.")
    print("⚠️ Usando o modelo pré-treinado padrão 'rtdetr-l.pt' em modo PyTorch (Lento).")
    return DEFAULT_MODEL


class DetectorRTDETR:
    def __init__(self, caminho, imgsz=640, device="cpu", conf=0.3):
        from ultralytics import RTDETR  # import tardio: o resto do projeto roda sem Ultralytics
        self.caminho, self.imgsz, self.device, self.conf = caminho, imgsz, device, conf
        self._modelo = RTDETR(caminho)
        self.nomes = self._modelo.names
        self._ids = [i for i, nome in self.nomes.items() if nome in CLASSES_DE_SEMAFORO]
        if not self._ids:
            raise ModeloSemSemaforo(f"O modelo não tem classe de semáforo: {self.nomes}")
        self.classes = [self.nomes[i] for i in self._ids]

    @property
    def sabe_cor(self):
        """True se o modelo foi treinado com as cores (LISA); False se só diz "traffic light" (COCO)."""
        return any(c in CORES for c in self.classes)

    def _opcoes(self):
        return dict(conf=self.conf, imgsz=self.imgsz, device=self.device, classes=self._ids, verbose=False)

    def prever(self, imagem):
        """(caixas N x 4, confianças N, índices de classe N), no formato que o tiling recebe."""
        caixas = self._modelo.predict(imagem, **self._opcoes())[0].boxes
        if caixas is None or not len(caixas):
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
        return (caixas.xyxy.cpu().numpy(), caixas.conf.cpu().numpy(),
                np.array(caixas.cls.int().cpu().tolist(), dtype=int))

    def rastrear(self, quadro):
        """Detecções com ID estável entre quadros (ByteTrack)."""
        caixas = self._modelo.track(quadro, persist=True, tracker="bytetrack.yaml", **self._opcoes())[0].boxes
        if caixas is None or caixas.id is None:
            return []
        return [Deteccao(caixa, float(conf), self.nomes[classe], id_) for caixa, conf, id_, classe in zip(
            caixas.xyxy.cpu().numpy(), caixas.conf.cpu().numpy(),
            caixas.id.int().cpu().tolist(), caixas.cls.int().cpu().tolist())]
