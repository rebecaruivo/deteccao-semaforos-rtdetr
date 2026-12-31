"""Estratégias para decidir a cor de um semáforo detectado.

As duas têm o mesmo método `cor(imagem, deteccao)`, então trocar uma pela outra não muda quem as usa.
"""
from semaforos.dominio import CORES
from semaforos.inferencia.color_hsv import get_traffic_light_color


class CorPorHSV:
    """Conta pixels por cor no recorte. Serve para qualquer detector."""
    nome = "hsv"

    def cor(self, imagem, deteccao):
        return get_traffic_light_color(imagem, deteccao.caixa)


class CorDoModelo:
    """Usa a classe do detector e recorre ao HSV quando ela não é uma cor."""
    nome = "modelo"

    def __init__(self, reserva=None):
        self._reserva = reserva or CorPorHSV()

    def cor(self, imagem, deteccao):
        return deteccao.classe if deteccao.classe in CORES else self._reserva.cor(imagem, deteccao)


def escolher_estrategia(modelo_sabe_cor, preferencia="auto"):
    """`preferencia`: "auto" usa a cor do modelo quando ele tem; "hsv" força o HSV."""
    return CorDoModelo() if modelo_sabe_cor and preferencia == "auto" else CorPorHSV()
