"""Vocabulário do projeto: as cores e os objetos que passam de um módulo para outro.

Não importa nada do restante do pacote, nem Ultralytics: todos podem depender daqui.
"""
from dataclasses import dataclass, field
from typing import Any

CORES = ("Green", "Red", "Yellow")
CLASSES_DE_SEMAFORO = frozenset(CORES) | {"traffic light"}   # "traffic light" é a classe única do COCO
DESCONHECIDA = "Unknown"


@dataclass(frozen=True)
class Deteccao:
    """Uma caixa devolvida pelo detector. `id` só existe quando há rastreamento."""
    caixa: Any
    confianca: float
    classe: str
    id: int | None = None


@dataclass(frozen=True)
class Referencia:
    """Posição horizontal que representa a faixa do carro e de onde ela veio."""
    x: float | None
    y: int
    status_faixa: str
    origem: str


@dataclass(frozen=True)
class Alvo:
    """Semáforo que vale para a faixa do carro. `id` é None quando não dá para decidir."""
    id: int | None
    motivo: str


@dataclass(frozen=True)
class Cena:
    """O que o sistema sabe depois de uma inferência."""
    semaforos: list = field(default_factory=list)     # [(caixa, id)]
    estados: dict = field(default_factory=dict)       # id -> cor suavizada
    referencia: Referencia | None = None
    alvo: Alvo = Alvo(None, "nenhum semaforo")

    @property
    def cor_do_alvo(self):
        return self.estados.get(self.alvo.id)
