"""Memória da cor de cada semáforo rastreado, para um reflexo momentâneo não mudar o estado."""
from collections import Counter, deque

HISTORY_LEN = 5   # leituras (inferências) usadas na votação da cor
TRACK_TTL = 30    # inferências sem ver um ID antes de descartar o histórico dele


def smoothed_state(readings):
    """Voto majoritário das últimas leituras. "Unknown" também vota, para que uma cor
    antiga não persista quando as leituras novas são desconhecidas. Empate: vence a
    leitura mais recente entre as empatadas."""
    counts = Counter(readings)
    best = max(counts.values())
    for reading in reversed(readings):
        if counts[reading] == best:
            return reading


class HistoricoDeCores:
    def __init__(self, tamanho=HISTORY_LEN, validade=TRACK_TTL):
        self._tamanho, self._validade = tamanho, validade
        self._leituras, self._visto_em = {}, {}

    def registrar(self, id_, cor, inferencia):
        self._leituras.setdefault(id_, deque(maxlen=self._tamanho)).append(cor)
        self._visto_em[id_] = inferencia

    def esquecer_antigos(self, inferencia):
        for id_ in [i for i, visto in self._visto_em.items() if inferencia - visto > self._validade]:
            del self._leituras[id_], self._visto_em[id_]

    def estado(self, id_):
        return smoothed_state(self._leituras[id_])
