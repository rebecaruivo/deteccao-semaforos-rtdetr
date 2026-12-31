"""O sistema de vídeo sem entrada nem saída: recebe um quadro e devolve a `Cena`.

As peças chegam prontas pelo construtor (detector, estratégia de cor, rastreador de faixa), então
o teste usa versões falsas e o script de linha de comando usa as reais.
"""
import time

from semaforos.dominio import Alvo, Cena, Referencia
from semaforos.inferencia.alvo import reference_x, select_target
from semaforos.inferencia.historico import HistoricoDeCores


class PipelineSemaforos:
    def __init__(self, detector, estrategia_cor, rastreador_faixa, modo_referencia="lane-or-center",
                 dist_max=0.15, margem=0.05, roi_bottom=1.0, historico=None):
        self._detector, self._cor, self._faixa = detector, estrategia_cor, rastreador_faixa
        self._modo, self._dist_max, self._margem, self._roi_bottom = modo_referencia, dist_max, margem, roi_bottom
        self._historico = historico or HistoricoDeCores()
        self.inferencias = 0
        self.tempos_inferencia = []

    def processar(self, quadro):
        """Uma inferência completa: faixa, detecção, cor e alvo."""
        largura = quadro.shape[1]
        centro, y, status = self._faixa.update(quadro, self._roi_bottom)
        x, origem = reference_x(centro, largura, self._modo)

        inicio = time.perf_counter()
        deteccoes = self._detector.rastrear(quadro)
        self.tempos_inferencia.append(time.perf_counter() - inicio)

        # O histórico só recebe leituras novas: os quadros pulados reaproveitam a cena
        # anterior e não podem votar de novo.
        for d in deteccoes:
            self._historico.registrar(d.id, self._cor.cor(quadro, d), self.inferencias)
        self._historico.esquecer_antigos(self.inferencias)
        self.inferencias += 1

        semaforos = [(d.caixa, d.id) for d in deteccoes]
        return Cena(semaforos, {id_: self._historico.estado(id_) for _, id_ in semaforos},
                    Referencia(x, y, status, origem),
                    Alvo(*select_target(semaforos, x, largura, self._dist_max, self._margem)))
