"""Destinos de cada quadro processado: vídeo, quadros para conferência e janela.

Todos seguem a interface `Saida`. O laço principal avisa cada um a cada quadro e não sabe o que
eles fazem, então acrescentar um destino novo não mexe no laço (padrão Observer).
"""
import csv
import os
from dataclasses import dataclass
from typing import Any

import cv2

from semaforos.dominio import Cena
from semaforos.inferencia.desenho import desenhar_semaforos


@dataclass(frozen=True)
class QuadroProcessado:
    indice: int
    original: Any
    anotado: Any
    cena: Cena
    inferiu: bool


class Saida:
    def receber(self, quadro):
        """Trata um quadro. Devolver False pede para encerrar o vídeo."""
        return True

    def fechar(self):
        """Libera recursos e grava o que faltar."""


class GravadorDeVideo(Saida):
    def __init__(self, caminho, fps, largura, altura):
        print(f"🎥 Configurando gravação do vídeo: {largura}x{altura} a {fps} FPS")
        self.caminho = caminho
        self._video = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*'mp4v'), fps, (largura, altura))
        if not self._video.isOpened():
            print("⚠️ Erro: Não foi possível iniciar a gravação em .mp4 (Problema de Codec no OpenCV). Tentando salvar em .avi...")
            self.caminho = os.path.splitext(caminho)[0] + '.avi'
            self._video = cv2.VideoWriter(self.caminho, cv2.VideoWriter_fourcc(*'XVID'), fps, (largura, altura))

    def receber(self, quadro):
        self._video.write(quadro.anotado)
        return True

    def fechar(self):
        self._video.release()
        print(f"✅ Vídeo salvo em {self.caminho}")


class AuditoriaDoAlvo(Saida):
    """Salva 1 a cada N inferências como imagem + linha em CSV, para conferência manual do TARGET.

    A imagem é "limpa": só as caixas e o TARGET, sem o painel nem a linha de referência, para quem
    confere não saber qual modo de --target-ref gerou o quadro.
    """

    def __init__(self, pasta, a_cada):
        self._pasta, self._a_cada = pasta, a_cada
        self._linhas, self._inferencias = [], 0
        os.makedirs(pasta, exist_ok=True)

    def receber(self, quadro):
        if not quadro.inferiu:
            return True
        self._inferencias += 1
        if (self._inferencias - 1) % self._a_cada:
            return True
        cena, nome = quadro.cena, f"q{quadro.indice:05d}.jpg"
        imagem = quadro.original.copy()
        desenhar_semaforos(imagem, cena, com_referencia=False)
        cv2.imwrite(os.path.join(self._pasta, nome), imagem)
        self._linhas.append({
            "imagem": nome, "quadro": quadro.indice, "semaforos": len(cena.semaforos),
            "faixa": cena.referencia.status_faixa, "referencia": cena.referencia.origem,
            "alvo_id": "" if cena.alvo.id is None else cena.alvo.id, "motivo": cena.alvo.motivo,
            "cor_alvo": cena.cor_do_alvo or "",
            # preenchido à mão: s = alvo e cor certos; c = alvo certo, cor errada; n = alvo errado;
            # f = deveria ter alvo e ficou indeterminado; v = indeterminado e não havia alvo (certo)
            "conferencia": "",
        })
        return True

    def fechar(self):
        if not self._linhas:
            return
        with open(os.path.join(self._pasta, 'conferencia.csv'), 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self._linhas[0]))
            writer.writeheader()
            writer.writerows(self._linhas)
        print(f"🔎 {len(self._linhas)} quadros para conferência em {self._pasta}/ (preencha a coluna 'conferencia')")


class Janela(Saida):
    def __init__(self, escala):
        self._escala = escala

    def receber(self, quadro):
        cv2.imshow("Advanced Traffic Light Detection (Optimized)",
                   cv2.resize(quadro.anotado, (0, 0), fx=self._escala, fy=self._escala))
        return cv2.waitKey(1) & 0xFF != ord("q")

    def fechar(self):
        cv2.destroyAllWindows()
