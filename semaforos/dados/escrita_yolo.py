"""Gravação de um dataset no formato YOLO, usada pelos conversores do LISA e do Bosch.

Cada conversor sabe ler o seu dataset; a forma de gravar é uma só.
"""
import json
import os
import shutil

CLASS_NAMES = {0: 'Green', 1: 'Red', 2: 'Yellow'}


class DatasetYOLO:
    def __init__(self, pasta, divisoes, symlink=False):
        """Recria a pasta do zero, com images/ e labels/ em cada divisão."""
        self.pasta, self._symlink = pasta, symlink
        if os.path.exists(pasta):
            shutil.rmtree(pasta)
        for divisao in divisoes:
            for tipo in ('images', 'labels'):
                os.makedirs(os.path.join(pasta, divisao, tipo), exist_ok=True)

    def adicionar(self, divisao, origem, nome, caixas):
        """`caixas`: [(classe, (x_centro, y_centro, largura, altura) normalizados)]."""
        destino = os.path.join(self.pasta, divisao, 'images', nome)
        if self._symlink:
            os.symlink(os.path.abspath(origem), destino)
        else:
            shutil.copy(origem, destino)
        linhas = [f"{classe} " + " ".join(f"{v:.6f}" for v in caixa) for classe, caixa in caixas]
        with open(os.path.join(self.pasta, divisao, 'labels', os.path.splitext(nome)[0] + '.txt'), 'w') as fh:
            fh.write('\n'.join(linhas) + ('\n' if linhas else ''))

    def gravar_yaml(self, nome, corpo):
        nomes = ''.join(f"  {i}: {n}\n" for i, n in CLASS_NAMES.items())
        with open(os.path.join(self.pasta, nome), 'w') as fh:
            fh.write(f"{corpo}\nnames:\n{nomes}")

    def gravar_manifesto(self, dados):
        with open(os.path.join(self.pasta, 'manifest.json'), 'w') as fh:
            json.dump(dados, fh, indent=2, ensure_ascii=False)
