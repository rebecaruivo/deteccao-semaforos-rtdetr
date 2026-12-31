"""O sistema de vídeo inteiro com peças falsas: sem GPU, sem pesos e sem vídeo."""
import numpy as np

from semaforos.dominio import Alvo, Cena, Deteccao, Referencia
from semaforos.inferencia.cor import CorDoModelo, CorPorHSV, escolher_estrategia
from semaforos.inferencia.historico import HistoricoDeCores
from semaforos.inferencia.pipeline import PipelineSemaforos
from semaforos.inferencia.registro import Estatisticas
from semaforos.inferencia.saidas import AuditoriaDoAlvo, QuadroProcessado

QUADRO = np.zeros((200, 400, 3), np.uint8)


class DetectorFalso:
    def __init__(self, *respostas):
        self._respostas = list(respostas)

    def rastrear(self, quadro):
        return self._respostas.pop(0)


class FaixaFixa:
    def __init__(self, centro):
        self._centro = centro

    def update(self, quadro, roi_bottom):
        return self._centro, 150, 'ok' if self._centro is not None else 'none'


def det(x, classe="Green", id_=1):
    return Deteccao((x - 5, 10, x + 5, 40), 0.9, classe, id_)


def pipeline(detector, centro=200, **opcoes):
    return PipelineSemaforos(detector, CorDoModelo(), FaixaFixa(centro), **opcoes)


def test_escolhe_o_semaforo_alinhado_a_faixa():
    cena = pipeline(DetectorFalso([det(200, "Red", 7), det(350, "Green", 8)])).processar(QUADRO)
    assert cena.alvo == Alvo(7, "ok")
    assert cena.cor_do_alvo == "Red"


def test_reflexo_de_um_quadro_nao_muda_a_cor():
    p = pipeline(DetectorFalso([det(200, "Green")], [det(200, "Green")], [det(200, "Red")]))
    assert [p.processar(QUADRO).cor_do_alvo for _ in range(3)] == ["Green"] * 3


def test_dois_candidatos_proximos_ficam_indeterminados():
    cena = pipeline(DetectorFalso([det(195, id_=1), det(206, id_=2)])).processar(QUADRO)
    assert cena.alvo.id is None and "ambiguo" in cena.alvo.motivo


def test_sem_faixa_a_referencia_depende_do_modo():
    cena = pipeline(DetectorFalso([det(200)]), centro=None, modo_referencia="lane").processar(QUADRO)
    assert cena.alvo == Alvo(None, "faixa nao detectada")
    cena = pipeline(DetectorFalso([det(200)]), centro=None).processar(QUADRO)
    assert cena.alvo.id == 1 and cena.referencia.origem == "centro da imagem"


def test_estrategia_de_cor():
    vermelho = QUADRO.copy()
    vermelho[10:40, 195:205] = (0, 0, 255)
    assert isinstance(escolher_estrategia(True), CorDoModelo)
    assert isinstance(escolher_estrategia(True, "hsv"), CorPorHSV)
    assert isinstance(escolher_estrategia(False), CorPorHSV)
    assert CorDoModelo().cor(vermelho, det(200, "Green")) == "Green"
    assert CorPorHSV().cor(vermelho, det(200, "Green")) == "Red"
    assert CorDoModelo().cor(vermelho, det(200, "traffic light")) == "Red"   # classe do COCO: recorre ao HSV


def test_historico_esquece_quem_sumiu():
    h = HistoricoDeCores(validade=2)
    h.registrar(1, "Red", 0)
    h.esquecer_antigos(2)
    assert h.estado(1) == "Red"
    h.esquecer_antigos(3)
    h.registrar(1, "Green", 4)
    assert h.estado(1) == "Green"


def test_auditoria_ignora_quadros_pulados(tmp_path):
    cena = Cena([], {}, Referencia(200, 150, 'ok', 'faixa'), Alvo(None, "nenhum semaforo"))
    auditoria = AuditoriaDoAlvo(str(tmp_path), a_cada=2)
    for i in range(8):
        auditoria.receber(QuadroProcessado(i, QUADRO, QUADRO, cena, inferiu=i % 2 == 0))
    auditoria.fechar()
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["q00000.jpg", "q00004.jpg"]
    assert (tmp_path / "conferencia.csv").read_text().count("nenhum semaforo") == 2


def test_estatisticas_contam_por_inferencia():
    e = Estatisticas()
    e.contar(pipeline(DetectorFalso([det(200, "Red")])).processar(QUADRO))
    resumo = e.resumo()
    assert resumo["traffic_light_detections"] == {"total": 1, "inferences_with_any": 1}
    assert resumo["per_inference_counts"]["target_state"] == {"Red": 1}
