"""Desenho da cena sobre o quadro. Não decide nada: só mostra o que o pipeline concluiu."""
import cv2

STATE_COLORS = {"Green": (0, 255, 0), "Red": (0, 0, 255), "Yellow": (0, 255, 255), "Unknown": (200, 200, 200)}
BRANCO, CINZA, LARANJA = (255, 255, 255), (180, 180, 180), (0, 165, 255)
TEXTO_DA_FAIXA = {"ok": "detectada", "partial": "parcial (so uma borda) - centro desconhecido",
                  "one_border": "uma borda + largura lembrada", "held": "retida do quadro anterior",
                  "none": "nao detectada", "invalid": "inconsistente - descartada"}


def desenhar_semaforos(img, cena, com_referencia=True):
    """Caixas com ID e cor; o TARGET em destaque e, se pedido, ligado à referência."""
    ref = cena.referencia
    for box, track_id in cena.semaforos:
        x1, y1, x2, y2 = map(int, box)
        state = cena.estados[track_id]
        color = STATE_COLORS[state]
        thickness = 4 if track_id == cena.alvo.id else 2
        label = f"ID:{track_id} {state}"
        if track_id == cena.alvo.id:
            label = "TARGET " + label
            if com_referencia and ref.x is not None:
                cv2.line(img, (int((x1 + x2) / 2), int(y2)), (int(ref.x), ref.y), (255, 0, 255), 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(img, label, (x1, max(12, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness)


def desenhar_referencia(img, ref):
    """Amarelo = faixa medida neste quadro; laranja = estimada (uma borda, retida ou centro da imagem)."""
    if ref.x is None:
        return
    color = (0, 255, 255) if ref.status_faixa == 'ok' and ref.origem == 'faixa' else (0, 140, 255)
    cv2.line(img, (int(ref.x), ref.y), (int(ref.x), img.shape[0]), color, 2)
    cv2.circle(img, (int(ref.x), ref.y), 10, color, -1)


def linhas_do_painel(cena, texto_desempenho, inferiu):
    ref, alvo = cena.referencia, cena.alvo
    if alvo.id is not None:
        texto_alvo, cor_alvo = f"Alvo: ID {alvo.id} {cena.cor_do_alvo}", STATE_COLORS[cena.cor_do_alvo]
    else:
        texto_alvo, cor_alvo = f"Alvo: indeterminado - {alvo.motivo}", LARANJA
    return [
        (f"Faixa: {TEXTO_DA_FAIXA[ref.status_faixa]} | ref: {ref.origem}",
         BRANCO if ref.status_faixa == 'ok' else LARANJA),
        (texto_alvo, cor_alvo),
        (texto_desempenho, BRANCO),
        ("Inferencia neste quadro" if inferiu else "Quadro pulado: deteccao anterior", CINZA),
    ]


def desenhar_painel(img, linhas, escala):
    y = int(30 * escala)
    for text, color in linhas:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * escala, 2)
        cv2.rectangle(img, (5, y - h - 6), (15 + w, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * escala, color, 2)
        y += h + int(16 * escala)
