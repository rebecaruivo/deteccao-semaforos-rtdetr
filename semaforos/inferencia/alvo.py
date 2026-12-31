"""Escolha do TARGET: o semáforo que vale para a faixa do carro. Só geometria, sem imagem."""


def select_target(lights, lane_center_x, frame_width, max_dist, margin):
    """Escolhe o semáforo mais alinhado ao centro da faixa.
    Retorna (track_id ou None, motivo) — None quando não dá para decidir."""
    if lane_center_x is None:
        return None, "faixa nao detectada"
    if not lights:
        return None, "nenhum semaforo"
    ranked = sorted((abs((box[0] + box[2]) / 2 - lane_center_x), tid) for box, tid in lights)
    best_dist, best_id = ranked[0]
    if best_dist > max_dist * frame_width:
        return None, "nenhum semaforo alinhado a faixa"
    if len(ranked) > 1 and ranked[1][0] - best_dist < margin * frame_width:
        return None, f"ambiguo (IDs {best_id} e {ranked[1][1]})"
    return best_id, "ok"


def reference_x(lane_center_x, frame_width, mode):
    """Posição horizontal usada para escolher o TARGET e de onde ela veio."""
    if mode in ('lane', 'lane-or-center') and lane_center_x is not None:
        return lane_center_x, 'faixa'
    if mode in ('center', 'lane-or-center'):
        return frame_width / 2, 'centro da imagem'
    return None, 'nenhuma'
