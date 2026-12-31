"""Roda o sistema completo num vídeo: monta as peças, percorre os quadros e grava o registro.

Exemplo:
  python -m semaforos.inferencia.run_video_detection --video seu_video.mp4 --skip-frames 1 --save
"""
import argparse
import datetime
import json
import os
import sys
import time

import cv2

from semaforos.inferencia.cor import escolher_estrategia
from semaforos.inferencia.desenho import (desenhar_painel, desenhar_referencia, desenhar_semaforos,
                                          linhas_do_painel)
from semaforos.inferencia.detector import DetectorRTDETR, ModeloSemSemaforo, pick_model
from semaforos.inferencia.lane_detection import LaneTracker
from semaforos.inferencia.pipeline import PipelineSemaforos
from semaforos.inferencia.registro import Estatisticas, environment_info, file_sha256, tempo_real, timing_stats
from semaforos.inferencia.saidas import AuditoriaDoAlvo, GravadorDeVideo, Janela, QuadroProcessado


def ler_argumentos(argv=None):
    parser = argparse.ArgumentParser(description='Advanced Traffic Light Detection')
    parser.add_argument('--video', type=str, default='video-teste.mp4', help='Caminho para o vídeo de teste')
    parser.add_argument('--model', type=str, default=None, help='Pesos/modelo exportado (padrão: escolha automática)')
    parser.add_argument('--device', type=str, default='cpu', help="Dispositivo de inferência: 'cpu' ou índice da GPU (ex.: 0)")
    parser.add_argument('--skip-frames', type=int, default=0, help='Quantidade de frames para pular (Frame Skipping)')
    parser.add_argument('--imgsz', type=int, default=640, help='Resolução de inferência (menor = mais rápido)')
    parser.add_argument('--conf', type=float, default=0.3, help='Confiança mínima das detecções')
    parser.add_argument('--lane-roi-bottom', type=float, default=1.0,
                        help='Fração da altura onde termina a busca de faixa (ex.: 0.72 para ignorar o capô/painel)')
    parser.add_argument('--lane-memory', type=int, default=15,
                        help='Inferências em que a faixa medida continua valendo (borda única, retenção). 0 = só o quadro atual')
    parser.add_argument('--target-ref', choices=['lane', 'center', 'lane-or-center'], default='lane-or-center',
                        help="Referência horizontal do alvo: faixa detectada, centro da imagem (câmera centrada) "
                             "ou faixa com o centro da imagem quando ela não estiver disponível")
    parser.add_argument('--audit-every', type=int, default=0,
                        help='Salva 1 a cada N inferências como imagem + linha em CSV para conferência manual do TARGET')
    parser.add_argument('--target-max-dist', type=float, default=0.15,
                        help='Distância horizontal máxima semáforo-faixa para ser TARGET (fração da largura)')
    parser.add_argument('--target-margin', type=float, default=0.05,
                        help='Diferença mínima entre o 1º e o 2º candidato para não ser ambíguo (fração da largura)')
    parser.add_argument('--max-frames', type=int, default=0, help='Processa só os N primeiros frames (0 = todos)')
    parser.add_argument('--save', action='store_true', help='Salvar o resultado em vídeo (ver --output)')
    parser.add_argument('--output', type=str, default='output.mp4', help='Arquivo do vídeo salvo com --save')
    parser.add_argument('--log', type=str, default=None,
                        help='Arquivo JSON com versões, pesos, comando e métricas (padrão: resultados/<video>_<data>.json)')
    parser.add_argument('--no-display', action='store_true', help='Não abre janela (útil para medir desempenho)')
    parser.add_argument('--display-scale', type=float, default=0.5, help='Escala de tamanho da janela de exibição (0.5 = metade do tamanho)')
    return parser.parse_args(argv)


def nome_da_execucao(args):
    if args.log:
        return os.path.splitext(os.path.basename(args.log))[0]
    video = os.path.splitext(os.path.basename(args.video))[0]
    return f"{video}_{datetime.datetime.now():%Y%m%d_%H%M%S}"


def percorrer(cap, pipeline, saidas, estatisticas, args, fps):
    """Laço principal. Devolve (quadros processados, tempo de cada quadro)."""
    quadros, tempos, cena = 0, [], None
    escala = max(1.0, cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 900)
    try:
        while not args.max_frames or quadros < args.max_frames:
            ok, quadro = cap.read()
            if not ok:
                break
            inicio = time.perf_counter()
            inferiu = quadros % (args.skip_frames + 1) == 0
            if inferiu:
                cena = pipeline.processar(quadro)
                estatisticas.contar(cena)
            anotado = quadro.copy()
            desenhar_semaforos(anotado, cena)
            desenhar_referencia(anotado, cena.referencia)
            tempos.append(time.perf_counter() - inicio)

            recentes = tempos[-30:]
            desempenho = (f"Proc: {len(recentes) / sum(recentes):.1f} FPS (video {fps:.0f}) | "
                          f"{args.device}, imgsz {args.imgsz}")
            desenhar_painel(anotado, linhas_do_painel(cena, desempenho, inferiu), escala)

            processado = QuadroProcessado(quadros, quadro, anotado, cena, inferiu)
            if not all([saida.receber(processado) for saida in saidas]):
                break
            quadros += 1
    except KeyboardInterrupt:
        print("\n⏹️ Execução interrompida pelo usuário (CTRL+C). Salvando vídeo...")
    finally:
        cap.release()
        for saida in saidas:
            saida.fechar()
    return quadros, tempos


def main(argv=None):
    args = ler_argumentos(argv)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"❌ Não foi possível abrir o vídeo: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    largura, altura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    modelo = pick_model(args.model)
    print(f"🧠 Modelo: {modelo} | dispositivo: {args.device} | imgsz: {args.imgsz}")
    try:
        detector = DetectorRTDETR(modelo, args.imgsz, args.device, args.conf)
    except ModeloSemSemaforo as erro:
        sys.exit(f"❌ {erro}")
    pipeline = PipelineSemaforos(detector, escolher_estrategia(detector.sabe_cor), LaneTracker(args.lane_memory),
                                 args.target_ref, args.target_max_dist, args.target_margin, args.lane_roi_bottom)

    execucao = nome_da_execucao(args)
    gravador = GravadorDeVideo(args.output, fps, largura, altura) if args.save else None
    saidas = [gravador] if gravador else []
    if args.audit_every:
        saidas.append(AuditoriaDoAlvo(os.path.join('resultados', f'auditoria_{execucao}'), args.audit_every))
    if not args.no_display:
        saidas.append(Janela(args.display_scale))

    estatisticas = Estatisticas()
    quadros, tempos = percorrer(cap, pipeline, saidas, estatisticas, args, fps)

    por_quadro, inferencia = timing_stats(tempos), timing_stats(pipeline.tempos_inferencia)
    realtime = tempo_real(tempos, fps)
    if realtime:
        print(f"⏱️ Processamento: {realtime['processing_fps']} FPS (vídeo: {fps:.1f} FPS) | "
              f"quadro médio {por_quadro['mean_ms']} ms, p95 {por_quadro['p95_ms']} ms | "
              f"inferência média {inferencia['mean_ms']} ms")

    registro = {
        "timestamp": datetime.datetime.now().isoformat(timespec='seconds'),
        "command": " ".join(["python"] + sys.argv),
        "args": vars(args),
        "environment": environment_info(),
        "model": {"path": modelo, "sha256": file_sha256(modelo) if os.path.exists(modelo) else None,
                  "classes": detector.nomes, "traffic_light_classes": detector.classes},
        "video": {"path": args.video, "width": largura, "height": altura, "fps": fps},
        "output_video": gravador.caminho if gravador else None,
        "frames_processed": quadros,
        "inferences": pipeline.inferencias,
        "timing": {"per_frame": por_quadro, "inference_and_tracking": inferencia},
        "realtime": realtime,
        **estatisticas.resumo(),
    }
    caminho = args.log or os.path.join('resultados', f"{execucao}.json")
    os.makedirs(os.path.dirname(caminho) or '.', exist_ok=True)
    with open(caminho, 'w') as fh:
        json.dump(registro, fh, indent=2, ensure_ascii=False, default=str)
    print(f"📝 Registro da execução salvo em {caminho}")


if __name__ == "__main__":
    main()
