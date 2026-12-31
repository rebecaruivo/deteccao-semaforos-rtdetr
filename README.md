# 🚦 Detecção de semáforos com RT-DETR: avaliação com gabarito e ajuste fino no LISA

Detecção e classificação de cor de semáforos em vídeo de direção, com escolha do semáforo que vale para a faixa do carro (TARGET).

Este repositório é a minha continuação de um projeto que já existia (créditos no [fim da página](#origem-do-projeto-e-créditos)).
Quando entrei, o sistema media **velocidade**, mas não **acerto**: nenhuma demo tinha gabarito, o modelo era o pré-treinado
no COCO e a cor vinha de uma regra de HSV. Meu trabalho foi criar a régua, corrigir o dataset, ajustar o modelo e
medir cada decisão.

![Semáforos encontrados e com a cor certa: de 41% para 76% de dia e de 26% para 73% à noite](docs/imagens/antes-depois.png)

**Onde está cada coisa:** o código fica em `semaforos/`, uma pasta por etapa, na ordem do trabalho.

| Pasta | O que tem |
|---|---|
| [`semaforos/dados`](semaforos/dados) | conversão dos datasets |
| [`semaforos/treino`](semaforos/treino) | ajuste fino e exportação do modelo |
| [`semaforos/inferencia`](semaforos/inferencia) | o sistema de vídeo |
| [`semaforos/avaliacao`](semaforos/avaliacao) | métricas com gabarito |
| [`resultados`](resultados) · [`docs`](docs) · [`tests`](tests) | números de cada experimento, metodologia e testes |

## Resultado

Medido nas sequências oficiais de teste do LISA (2.491 imagens de dia, 3.594 de noite).
"Ponta a ponta" = semáforo encontrado **e** com a cor certa.

| Configuração | Ponta a ponta, dia / noite | Tempo por imagem |
|---|---|---|
| Ponto de partida: RT-DETR-L do COCO + cor por HSV | 41% / 26% | — |
| Ajustado no LISA, 640 px | 67–69% / 60–68% | 32 ms (RTX 5060 Ti) · 470 ms (CPU, OpenVINO FP32) |
| Ajustado no LISA, 960 px | 72% / 64% | 44 ms (RTX 5060 Ti) |
| **Ajustado no LISA, 960 px + recortes ampliados** | **76% / 73%** | 216 ms (RTX 5060 Ti) |

- A cor dada pelo modelo está certa em **99,8%** dos semáforos encontrados (o HSV errava metade dos verdes de dia).
- Quando o sistema aponta um TARGET, acerta em **94%** dos casos conferidos, e passou a decidir em **60%** dos quadros com semáforo para o carro (antes 15%).
- O sistema completo (detecção, rastreamento, faixa e TARGET) roda a ~25 quadros por segundo numa GPU T4.

Metodologia e números completos: [`docs/avaliacao.md`](docs/avaliacao.md). Vídeo curto do sistema antes do ajuste fino, com o modelo do COCO: [`demos/`](demos/demo_curta_openvino_fp32_640.mp4).

## O que eu fiz

### 1. Corrigi o dataset
O conversor do LISA tinha três problemas que inflavam as métricas e confundiam o treino:
- **duas caixas por semáforo** (lia as anotações do semáforo inteiro e da lâmpada juntas);
- **vazamento entre treino e validação** (separação aleatória por quadro, com quadros quase idênticos dos dois lados); passei a separar **por clipe**;
- **teste oficial misturado ao treino**; agora as sequências de teste ficam só no teste, separadas em dia e noite.

### 2. Criei a avaliação com gabarito
`evaluate.py` e `eval_metrics.py`: AP50 de detecção, mAP50 por cor, precisão, recall e acerto de cor no ponto de operação do vídeo,
recall por tamanho de semáforo e tempo por imagem, comparando modelos nas mesmas imagens. Um experimento de controle
(caixas do modelo novo, cor do HSV antigo) separou quanto do ganho vinha de **encontrar** melhor e quanto de **classificar a cor** melhor.

### 3. Ajustei o modelo e testei cada hipótese
- Ajuste fino do RT-DETR-L no LISA (Colab e Kaggle), com receita fixa para comparações justas.
- **640 × 960 × 1280 px**: treinar com imagem maior melhora os semáforos médios e grandes, mas não os pequenos. 960 px é o ponto de equilíbrio.
- **Recortes ampliados na inferência** (`tiling.py`): primeiro experimento a melhorar os semáforos minúsculos à noite (**32% → 47%**).
- **CPU**: OpenVINO FP32 mantém o acerto e é 35% mais rápido que o PyTorch; INT8 calibrado no LISA perde ~30% de detecção. Recomendação documentada para cada caso.

### 4. Inspecionei os erros
`inspecionar_erros.py` gera pranchas com falsos positivos e semáforos perdidos. A inspeção mostrou que a maior parte
dos "falsos positivos" do dia são semáforos reais sem anotação: a precisão medida é um limite inferior.

### 5. Melhorei e conferi a escolha do TARGET
- **Memória da faixa** (`LaneTracker`): a referência da faixa fica disponível em 69% das inferências da demo (antes 14%).
- Modo **faixa ou centro da imagem**, escolhido por **conferência às cegas** (`conferencia_cega.py`) de 186 quadros dos vídeos do LISA,
  sem saber qual modo gerou cada imagem. Virou o padrão. (A conferência foi feita com apoio de IA; uma conferência humana de uma amostra é a validação natural.)

### 6. Medi a incerteza
- `bootstrap.py`: intervalo de confiança de 95% por bootstrap **em blocos** (quadros vizinhos não são independentes) e comparação pareada entre configurações.
- `docs/protocolo-avaliacao.md`: decisões tomadas na validação, teste medido uma vez.
- `convert_bosch_to_detection.py`: conversor do Bosch Small Traffic Lights, com validação por trechos, para ter mais dados independentes e mais semáforos pequenos.

## Estrutura do repositório

```text
semaforos/
  dados/        conversão dos datasets LISA e Bosch; montagem dos vídeos de teste
  treino/       ajuste fino do RT-DETR-L e exportação para ONNX/OpenVINO
  inferencia/   sistema de vídeo: detecção, recortes ampliados, faixa, cor e TARGET
  avaliacao/    métricas com gabarito, intervalos de confiança, inspeção de erros, conferência às cegas
tests/          testes que rodam sem GPU e sem o dataset
notebooks/      treino e avaliação no Colab e no Kaggle
resultados/     números de cada experimento (JSON) e pranchas de erros
docs/           metodologia, protocolo e como reproduzir
demos/          vídeo curto do sistema antes do ajuste fino
cpp_runner/     esqueleto em C++ para rodar o modelo exportado
```

### Arquitetura

O código que decide não conhece a biblioteca de detecção nem os arquivos de saída. As dependências apontam para
`semaforos/dominio.py`, que não importa nada do projeto.

```text
run_video_detection.py   monta as peças e percorre o vídeo
        │
        ▼
pipeline.py   quadro → Cena (semáforos, cores, faixa e TARGET)
   ├── detector.py         Adapter: único arquivo que conhece o Ultralytics
   ├── cor.py              Strategy: cor pela classe do modelo ou por HSV
   ├── historico.py        votação da cor ao longo do tempo
   ├── lane_detection.py   faixa do carro, com memória
   └── alvo.py             regra geométrica do TARGET
        │
        ▼
saidas.py     Observer: vídeo, quadros para conferência e janela recebem cada quadro
```

- **Adapter:** trocar o RT-DETR por outro detector mexe só em `detector.py`. Vídeo, avaliação e inspeção de erros usam o mesmo adaptador.
- **Strategy:** é o que permite o experimento de controle da avaliação, com as caixas do modelo novo e a cor do HSV.
- **Injeção de dependência:** o pipeline recebe as peças prontas, então os testes rodam com um detector falso, sem GPU nem pesos.

## Como rodar

```bash
pip install -r requirements.txt

# dataset LISA em data/archive
python -m semaforos.dados.convert_lisa_to_detection --stride 5 --test-stride 3

# treino e avaliação no teste
python -m semaforos.treino.train_detection --imgsz 960 --patience 0
python -m semaforos.avaliacao.evaluate --model runs/detect/train/weights/last.pt --name lisa_960 --imgsz 960 --device 0
python -m semaforos.avaliacao.evaluate --model runs/detect/train/weights/last.pt --name lisa_960_tiles2 --imgsz 960 --device 0 --tiles 2

# vídeo (TARGET com faixa ou centro da imagem é o padrão)
python -m semaforos.inferencia.run_video_detection --video seu_video.mp4 --skip-frames 1 --save
```

Passo a passo completo (Colab, Kaggle, avaliação e conferência): [`docs/como-reproduzir.md`](docs/como-reproduzir.md).
Testes: `python -m pytest`.

## Stack
Python · Ultralytics (RT-DETR) · OpenCV · OpenVINO / ONNX · NumPy · Pandas · datasets LISA e Bosch Small Traffic Lights

## Origem do projeto e créditos

O projeto passou por três etapas, separadas também no histórico do git:

| Etapa | Autoria | Commits |
|---|---|---|
| Base: conversor do LISA, treino e inferência em vídeo | Igor Gonçalves ([@Bolodarie](https://github.com/Bolodarie/traffic-lights-pro)) | dez/2025 |
| Sistema de vídeo: rastreamento ByteTrack, faixa (Canny + Hough), TARGET, cor por HSV, exportação ONNX/OpenVINO, esqueleto em C++ | João Lucas Morais Ortiz ([@JoaoLucasMoraisOrtiz](https://github.com/JoaoLucasMoraisOrtiz/semaforo-paeg)) | out/2026 |
| Avaliação com gabarito, correção do dataset, ajuste fino, recortes ampliados, conferência do TARGET e intervalos de confiança | Rebeca Ruivo Reis ([@rebecaruivo](https://github.com/rebecaruivo)) | dez/2026 |

Detalhes da etapa de João: [`docs/sistema-de-video.md`](docs/sistema-de-video.md). Para ver só as minhas mudanças: `git diff 142f6ee HEAD`.
