# Como reproduzir

Todos os comandos rodam a partir da raiz do repositório. Treino e avaliação completos pedem GPU; os notebooks
de `notebooks/` fazem o mesmo caminho no Colab e no Kaggle.

## 1. Dataset

Baixe o LISA Traffic Light Dataset em `data/archive` e converta. As sequências oficiais de teste ficam só no teste,
e treino e validação são separados por clipe.

```bash
python -m semaforos.dados.convert_lisa_to_detection --stride 5 --test-stride 3
```

## 2. Treino

```bash
python -m semaforos.treino.train_detection --imgsz 960 --patience 0
```

No Colab: `notebooks/treino_avaliacao_colab.ipynb`.

## 3. Avaliação com gabarito

```bash
python -m semaforos.avaliacao.evaluate --model runs/detect/train/weights/last.pt --name lisa_960 --imgsz 960 --device 0
python -m semaforos.avaliacao.evaluate --model runs/detect/train/weights/last.pt --name lisa_960_tiles2 --imgsz 960 --device 0 --tiles 2
```

Cada execução grava um relatório em `resultados/avaliacao_<nome>.json` e o resultado de cada imagem em
`resultados/registros_<nome>.json.gz`. Com os registros, dá para comparar dois modelos nas mesmas imagens:

```bash
python -m semaforos.avaliacao.bootstrap resultados/registros_lisa_960.json.gz resultados/registros_lisa_960_tiles2.json.gz
```

As decisões são tomadas na validação, e o teste é medido uma vez: [protocolo-avaliacao.md](protocolo-avaliacao.md).

## 4. Inspeção dos erros

```bash
python -m semaforos.avaliacao.inspecionar_erros --model runs/detect/train/weights/last.pt --name lisa --split test_day --device 0
```

Gera pranchas com falsos positivos e semáforos perdidos em `resultados/erros_<nome>_<divisão>/`.

## 5. Sistema de vídeo

```bash
python -m semaforos.dados.lisa_sequencia_para_video --root data/archive --sequence daySequence1 --out videos/daySequence1.mp4
python -m semaforos.inferencia.run_video_detection --video videos/daySequence1.mp4 --skip-frames 1 --save
```

## 6. Conferência às cegas do TARGET

Rode o vídeo com `--audit-every` para guardar quadros de cada modo e depois embaralhe-os:

```bash
python -m semaforos.avaliacao.conferencia_cega preparar resultados/auditoria_* --out resultados/conferencia_cega
```

Preencha a coluna `conferencia` de `conferencia.csv` sem abrir `chave.csv`:

| Código | Quando usar |
|---|---|
| `s` | o TARGET marcado é o semáforo da faixa do carro, com a cor certa |
| `c` | TARGET certo, cor errada |
| `n` | TARGET errado (semáforo de outra faixa ou de outra via) |
| `f` | havia um semáforo para a faixa do carro e nenhum foi marcado |
| `v` | nenhum TARGET, e de fato não havia semáforo para a faixa do carro |

```bash
python -m semaforos.avaliacao.conferencia_cega resumir resultados/conferencia_cega
```

## 7. Exportação para CPU

`notebooks/kaggle_parte2.ipynb` exporta para OpenVINO (FP32 e INT8) e mede acerto e tempo de cada versão.
