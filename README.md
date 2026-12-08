# VerIdade

> Triagem de menores de idade em verificação facial, alinhada ao ECA Digital (Lei 15.211/2025).
> Reprodução em escala reduzida de *"Underage Detection through a Multi-Task and MultiAge Approach for Screening Minors in Unconstrained Imagery"* (Gaul et al., 2025), com contribuição própria e solução completa de MLOps.

**Disciplina:** Aprendizado de Máquina · CESAR School · 2026.2 · Turma B · Tema 1

**Google Sites do projeto:** https://sites.google.com/cesar.school/veridade-cesar

## Integrante

| Nome | GitHub |
|---|---|
| Rodrigo Torres Galindo Filho | [@Rodrigotorres1](https://github.com/Rodrigotorres1) |

## Descrição

O ECA Digital proíbe a autodeclaração de idade, e a Europa segue na mesma direção (DSA, art. 28). Isso coloca modelos de estimativa facial de idade no centro do debate: quão bem distinguem menores de adultos e onde falham.

O **VerIdade** simula uma rede de **totens de verificação de idade**. Cada totem calcula no próprio dispositivo o embedding facial (FaRL) e publica **apenas esse vetor** via MQTT, nunca a foto. O Airflow processa as capturas a cada minuto: valida, disponibiliza as amostras rotuladas para retreino, chama a API com o modelo **MultiAge** (idade estimada + decisão em 6 limiares legais) e monitora o desempenho, registrando tudo no MLflow. Um dashboard acompanha a solução em tempo real.

**Reprodução (Tema 1):** FaRL congelado + MLP pequeno com cabeça de idade e cabeças binárias de menoridade (12, 15, 18 e 21 anos), comparando "só idade" com "idade + cabeças" pelo F2 com recall de 0,99 (falso adulto de 1%). Treino no UTKFace, teste externo no FG-NET.

**Contribuição:** cabeças dedicadas aos limiares legais de **13 e 16 anos**. Hipótese registrada antes dos experimentos, uma mudança por vez, mesmos splits, 3 sementes e IC de 95% por bootstrap pareado. Resultado: ganho significativo em 16 anos (+0,011 de F2) sem piora em 18; resultado negativo em 13 anos, analisado no relatório.

O relatório completo (template SBC) está em [`reports/`](reports/).

## Como executar

### Opção 1 · Rodar a solução completa (recomendado para avaliação)

Pré-requisito: [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado e aberto.

```bash
git clone https://github.com/Rodrigotorres1/veridade.git
cd veridade
docker compose up --build
```

Não é preciso baixar datasets nem rodar notebooks: o repositório já traz o modelo final (`models/multiage`), os experimentos do MLflow (`mlruns/`) e um arquivo de demonstração com os embeddings das imagens de teste (`data/demo/`), que o totem simulado publica via MQTT. O primeiro build leva de 5 a 10 minutos (download das imagens e do PyTorch). Depois de 1 a 2 minutos, as predições aparecem no dashboard.

| Serviço | Endereço | Login |
|---|---|---|
| Dashboard | http://localhost:8501 | |
| API (documentação interativa) | http://localhost:8000/docs | |
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | |

> No MLflow 3, clique em **Model training** (canto superior esquerdo) para ver os experimentos e as métricas.

Se o login do Airflow não funcionar na primeira subida, crie o usuário com:

```bash
docker exec veridade-airflow airflow users create --username admin --password admin --firstname Admin --lastname VerIdade --role Admin --email admin@veridade.local
```

Para parar: `docker compose down` (mantém o banco) ou `docker compose down -v` (apaga o banco).

### Opção 2 · Reproduzir os experimentos do zero

1. Baixe o **UTKFace Aligned & Cropped** (`UTKFace.tar.gz`, disponível em huggingface.co/datasets/py97/UTKFace-Cropped) e o **FG-NET** (`FGNET.zip`, nomes no formato `001A02.JPG`) e coloque em `MyDrive/projeto-ml/raw/` no Google Drive
2. Rode no Google Colab, nesta ordem:
   - `01_extracao_embeddings_colab.ipynb` (com GPU): extrai os embeddings FaRL e congela os splits
   - `02_eda.ipynb`: análise exploratória
   - `03_modelagem_classica.ipynb`: baseline, 5 modelos, validação e otimização
   - `04_reproducao_contribuicao.ipynb`: MultiAge (reprodução e contribuição)
3. Copie `features_farl.parquet` para `data/processed/`. Com ele presente, o totem passa a usá-lo no lugar do arquivo de demonstração
4. Para regenerar o arquivo de demonstração: `docker compose run --rm totem python embedded/gerar_demo.py`

## Arquitetura

```
 ┌──────────────┐  MQTT (QoS 1)   ┌───────────┐     ┌──────────┐     ┌────────────┐
 │ totem        │ ──────────────▶ │ mosquitto │ ──▶ │ ingestor │ ──▶ │ PostgreSQL │
 │ (embarcado   │ veridade/totem/ └───────────┘     └──────────┘     └─────┬──────┘
 │  simulado)   │ <id>/captura                                              │
 └──────────────┘                                                           │
          ┌──────────────────── Airflow (a cada 1 min) ────────────────────┘
          │ buscar_pendentes → validar ─┬─▶ disponibilizar_treino (amostras_treino)
          │                             └─▶ inferir → monitorar → registrar_mlflow
          ▼                                    │                        │
    ┌───────────┐  POST /predict/lote          ▼                        ▼
    │ API       │ ◀──────────────────   ┌────────────┐            ┌──────────┐
    │ FastAPI + │                       │ PostgreSQL │            │ MLflow   │
    │ MultiAge  │                       └────────────┘            └──────────┘
    └─────┬─────┘
          ▼
    ┌───────────┐
    │ Dashboard │  Streamlit, atualização automática
    └───────────┘
```

| Serviço | Pasta | Função |
|---|---|---|
| `totem` | `embedded/totem.py` | Sistema embarcado simulado: publica embeddings de imagens nunca vistas no treino |
| `mosquitto` | `docker/mosquitto` | Broker MQTT |
| `ingestor` | `embedded/ingestor.py` | Assina o MQTT e grava as capturas como "pendentes" |
| `postgres` | `docker/postgres` | Capturas, predições, amostras para treino e monitoramento (+ metadados do Airflow) |
| `airflow` | `dags/` | DAG `veridade_pipeline`: ingestão, validação, disponibilização para treino, inferência, monitoramento e registro no MLflow |
| `api` | `api/` | FastAPI com o MultiAge final (`models/multiage`) |
| `mlflow` | `docker/mlflow` | Experimentos dos notebooks (01 a 05) + monitoramento de produção (06) |
| `dashboard` | `app/` | Streamlit com métricas, decisões por limiar e saúde do modelo |

## Experimentos no MLflow

| Experimento | Conteúdo |
|---|---|
| `01-baseline` | Regressão Logística |
| `02-comparacao-modelos` | KNN, Árvore, Random Forest, AdaBoost, MLP, validação cruzada, LOO e modelos otimizados |
| `03-otimizacao-hiperparametros` | Grid Search (KNN) e Optuna (MLP e Random Forest), uma execução por tentativa |
| `04-reproducao-multiage` | MultiAge "só idade" (A) e multi-task do artigo (B), 3 sementes cada |
| `05-contribuicao-limiares-legais` | MultiAge com cabeças de 13 e 16 anos (C), 3 sementes |
| `06-monitoramento-producao` | Criado pelo Airflow: uma execução por rodada da DAG |

Os modelos do KNN e do Random Forest não são salvos como artefato por causa do tamanho (o KNN guarda os embeddings de treino); seus parâmetros, métricas e figuras estão registrados. O modelo vencedor dos clássicos está registrado como `veridade-classico`.

## Notebooks

| Notebook | Conteúdo |
|---|---|
| `01_extracao_embeddings_colab` | Extração dos embeddings FaRL (Colab, GPU) e splits congelados |
| `02_eda` | Análise exploratória: 8 figuras interpretadas, qualidade dos dados e decisões de tratamento |
| `03_modelagem_classica` | Baseline + KNN, Árvore, RF, AdaBoost e MLP; holdout, 5-fold estratificado, LOO, overfitting, Grid Search e Optuna |
| `04_reproducao_contribuicao` | MultiAge: só idade × multi-task × multi-task + 13/16 anos, 3 sementes e bootstrap pareado |

## Estrutura

```
api/         API de inferência (FastAPI)
app/         dashboard (Streamlit)
dags/        DAG do Airflow (lógica em veridade_tarefas.py)
data/        raw/ e processed/ fora do git; demo/ = embeddings de teste para a demonstração
docker/      configuração do Mosquitto, Postgres e MLflow
embedded/    totem simulado, ingestor MQTT e gerador do arquivo de demonstração
mlruns/      MLflow (experimentos 01 a 05)
models/      modelo final (MultiAge C, seed 0) e limiares de operação
notebooks/   01 a 04
reports/     relatório em PDF (template SBC) e evidências de execução
src/         código compartilhado: config, dados, modelos, treino e avaliação
```

## Considerações éticas e licença dos dados

- **Privacidade desde a concepção:** os totens enviam só o embedding; nenhuma imagem é transmitida, armazenada ou exibida
- **Dados:** UTKFace e FG-NET são de uso não comercial em pesquisa. As imagens não são redistribuídas. O arquivo `data/demo/capturas_demo.parquet` contém apenas, para as imagens de teste, a idade, a origem e o embedding FaRL de 512 números (sem imagens, nomes de arquivo, gênero ou grupo racial), para fins exclusivamente acadêmicos
- **Viés:** a taxa de falso adulto variou entre grupos raciais no teste (0% a 4,35%), com amostras pequenas; discutido no relatório
- **Limites:** a estimativa facial de idade não é prova de idade; o sistema é uma triagem que encaminha casos duvidosos para verificação adicional
