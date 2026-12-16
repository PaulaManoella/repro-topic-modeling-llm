# Modelagem de Tópicos & Rotulagem Zero-Shot com LLM - RePro dataset

> **De pesquisa publicada a pipeline modular:** Transformando **10.000 avaliações desestruturadas** de e-commerce em diagnósticos com **89,18% de cobertura**, **validação não supervisionada contra rótulos humanos** e execução **100% local**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![BERTopic](https://img.shields.io/badge/BERTopic-UMAP%20%7C%20HDBSCAN-009688)
![LLM](https://img.shields.io/badge/LLM-Llama%203.1%208B%20(Ollama)-000000)
![Pydantic](https://img.shields.io/badge/Structured%20Outputs-Pydantic-E92063)

---

## Contexto do Projeto e Publicação Científica

Este repositório consolida o pipeline desenvolvido para o artigo científico publicado:

> **📄 Artigo:** *Student Perception in AVALIA UFPA: A Hybrid Approach Using Topic Modeling and LLM-Based Automatic Labeling*  
> **🏛️ Publicado em:** *Anais do XXIII Encontro Nacional de Inteligência Artificial e Computacional - 2026*
> **🔗 Link:** *https://doi.org/10.5753/eniac.2026.31492*

Na pesquisa original, realizei uma **análise comparativa de algoritmos de modelagem de tópicos e técnicas de rotulagem com LLMs** em feedbacks discente em português da Universidade Federal do Pará. Este repositório disponibiliza a implementação refinada da melhor arquitetura identificada, estendida com **validação estruturada via Pydantic**, **calibração empírica de outliers** e **auditoria contra o *ground truth* humano** do dataset RePro.

---

## Destaques

* **89,18% de cobertura semântica (`8.918` docs em `19` tópicos)** com corte de similaridade de cosseno calibrado em `0.65`, evitando contaminação de clusters sem descartar cauda longa útil;
* **93,6% de alinhamento zero-shot na categoria `PRODUTO` e 85,5% em `INADEQUADA`** quando cruzado contra as 6 colunas anotadas por humanos no dataset RePro;
* **Descoberta além do gabarito original:** A rotulagem com Llama 3.1 8B isolou a categoria *Preço e Frete* (`93` docs), uma dimensão de negócio ausente na anotação original do RePro;
* **Zero custo de API e privacidade total:** Todo o processamento, embeddings `Serafim-335m` + `Llama 3.1 8B` via Ollama, roda localmente com saída JSON estruturada via `Pydantic`.

---

## Arquitetura do Pipeline

```text
RePro Dataset (10.000 avaliações únicas em PT-BR)
       │
       ▼
[1. Ingestão & Cache-Aside]  ──► data/raw/repro_reviews.parquet
       │
       ▼
[2. Embeddings Densos]        ──► Serafim-335m (data/processed/embeddings_repro.npy)
       │
       ▼
[3. Modelagem de Tópicos]     ──► UMAP + HDBSCAN + Consolidação (20 tópicos) + MMR
       │                          └─ Calibração de Outliers via Similaridade de Cosseno (threshold = 0.65)
       ▼
[4. Rotulagem Estruturada]    ──► Llama 3.1 8B (Ollama) + Contrato Pydantic (TopicLabelSchema)
       │
       ▼
[5. Validação Externa]        ──► Auditoria de Outliers & Alinhamento vs. Ground Truth (RePro)

```

---

## Resultados do Pipeline e Validação Empírica

### Visão Detalhada dos 19 Tópicos (BERTopic + Llama 3.1)

<details>
<summary><b>Ver tabela completa dos 19 tópicos rotulados pelo Llama 3.1</b></summary>

Abaixo estão os 19 tópicos válidos extraídos pelo BERTopic e rotulados pelo **Llama 3.1 8B** via *Structured Outputs* (`Pydantic`). Os dados completos com resumos e listas de palavras-chave estão em [`outputs/bertopic_llm_labels.csv`](outputs/bertopic_llm_labels.csv).

| Topic | Docs | Rótulo Llama 3.1 | Macro-Categoria | Sentimento | Top Keywords (c-TF-IDF / MMR) |
| :---: | :---: | :--- | :--- | :---: | :--- |
| `0` | `1475` | Entrega Rápida e Qualidade | Logística e Entrega | Positivo | entrega, prazo, antes, chegou, produto, rpida |
| `1` | `1774` | Atraso na Entrega | Logística e Entrega | Negativo | recebi, produto, americanas, ainda, at, dia |
| `2` | `1278` | Bom Celular com Bateria Curta | Qualidade e Desempenho do Produto | Positivo | aparelho, celular, bateria, cmera, bom, tela |
| `3` | `1525` | Produto de Qualidade Excelente | Qualidade e Desempenho do Produto | Positivo | produto, bom, recomendo, qualidade, excelente, gostei |
| `4` | `1400` | Bom Material e Qualidade | Qualidade e Desempenho do Produto | Positivo | produto, gua, bem, pouco, veio, tamanho |
| `5` | `222` | Escova de Cabelo Eficiente | Qualidade e Desempenho do Produto | Positivo | cabelo, cabelos, escova, secador, deixa, barba |
| `6` | `219` | Falsas Características da TV | Divergência de Anúncio e Especificação | Negativo | tv, imagem, smart, netflix, som, boa |
| `7` | `165` | Produto com Cor Diferente da Foto | Divergência de Anúncio e Especificação | Negativo | cor, veio, branco, azul, preto, foto |
| `8` | `105` | Livro Feminista Bem Escrito | Qualidade e Desempenho do Produto | Positivo | livro, livros, leitura, histria, ler, bem |
| `9` | `84` | Diferença entre Cartucho Original e Falso | Divergência de Anúncio e Especificação | Negativo | impressora, cartucho, impresso, cartuchos, tinta, hp |
| `10` | `105` | Cadeira com Falha de Conforto | Qualidade e Desempenho do Produto | Negativo | cadeira, carrinho, beb, cadeiras, cadeirinha, assento |
| `11` | `68` | Cafeteira Faz Café Quente | Qualidade e Desempenho do Produto | Positivo | caf, cafeteira, cafe, quente, jarra, cafezinho |
| `12` | `62` | Ruído de Caracteres Aleatórios | Spam ou Conteúdo Inadequado | Neutro/Ruído | nota, maisnunca, intil, bla, bom, oktudo |
| `13` | `93` | Frete muito caro não compensa | Preço e Frete | Negativo | frete, valor, reais, caro, preo, absurdo |
| `14` | `99` | Boneca de Qualidade | Qualidade e Desempenho do Produto | Positivo | brinquedo, crianas, boneca, filha, criana, amou |
| `15` | `60` | Perfume com Cheiro Forte e Problemas | Qualidade e Desempenho do Produto | Negativo | perfume, cheiro, fixao, agradvel, fragrncia, frasco |
| `16` | `57` | Mochila de boa qualidade | Qualidade e Desempenho do Produto | Positivo | mochila, bolsa, espaosa, material, maleta, zper |
| `17` | `64` | Jogo com Anúncio Falso | Divergência de Anúncio e Especificação | Negativo | jogo, jogar, online, jogabilidade, grficos, jogos |
| `18` | `63` | Bicicleta de Baixa Qualidade | Qualidade e Desempenho do Produto | Negativo | bicicleta, bike, pedal, guido, veio, qualidade |

</details>


### 1. Onde está a dor do cliente? 
Os 19 tópicos granulares foram sintetizados em **5 Macro-Categorias de CX**. Enquanto a qualidade do produto sustenta a satisfação (`95,5%` positiva), **Logística e Entrega** concentra a maior polarização operacional (`54,6%` de queixas). Já **Divergência de Anúncio** e **Preço/Frete** atuam como frentes exclusivamente detratoras.

| Categoria Rotulada com Llama 3.1 | Total | Positivo | Negativo | Neutro / Ruído | Diagnóstico |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qualidade e Desempenho do Produto** | **4.982** | 4.760 | 222 | 0 | Principal motor de satisfação da base. |
| **Logística e Entrega** | **3.249** | 1.475 | 1.774 | 0 | Principal gargalo operacional (atrasos e envio). |
| **Divergência de Anúncio e Especificação** | **532** | 0 | 532 | 0 | Cor, tamanho ou item diferente do prometido. |
| **Preço e Frete** | **93** | 0 | 93 | 0 | Custo-benefício e valor do frete. |
| **Spam ou Conteúdo Inadequado** | **62** | 0 | 0 | 62 | Ruído isolado no tópico `T12`. |

![Avaliações por Macro-Categoria e Sentimento](outputs/figures/02_macro_category_sentiment.png)

---

### 2. A LLM concorda com as anotações humanas originais do dataset?
Mesmo sem acessar as 6 colunas de anotações humanas do RePro durante a clusterização ou a rotulagem, a taxonomia *zero-shot* do Llama 3.1 convergiu com precisão para o *ground truth*:
- **Qualidade e Desempenho do Produto:** `93,6%` de correspondência com `PRODUTO`.
- **Logística e Entrega:** `73,7%` em `ENTREGA` e `25,0%` em `CONDICOESDERECEBIMENTO`.
- **Spam ou Conteúdo Inadequado (`T12`):** `85,5%` de correspondência com `INADEQUADA`.
- **Preço e Frete:** Distribui-se entre `PRODUTO` (`61,3%`) e `ENTREGA` (`53,8%`), capturando um tema ausente na anotação original.

![Alinhamento Semântico com Ground Truth](outputs/figures/04_ground_truth_alignment.png)

---

### 3. Por que `threshold = 0.65` na Similaridade de Cosseno?
A varredura de limiares de similaridade de cosseno identificou o ponto de cotovelo que preserva **89,18% de cobertura** enquanto isola **1.082 outliers (`10,82%`)** antes da degradação semântica dos clusters.

![Curva de Sensibilidade do Limiar de Similaridade](outputs/figures/01_threshold_sensitivity.png)

---

### 4. O que ficou nos Outliers? 
Auditar o cluster `-1` demonstrou que o corte `0.65` atuou como filtro de qualidade:
- **1,69x mais ruído isolado:** Avaliações `INADEQUADA` sobem de `3,82%` nos clusterizados para `6,47%` nos outliers.
- **Absorção logística:** Menções de `ENTREGA` caem de `34,35%` para `4,34%` nos outliers (`razão 0,13x`).
- **Cauda longa de foco único:** A presença de `PRODUTO` nos outliers (`77,08%`) acompanha exatamente a taxa base do dataset (`78,35%`, `razão 0,98x`), refletindo itens de nicho com apenas **1 rótulo humano** (`67,56%` dos outliers).

![Auditoria de Outliers](outputs/figures/03_outliers_audit.png)

---

## Estrutura do Repositório

```text
repro-topic-modeling-llm/
├── data/
│   ├── raw/                        # Dataset RePro higienizado (.parquet)
│   └── processed/                  # Embeddings (.npy) e tópicos refinados (.pkl / .parquet)
├── notebooks/
│   ├── 01_pipeline_execution.ipynb # Execução interativa do pipeline ponta a ponta
│   └── 02_results_evaluation.ipynb # Métricas, auditoria de outliers e validação externa
├── outputs/
│   ├── figures/                    # Visualizações exportadas para análise e documentação
│   ├── bertopic_llm_labels.csv     # Tabela final dos 19 tópicos rotulados pelo Llama 3.1
│   ├── threshold_curve.csv         # Dados da curva de sensibilidade de outliers
│   └── topic_info_refined.csv      # Metadados e palavras-chave c-TF-IDF/MMR
├── src/
│   ├── config.py                   # Parâmetros centrais, caminhos e prompts
│   ├── data_loader.py              # Ingestão e deduplicação com padrão Cache-Aside
│   ├── embedding.py                # Geração de embeddings densos (Serafim-335m)
│   ├── bertopic_model.py           # UMAP, HDBSCAN, MMR e calibração de threshold
│   └── llm_labeler.py              # Rotulagem via Ollama + Structured Outputs (Pydantic)
├── main.py                         # Orquestrador CLI do pipeline
└── requirements.txt                # Dependências do projeto
```

---

## Instalação e Configuração

### Pré-requisitos
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** instalado e em execução local com o modelo `llama3.1:8b`:
  ```bash
  ollama pull llama3.1:8b
  ollama serve
  ```

### Passo a Passo
```bash
# 1. Clonar o repositório
git clone [https://github.com/PaulaManoella/repro-topic-modeling-llm.git](https://github.com/PaulaManoella/repro-topic-modeling-llm.git)
cd repro-topic-modeling-llm

# 2. Criar e ativar o ambiente virtual
python -m venv .venv
# source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate         # Windows (PowerShell/CMD)

# 3. Instalar as dependências
pip install -r requirements.txt
```

---

## Como Executar

### Execução Completa (CLI)
Por padrão, o `main.py` detecta automaticamente se há GPU (`cuda`) disponível e reaproveita caches existentes em `data/` para evitar reprocessamento:

```bash
python main.py
```

### Opções de Linha de Comando
```bash
# Testar outro limiar de similaridade sem chamar o LLM
python main.py --threshold 0.70 --skip-llm

# Forçar recálculo completo do zero em CPU
python main.py --device cpu --force-recompute
```

### Reproduzindo os Gráficos e Análises
Após a execução do pipeline, abra e execute o notebook `notebooks/02_results_evaluation.ipynb` para regerar as 4 figuras em `outputs/figures/` e inspecionar as tabelas de validação cruzada contra o *ground truth* do RePro.

---

## Como Citar

Se este código ou os resultados forem úteis na sua pesquisa ou projeto, considere citar o artigo original:

```bibtex
@inproceedings{eniac2026_avalia_ufpa,
  author    = {Paula Manoella},
  title     = {Student Perception in AVALIA UFPA: A Hybrid Approach Using Topic Modeling and LLM-Based Automatic Labeling},
  booktitle = {Anais do XXIII Encontro Nacional de Inteligência Artificial e Computacional (ENIAC)},
  year      = {2026},
  doi       = {10.5753/eniac.2026.31492},
  url       = {[https://doi.org/10.5753/eniac.2026.31492](https://doi.org/10.5753/eniac.2026.31492)}
}
```