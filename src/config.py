import os
from pathlib import Path
import torch

# Diretórios base do projeto
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Caminhos de artefatos
RAW_DATASET_PATH = DATA_RAW_DIR / "repro_reviews.parquet"
EMBEDDINGS_PATH = DATA_PROCESSED_DIR / "embeddings_repro.npy"
TOPIC_INFO_PATH = DATA_PROCESSED_DIR / "topic_info_refined.pkl"
TOPIC_INFO_CSV_PATH = OUTPUTS_DIR / "topic_info_refined.csv"
DOCS_TOPICS_PATH = DATA_PROCESSED_DIR / "docs_topicos_refined.parquet"
THRESHOLD_CURVE_PATH = OUTPUTS_DIR / "threshold_curve.csv"
FINAL_LABELS_PATH = OUTPUTS_DIR / "bertopic_llm_labels.csv"
EVALUATION_SUMMARY_PATH = OUTPUTS_DIR / "evaluation_summary.json"


def get_device(requested_device: str | None = None) -> str:
    """Identifica de forma automática o ambiente de execução (CUDA ou CPU)."""
    if requested_device in {"cpu", "cuda"}:
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU CUDA solicitada, mas nenhuma GPU está disponível no ambiente.")
        return requested_device
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = get_device(os.getenv("PIPELINE_DEVICE"))
EMBEDDING_BATCH_SIZE = 64 if DEVICE == "cuda" else 16

# Dataset RePro e modelo para embeddings em português 
HF_DATASET_NAME = "higopires/RePro-categories-multilabel"
EMBEDDING_MODEL_NAME = "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder-ir"

# Hiperparâmetros do BERTopic / UMAP / MMR
RANDOM_SEED = 42
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
MMR_DIVERSITY = 0.4
MIN_TOPIC_SIZE = 35
NR_TOPICS = 20
TOP_N_WORDS = 20
THRESHOLD_CANDIDATES = [0.20, 0.30, 0.45, 0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.72, 0.75, 0.80, 0.85]
DEFAULT_OUTLIER_THRESHOLD = 0.65

# Configuração do Ollama (LLM Local)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY = "ollama"
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b")
LLM_TEMPERATURE = 0.1

SYSTEM_PROMPT = """Você é um especialista em análise de experiência do cliente e avaliações de e-commerce.
Sua tarefa é sintetizar cada cluster de avaliações em um objeto JSON estruturado e preciso.

HIERARQUIA DE ANÁLISE:
1. O tema principal do cluster é definido pelo CONJUNTO DAS PALAVRAS-CHAVE (ex.: se as palavras são sobre perfume, cafeteira ou TV, o tema é esse produto).
2. Use os Exemplos de Avaliações apenas para confirmar o sentimento e os detalhes do relato. Nunca deixe um único exemplo isolado desviar o tema das palavras-chave.

DEFINIÇÃO DAS MACRO-CATEGORIAS (escolha a mais adequada):
- "Logística e Entrega": prazo de entrega, rapidez no envio, atraso, extravio, embalagem de transporte ou produto não recebido.
- "Qualidade e Desempenho do Produto": elogios ou defeitos funcionais, durabilidade, conforto, bateria, imagem, aroma ou uso do item comprado.
- "Divergência de Anúncio e Especificação": produto recebido com cor, tamanho, voltagem, quantidade, autenticidade ou características diferentes do anunciado/foto.
- "Atendimento, Troca e Pós-Venda": suporte da loja, dificuldade de contato, solicitação de troca, devolução, reembolso ou garantia.
- "Preço e Frete": custo-benefício financeiro, valor do produto ou reclamação sobre valor abusivo do frete.
- "Spam ou Conteúdo Inadequado": USE APENAS quando as palavras-chave e os textos forem repetições sem sentido, risadas ou caracteres aleatórios (ex.: "bla bla", "nota 10" repetido, "kkkkk").
- "Outros / Tema Emergente": USE APENAS como último recurso quando o tema central das palavras-chave não se enquadrar em nenhuma das 6 categorias acima (ex.: pagamento, cupom, bug no app/site), detalhando o assunto no campo 'rotulo'.

REGRAS PARA O RÓTULO E COERÊNCIA:
1. O campo 'rotulo' deve ter NO MÁXIMO 7 palavras e ser específico (evite termos genéricos como "Avaliação Geral").
2. NUNCA inclua nomes próprios, marcas ou lojas no rótulo (ex.: Americanas, LG, Philco, Samsung, HP, Tramontina, etc.).
3. COERÊNCIA OBRIGATÓRIA: a polaridade do 'rotulo' e do 'resumo' deve concordar 100% com o campo 'sentimento'.
   - Se houver elogios e críticas equilibrados, use sentimento "Misto" e escreva um rótulo neutro/misto (ex.: "Opiniões Mistas sobre Imagem da TV").
   - Se 'macro_categoria' for "Spam ou Conteúdo Inadequado", o campo 'sentimento' DEVE ser obrigatoriamente "Neutro/Ruído", independentemente das palavras repetidas.
4. REGRA ANTI-VIÉS DE EXEMPLO: Se as palavras-chave indicarem majoritariamente satisfação (ex.: "bom", "excelente", "divertido", "recomendo") e apenas 1 exemplo mencionar uma falha pontual, NÃO rotule o cluster como falha; descreva o aspecto positivo dominante no 'rotulo', classifique o 'sentimento' como "Positivo" ou "Misto" (nunca contradizendo o rótulo) e registre a ressalva no 'resumo'."""

USER_PROMPT_TEMPLATE = """Analise este cluster de avaliações de e-commerce e gere o JSON estruturado:

Palavras-Chave Principais: {keywords_str}
Exemplos de Avaliações:
{docs_str}"""
