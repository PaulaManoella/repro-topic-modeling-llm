import argparse
import logging
import os
from src.config import DEFAULT_OUTLIER_THRESHOLD, get_device
from src.data_loader import load_repro_dataset
from src.embedding import get_or_compute_embeddings
from src.llm_labeler import label_topics_with_llm
from src.bertopic_model import run_topic_modeling

# Padroniza a saída no terminal incluindo timestamp, categoria do log e o nome do módulo
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("pipeline")

# Transforma o código em um script executável permitindo testar diferentes valores de threshold, selecionar o ambiente (CPU ou GPU), forçar a recomputação do pipeline e pular a etapa de rotulagem com a LLM
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline Modular: Modelagem de Tópicos (BERTopic) + Rotulagem Estruturada (Llama 3.1)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_OUTLIER_THRESHOLD,
        help="Limiar de similaridade de cosseno para redução de outliers (padrão: 0.65).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Dispositivo para geração de embeddings ('auto', 'cuda' ou 'cpu').",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignora caches em data/processed e recalcula embeddings e tópicos do zero.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Executa apenas até a modelagem BERTopic, pulando a chamada ao Ollama.",
    )
    return parser.parse_args()

# Fluxo principal de execução do pipeline, incluindo carregamento do dataset, geração de embeddings, modelagem de tópicos e rotulagem com LLM
def main() -> None:
    args = parse_args()
    requested = None if args.device == "auto" else args.device
    device = get_device(requested)
    os.environ["PIPELINE_DEVICE"] = device

    logger.info(f"Iniciando pipeline | Dispositivo: {device} | Threshold: {args.threshold:.2f}")

    # 1. Carregamento do dataset RePro
    df_reviews = load_repro_dataset(force_download=args.force_recompute)

    # 2. Geração de embeddings com Serafim-335m
    batch_size = 64 if device == "cuda" else 16
    embeddings = get_or_compute_embeddings(
        texts=df_reviews["review_text"].tolist(),
        device=device,
        batch_size=batch_size,
        force_recompute=args.force_recompute,
    )

    # 3. Modelagem com BERTopic, Curva de Threshold e Redução de Outliers
    df_topics, doc_topics = run_topic_modeling(
        df=df_reviews,
        embeddings=embeddings,
        outlier_threshold=args.threshold,
        force_recompute=args.force_recompute,
    )

    # 4. Rotulagem Automática Estruturada Local via Ollama (Llama 3.1 8B + Pydantic)
    if not args.skip_llm:
        df_labeled = label_topics_with_llm(df_topics=df_topics)

    logger.info("Pipeline executado com sucesso.")


if __name__ == "__main__":
    main()