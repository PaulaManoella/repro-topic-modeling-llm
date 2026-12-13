import logging
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import (
    DEVICE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
)

logger = logging.getLogger(__name__)

def get_or_compute_embeddings(
    texts: list[str],
    emb_path: Path = EMBEDDINGS_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
    device: str = DEVICE,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    force_recompute: bool = False,
) -> np.ndarray:
    """
    Carrega os embeddings pré-calculados, se existirem, ou gera novos usando o modelo Serafim-335m
    adaptando automaticamente o ambiente (CUDA ou CPU) e o batch_size.
    """
    if emb_path.exists() and not force_recompute:
        logger.info(f"Carregando embeddings em cache de: {emb_path}")
        embeddings = np.load(emb_path)
        if len(embeddings) == len(texts):
            logger.info(f"Embeddings validados: shape={embeddings.shape}")
            return embeddings
        logger.warning(
            f"Divergência de tamanho (cache={len(embeddings)} vs docs={len(texts)}). Recalculando..."
        )

    logger.info(
        f"Gerando embeddings com '{model_name}' | device='{device}' | batch_size={batch_size}..."
    )
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)
    logger.info(f"Embeddings salvos em cache ({embeddings.shape}): {emb_path}")
    return embeddings