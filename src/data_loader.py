import logging
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from src.config import HF_DATASET_NAME, RAW_DATASET_PATH

logger = logging.getLogger(__name__)

def load_repro_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Carrega o dataset RePro seguindo o padrão Cache-Aside:
    1. Lê de data/raw/repro_reviews.parquet se já existir localmente;
    2. Caso contrário, baixa o dataset do Hugging Face, trata e salva em data/raw/.
    """
    if raw_path.exists() and not force_download:
        logger.info(f"Carregando dataset local em cache: {raw_path}")
        df = pd.read_parquet(raw_path)
        logger.info(f"Total de avaliações únicas carregadas: {len(df)}")
        return df

    logger.info(f"Baixando dataset '{HF_DATASET_NAME}' via Hugging Face...")
    ds = load_dataset(HF_DATASET_NAME)
    df = pd.concat([ds[split].to_pandas() for split in ds.keys()], ignore_index=True)

    text_col = "review_text" if "review_text" in df.columns else "text"
    if text_col != "review_text":
        df = df.rename(columns={text_col: "review_text"})

    # Limpeza do DataFrame
    df = df.dropna(subset=["review_text"]).copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"] != ""].drop_duplicates(subset=["review_text"]).reset_index(drop=True)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    logger.info(f"Dataset pré-processado ({len(df)} avaliações únicas) salvo em: {raw_path}")

    return df