import logging
import unicodedata
from pathlib import Path
import nltk
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from src.config import (
    DEFAULT_OUTLIER_THRESHOLD,
    DOCS_TOPICS_PATH,
    MIN_TOPIC_SIZE,
    MMR_DIVERSITY,
    NR_TOPICS,
    RANDOM_SEED,
    THRESHOLD_CANDIDATES,
    THRESHOLD_CURVE_PATH,
    TOP_N_WORDS,
    TOPIC_INFO_CSV_PATH,
    TOPIC_INFO_PATH,
    UMAP_METRIC,
    UMAP_MIN_DIST,
)

logger = logging.getLogger(__name__)


def normalize_string(text: str) -> str:
    """Remove acentos e normaliza texto para minúsculas."""
    if not isinstance(text, str):
        return ""
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    return text.lower().strip()


def build_vectorizer() -> CountVectorizer:
    """Constrói CountVectorizer com stopwords em PT-BR e filtro contra alongamentos de caracteres (2 a 20 chars)."""
    nltk.download("stopwords", quiet=True)
    pt_stopwords = nltk.corpus.stopwords.words("portuguese")
    custom_stopwords = sorted(set(normalize_string(w) for w in pt_stopwords))

    return CountVectorizer(
        stop_words=custom_stopwords,
        strip_accents="unicode",
        token_pattern=r"(?u)\b[a-zA-Z]{2,20}\b",
    )


def run_topic_modeling(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
    force_recompute: bool = False,
    topic_info_path: Path = TOPIC_INFO_PATH,
    docs_topics_path: Path = DOCS_TOPICS_PATH,
    curve_path: Path = THRESHOLD_CURVE_PATH,
) -> tuple[pd.DataFrame, list[int]]:
    """
    Treina o modelo BERTopic para a modelagem de tópicos, define 20 tópicos a serem extraídos,
    registra a curva de sensibilidade de outliers e aplica o corte final.
    """

    # Verifica se os tópicos refinados já existem em cache os carrega
    if topic_info_path.exists() and docs_topics_path.exists() and not force_recompute:
        logger.info(f"Carregando tópicos refinados em cache de: {topic_info_path}")
        topic_info_refined = pd.read_pickle(topic_info_path)
        df_docs_topics = pd.read_parquet(docs_topics_path)
        return topic_info_refined, df_docs_topics["topic"].tolist()

    docs = df["review_text"].tolist()
    assert len(docs) == len(embeddings), "Tamanho de docs e embeddings diverge!"

    vectorizer_model = build_vectorizer()

    # Configura técnica UMAP para redução de dimensionalidade aplicando distância mínima, similaridade de cosseno e semente fixa para reprodutibilidade
    umap_model = UMAP(
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_SEED,
    )

    # Configura representação MMR para diversificação de palavras-chave dos tópicos
    representation_model = MaximalMarginalRelevance(diversity=MMR_DIVERSITY)

    logger.info(
        f"Treinando BERTopic (min_topic_size={MIN_TOPIC_SIZE}, nr_topics={NR_TOPICS})..."
    )

    # Instancia o modelo e seus respectivos hiperparâmetros, incluindo o modelo de vetorização, redução de dimensionalidade e representação de tópicos
    topic_model = BERTopic(
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        umap_model=umap_model,
        min_topic_size=MIN_TOPIC_SIZE,
        calculate_probabilities=False,
        top_n_words=TOP_N_WORDS,
        verbose=True,
    )

    # Treina modelo BERTopic e extrai tópicos iniciais, contabilizando outliers
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    initial_topics_count = len(set(topics)) - (1 if -1 in topics else 0)
    initial_outliers = topics.count(-1)
    logger.info(
        f"Tópicos iniciais: {initial_topics_count} | "
        f"Outliers iniciais: {initial_outliers} ({initial_outliers / len(topics):.2%})"
    )

    # Reduz o número de tópicos para o valor definido em NR_TOPICS
    topic_model.reduce_topics(docs, nr_topics=NR_TOPICS)
    topics_reduced = topic_model.topics_

    # Análise de sensibilidade do limiar de similaridade de cosseno para rastrear o melhor valor de threshold para redução de outliers
    logger.info("Executando curva de sensibilidade de threshold para redução de outliers...")
    curve_records = []
    for th in THRESHOLD_CANDIDATES:
        candidate_topics = topic_model.reduce_outliers(
            docs,
            topics_reduced,
            strategy="embeddings",
            embeddings=embeddings,
            threshold=th,
        )
        out_count = candidate_topics.count(-1)
        out_pct = out_count / len(docs)
        curve_records.append(
            {
                "threshold": round(th, 2),
                "outliers_remaining": out_count,
                "outliers_pct": round(out_pct * 100, 2),
                "assigned_docs": len(docs) - out_count,
            }
        )
        logger.info(f"Threshold {th:.2f} -> Outliers restantes: {out_count:4d} ({out_pct:.2%})")

    df_curve = pd.DataFrame(curve_records)
    df_curve.to_csv(curve_path, index=False, encoding="utf-8-sig")

    # Aplicação do threshold escolhido e redução de outliers, atualizando o modelo com os tópicos finais
    logger.info(f"Aplicando redução definitiva de outliers com threshold={outlier_threshold:.2f}...")
    final_topics = topic_model.reduce_outliers(
        docs,
        topics_reduced,
        strategy="embeddings",
        embeddings=embeddings,
        threshold=outlier_threshold,
    )

    topic_model.update_topics(
        docs,
        topics=final_topics,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
    )

    topic_info_refined = topic_model.get_topic_info()
    topic_info_refined.to_pickle(topic_info_path)
    topic_info_refined.to_csv(TOPIC_INFO_CSV_PATH, index=False, encoding="utf-8-sig")

    df_docs_out = df.copy()
    df_docs_out["topic"] = final_topics
    df_docs_out.to_parquet(docs_topics_path, index=False)

    logger.info(f"Tópicos refinados gerados com BERTopic salvos em: {topic_info_path}")
    return topic_info_refined, final_topics