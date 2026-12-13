import logging
from pathlib import Path
from typing import Literal
import pandas as pd
import requests
from openai import OpenAI # Utilizada como cliente para a API do Ollama (LLM Local)
from pydantic import BaseModel, Field, model_validator # Utilizada para garantir que o modelo responda de forma estruturada e consistente em JSON
from src.config import (
    FINAL_LABELS_PATH,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    OLLAMA_API_KEY,
    OLLAMA_BASE_URL,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)

logger = logging.getLogger(__name__)


class TopicLabelSchema(BaseModel):
    """Contrato de saída estruturada da rotulagem automática de tópicos."""

    # Polaridade de sentimento do tópico
    sentimento: Literal["Positivo", "Negativo", "Misto", "Neutro/Ruído"] = Field(
        ...,
        description="Polaridade predominante do cluster. Deve ser 'Neutro/Ruído' para spam.",
    )

    # Macro categoria que deve ser atribuída ao tópico
    macro_categoria: Literal[
        "Logística e Entrega",
        "Qualidade e Desempenho do Produto",
        "Divergência de Anúncio e Especificação",
        "Atendimento, Troca e Pós-Venda",
        "Preço e Frete",
        "Spam ou Conteúdo Inadequado",
        "Outros / Tema Emergente",
    ] = Field(
        ...,
        description="Categoria macro que melhor representa o tema central das palavras-chave.",
    )

    # Rótulo curto e específico para o tópico
    rotulo: str = Field(
        ...,
        description="Rótulo curto (máx. 7 palavras), específico, coerente com o sentimento e sem marcas/nomes próprios.",
    )

    # Resumo objetivo do tópico em uma frase
    resumo: str = Field(
        ...,
        description="Resumo objetivo em 1 frase do relato predominante dos clientes.",
    )

    # Regra de validação adicional para garantir consistência entre macro_categoria e sentimento
    @model_validator(mode="after")
    def enforce_spam_sentiment_consistency(self) -> "TopicLabelSchema":
        if self.macro_categoria == "Spam ou Conteúdo Inadequado":
            self.sentimento = "Neutro/Ruído"
        return self


def format_representative_docs(docs: list[str], max_chars_per_doc: int = 450) -> str:
    """Seleciona até 3 documentos representativos do cluster, extraído pelo BERTopic, para contexto do LLM, normalizando quebras de linhas, múltiplos espaços e limita número de caracteres"""
    cleaned = []
    for i, doc in enumerate(docs[:3], start=1):
        snippet = " ".join(str(doc).split())[:max_chars_per_doc]
        cleaned.append(f'- Exemplo {i}: "{snippet}"')
    return "\n".join(cleaned)


def check_ollama_health(base_url: str = OLLAMA_BASE_URL) -> None:
    """Verifica se o servidor local do Ollama está respondendo antes de iniciar o loop."""
    health_url = base_url.replace("/v1", "")
    try:
        resp = requests.get(health_url, timeout=3)
        resp.raise_for_status()
    except Exception as exc:
        raise ConnectionError(
            f"Servidor Ollama não respondeu em {health_url}. "
            "Certifique-se de que 'ollama serve' está ativo e o modelo foi baixado ('ollama pull llama3.1:8b')."
        ) from exc


def label_topics_with_llm(
    df_topics: pd.DataFrame,
    output_path: Path = FINAL_LABELS_PATH,
    model_name: str = LLM_MODEL_NAME,
    base_url: str = OLLAMA_BASE_URL,
) -> pd.DataFrame:
    """
    Executa a rotulagem automática estruturada com Llama 3.1 dos tópicos extraídos usando Ollama local
    com validação Pydantic determinística.
    """
    check_ollama_health(base_url)
    client = OpenAI(base_url=base_url, api_key=OLLAMA_API_KEY)

    # Filtra os tópicos válidos e ignora os outliers
    valid_topics = df_topics[df_topics["Topic"] >= 0].copy()
    logger.info(
        f"Iniciando rotulagem via Ollama ({model_name}) para {len(valid_topics)} tópicos "
        f"({valid_topics['Count'].sum()} documentos)..."
    )

    results = []
    # Para cada tópico válido, extrai as 15 palavras chaves e até 3 documentos representativos
    for row in valid_topics.itertuples(index=False):
        keywords_list = list(row.Representation[:15])
        keywords_str = ", ".join(keywords_list)
        docs_str = format_representative_docs(row.Representative_Docs)

        # Chamada com Structured Outputs para restringir a saída de acordo como o contrato TopicLabelSchema
        response = client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(
                        keywords_str=keywords_str,
                        docs_str=docs_str,
                    ),
                },
            ],
            response_format=TopicLabelSchema,
            temperature=LLM_TEMPERATURE,
        )

        # Recupera o objeto Pydantic já validado e pós-processado
        parsed: TopicLabelSchema = response.choices[0].message.parsed

        logger.info(
            f"[T{row.Topic:02d} | {row.Count:4d} docs] "
            f"{parsed.rotulo} -> {parsed.macro_categoria} ({parsed.sentimento})"
        )

        results.append(
            {
                "Topic": row.Topic,
                "Count": row.Count,
                "llm_label": parsed.rotulo,
                "macro_category": parsed.macro_categoria,
                "sentiment": parsed.sentimento,
                "summary": parsed.resumo,
                "keywords": keywords_list,
            }
        )

    # Consolida e exporta em UTF-8
    df_labeled = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_labeled.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"Tabela final de tópicos rotulados salva em: {output_path}")

    return df_labeled