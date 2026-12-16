from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import Settings
from vertex_client import VertexGenAIEmbeddings


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.use_vertex_ai:
        if not settings.vertex_ready:
            raise RuntimeError("Vertex AI credentials/project are not configured")
        return VertexGenAIEmbeddings(settings)
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured")
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )
