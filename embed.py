import hashlib
import os

from langchain_core.embeddings import Embeddings
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

ENV = os.environ


def real():
    # BUILD's smoke run sets the key to "placeholder": no real call there
    return bool(ENV.get("AZURE_OPENAI_ENDPOINT") and ENV.get("AZURE_OPENAI_API_KEY") not in (None, "", "placeholder"))


def _azure(deployment_var):
    if not ENV.get(deployment_var):
        raise RuntimeError(f"{deployment_var} is not set")
    return dict(azure_endpoint=ENV["AZURE_OPENAI_ENDPOINT"], api_key=ENV["AZURE_OPENAI_API_KEY"],
                api_version=ENV.get("AZURE_OPENAI_API_VERSION") or "2024-10-21", azure_deployment=ENV[deployment_var])


class FakeEmbeddings(Embeddings):
    """Deterministic 8-dim hash vector."""

    def embed_query(self, text):
        return [b / 127.5 - 1 for b in hashlib.sha256(text.encode()).digest()[:8]]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def embeddings():
    """(embeddings, name): Azure OpenAI when configured, else the fake one."""
    if real():
        return AzureOpenAIEmbeddings(**_azure("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")), "azure_openai"
    return FakeEmbeddings(), "fake"


def chat(prompt):
    if not real():
        return "skipped"
    return AzureChatOpenAI(**_azure("AZURE_OPENAI_CHAT_DEPLOYMENT"), max_tokens=5).invoke(prompt).content or "(empty)"
