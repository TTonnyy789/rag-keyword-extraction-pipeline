import os
from typing import Optional


class Config:
    # Set these if your network requires an outbound proxy to reach the LLM /
    # embedding hosts. Leave empty to disable proxying entirely.
    DEV_PRD_PROXY = os.getenv("CORPORATE_PROXY_URL", "")
    DEV_PRD_NO_PROXY = os.getenv("CORPORATE_NO_PROXY", "localhost,127.0.0.1")


class EmbedConfig(Config):
    BASE_MODEL = r"Qwen3-Embedding-0.6B"
    BASE_FOLDER = "./utils/Qwen/Qwen3-Embedding-0.6B"


class UMAPParams():
    UM_PARAM_DICT = {
                'n_neighbour': [5, 15, 30],
                'n_components': [512, 128, 64],
                'min_cluster_size': [5, 10, 20, 50, 75],
                }
    QA_PARAM_DICT = {
                'n_neighbour': [5, 15, 30],
                'n_components': [250, 128, 64],
                'min_cluster_size': [5, 10, 20, 50, 75],
                }


class ProxyEnv:
    def __init__(self, proxy: dict, no_proxy: Optional[str] = None) -> None:
        self.proxy = proxy
        self.no_proxy = no_proxy

    def __enter__(self):
        if self.proxy:
            os.environ['http_proxy'] = self.proxy['http']
            os.environ['https_proxy'] = self.proxy['https']
        if self.no_proxy:
            os.environ['no_proxy'] = self.no_proxy
            os.environ['NO_PROXY'] = self.no_proxy

    def __exit__(self, type, value, trace):
        if self.proxy:
            del os.environ['http_proxy']
            del os.environ['https_proxy']
        if self.no_proxy:
            if 'no_proxy' in os.environ:
                del os.environ['no_proxy']
            if 'NO_PROXY' in os.environ:
                del os.environ['NO_PROXY']


def set_proxy(proxy, no_proxy=None):
    return ProxyEnv(proxy, no_proxy)


class DatabricksConfig:
    """
    Points at whatever Databricks workspace hosts your document table +
    a volume for models/interim artifacts. All values are environment-driven —
    set them in `.env` (see `.env.example`).
    """
    HOST = os.getenv("DATABRICKS_HOST", "")
    HTTP_PATH = os.getenv("DATABRICKS_HTTP_PATH", "")
    TABLE = os.getenv("DATABRICKS_TABLE", "main.rag_demo.knowledge_documents")
    VOLUME_UTILS = os.getenv("DATABRICKS_VOLUME_UTILS", "/Volumes/main/rag_demo/utils")
    VOLUME_DOCS = os.getenv("DATABRICKS_VOLUME_DOCS", "/Volumes/main/rag_demo/documents")

    @staticmethod
    def token() -> str:
        tok = os.getenv("DATABRICKS_PAT")
        if not tok:
            raise RuntimeError("DATABRICKS_PAT env var not set")
        return tok
