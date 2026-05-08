class Config:
    """
    Centralized configuration for the Adaptive AI Memory System prototype.
    Manages settings for databases, models, and adaptation parameters.
    """

    # --- System General Settings ---
    SYSTEM_NAME: str = "AdaptiveAI_MemorySystem_Prototype"
    LOG_LEVEL: str = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR, CRITICAL

    # --- Core Memory Components Configuration ---

    # Vector Store Configuration
    # Supported types: "FAISS", "ChromaDB", "Weaviate" (for production, use external instances)
    VECTOR_STORE_TYPE: str = "ChromaDB"
    VECTOR_STORE_PATH: str = "data/vector_store_db" # Path for file-based vector stores (e.g., ChromaDB persistence)

    # FAISS specific (if FAISS is chosen)
    FAISS_INDEX_PATH: str = "data/faiss_index.bin"
    FAISS_ID_MAP_PATH: str = "data/faiss_id_map.json" # To map FAISS internal IDs to application IDs

    # ChromaDB specific (if ChromaDB is chosen)
    CHROMA_COLLECTION_NAME: str = "adaptive_memory_collection"

    # Weaviate specific (if Weaviate is chosen - uncomment and configure for use)
    # WEAVIATE_URL: str = "http://localhost:8080"
    # WEAVIATE_API_KEY: str = "YOUR_WEAVIATE_API_KEY"
    # WEAVIATE_CLASS_NAME: str = "MemoryChunk"

    # Knowledge Graph Configuration
    # Supported types: "NetworkX", "Neo4j" (for production, use external instances)
    GRAPH_DB_TYPE: str = "NetworkX" # NetworkX is in-memory, good for quick prototyping

    # Neo4j specific (if Neo4j is chosen - uncomment and configure for use)
    # NEO4J_URI: str = "bolt://localhost:7687"
    # NEO4J_USER: str = "neo4j"
    # NEO4J_PASSWORD: str = "password"
    # NEO4J_DATABASE: str = "neo4j"

    # Temporal Layer Configuration
    # How long to retain full history for rollback (e.g., in days or number of versions)
    TEMPORAL_HISTORY_RETENTION_DAYS: int = 30
    TEMPORAL_MAX_VERSIONS_PER_ITEM: int = 100

    # --- Models Configuration ---

    # Embedding Models
    # Default model for generating embeddings.
    # Supported: "sentence-transformers/all-MiniLM-L6-v2", "openai_text-embedding-ada-002"
    DEFAULT_EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Path to local model if not using hosted/downloaded (for SentenceTransformers)
    LOCAL_EMBEDDING_MODEL_PATH: str = "models/sentence_transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384 # Dimension for 'all-MiniLM-L6-v2'. Adjust for other models.

    # OpenAI API Key (if using OpenAI models)
    OPENAI_API_KEY: str = "YOUR_OPENAI_API_KEY" # Replace with your actual key or use environment variable

    # LLM Simulator Configuration
    LLM_SIMULATOR_RESPONSE_DELAY_SECONDS: float = 0.1 # Simulate network latency

    # --- Adaptation Strategies Configuration ---

    # Drift Detector Parameters
    DRIFT_DETECTION_INTERVAL_SECONDS: int = 3600 # Check for drift every hour (3600 seconds)
    DRIFT_DETECTION_THRESHOLD_COSINE_SIMILARITY: float = 0.75 # Threshold for semantic drift detection (lower means more drift)
    DRIFT_DETECTION_AGE_THRESHOLD_DAYS: int = 7 # Mark items older than 7 days for potential re-evaluation
    DRIFT_DETECTION_RETRIEVAL_FAILURE_RATE: float = 0.2 # If 20% of retrievals for an item fail, flag for drift
    DRIFT_DETECTION_MIN_ACCESS_COUNT: int = 5 # Minimum access count before an item is considered for drift detection

    # Re-Encoder Parameters
    RE_ENCODING_BATCH_SIZE: int = 32 # Number of memory items to re-encode in a single batch
    RE_ENCODING_STRATEGY: str = "latest_model" # Options: "latest_model", "context_aware", "re_summarize"
    CONTEXT_AWARE_RE_ENCODE_PROMPT_TEMPLATE: str = "Given the new context '{new_context}', rephrase and re-encode the following information: '{original_info}'"

    # Adaptive Updater Parameters
    ADAPTIVE_LOOP_INTERVAL_SECONDS: int = 600 # Run the adaptive update loop every 10 minutes

    # --- Utilities Configuration ---

    # Data Loader Paths
    INITIAL_KNOWLEDGE_PATH: str = "data/initial_knowledge.json"
    CONTEXT_LOGS_PATH: str = "data/context_logs.json"

    # Text Processing
    TEXT_CHUNK_SIZE: int = 512
    TEXT_CHUNK_OVERLAP: int = 50

    # --- Evaluation Metrics ---
    # Metrics logging interval for tracking performance over time
    EVALUATION_LOG_INTERVAL_SECONDS: int = 1800 # Log evaluation metrics every 30 minutes

    # Basic error handling / validation (can be expanded)
    @staticmethod
    def validate_config():
        if Config.VECTOR_STORE_TYPE not in ["FAISS", "ChromaDB", "Weaviate"]:
            raise ValueError(f"Invalid VECTOR_STORE_TYPE: {Config.VECTOR_STORE_TYPE}")
        if Config.GRAPH_DB_TYPE not in ["NetworkX", "Neo4j"]:
            raise ValueError(f"Invalid GRAPH_DB_TYPE: {Config.GRAPH_DB_TYPE}")
        if Config.DEFAULT_EMBEDDING_MODEL_NAME == "openai_text-embedding-ada-002" and Config.OPENAI_API_KEY == "YOUR_OPENAI_API_KEY":
            print("WARNING: OpenAI API key is not configured. OpenAI embeddings will not work.")
        if Config.RE_ENCODING_STRATEGY not in ["latest_model", "context_aware", "re_summarize"]:
            raise ValueError(f"Invalid RE_ENCODING_STRATEGY: {Config.RE_ENCODING_STRATEGY}")


# Call validation on import (optional, but good for catching early issues)
# Config.validate_config()