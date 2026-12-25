
from sentence_transformers import SentenceTransformer

# Shared embedding model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cpu"

# Load the model once and reuse it across the application.
model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)

# Explicitly document the model's maximum input length.
MAX_SEQUENCE_LENGTH = 256
model.max_seq_length = MAX_SEQUENCE_LENGTH


def create_embeddings(texts, batch_size=32):
    """
    Generate normalized embeddings for a list of texts.

    Args:
        texts: List of text strings.
        batch_size: Number of texts processed per embedding batch.

    Returns:
        List of embedding vectors.
    """
    if not texts:
        return []

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 32
    )

    return vectors.tolist()


def create_embedding(text):
    """Generate an embedding for a single text."""
    return create_embeddings([text])[0]
