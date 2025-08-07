import cohere
import os

# Read CO_API_KEY or COHERE_API_KEY automatically from env
co = cohere.ClientV2()

def get_embeddings(chunks: list[str]) -> list[list[float]]:
    """
    Uses Cohere embed-v4.0 to return embeddings for multiple text chunks.
    """
    # Prepare input in V4 format
    text_inputs = [
        {
            "content": [
                {"type": "text", "text": chunk}
            ]
        }
        for chunk in chunks
    ]

    response = co.embed(
        inputs=text_inputs,
        model="embed-v4.0",
        # valid input types for embed-v4.0 → "search_document" or "search_query"
        input_type="search_document",
        embedding_types=["float"],
    )

    return response.embeddings
