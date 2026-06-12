"""
Embeddings utility for Extra! Extra!

Provides functions for generating text embeddings via Amazon Titan
and computing cosine similarity between embedding vectors.
"""

import json
import os

import boto3

# Similarity threshold for near-duplicate detection (used in task 3.2)
SIMILARITY_THRESHOLD = 0.85

# Bedrock model ID for Amazon Titan Embeddings v2
_TITAN_MODEL_ID = "amazon.titan-embed-text-v2:0"

# AWS region from environment variable, defaulting to us-east-1
_AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Lazy-initialized Bedrock runtime client
_bedrock_client = None


def _get_bedrock_client():
    """Return a cached bedrock-runtime boto3 client."""
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client("bedrock-runtime", region_name=_AWS_REGION)
    return _bedrock_client


def get_embedding(text: str) -> list[float]:
    """Invoke Amazon Titan Embeddings via bedrock-runtime.invoke_model.

    Args:
        text: The input text to embed.

    Returns:
        A 1024-dimensional float vector representing the text embedding.

    Raises:
        Exception: Propagates any boto3/Bedrock errors as EmbeddingError.
    """
    client = _get_bedrock_client()

    body = json.dumps({"inputText": text})

    response = client.invoke_model(
        modelId=_TITAN_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json",
    )

    response_body = json.loads(response["body"].read())
    embedding: list[float] = response_body["embedding"]
    return embedding


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Calculated as the dot product of the two vectors divided by the product
    of their L2 norms.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector (must be the same length as vec_a).

    Returns:
        A float in [-1.0, 1.0]. Returns 1.0 for identical vectors.
        Returns 0.0 if either vector is the zero vector (to avoid division
        by zero).
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# Type aliases (dicts matching the ArticleObject and DuplicatePair schemas)
ArticleObject = dict
DuplicatePair = dict


def find_duplicate_pairs(
    articles: list[ArticleObject],
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[list[DuplicatePair], list[ArticleObject]]:
    """Group articles about the same story into clusters using cosine similarity.

    Uses single-linkage clustering: an article joins an existing cluster if it
    exceeds ``threshold`` similarity with any article already in that cluster.
    Each cluster becomes one DuplicatePair entry (with all members stored under
    ``"cluster"`` key). Clusters of size 1 are returned as unmatched_articles.

    Args:
        articles: Combined list of ArticleObject dicts, each with an
                  ``"embedding"`` key (list[float]) already attached.
        threshold: Cosine similarity score at or above which two articles are
                   considered to cover the same story.

    Returns:
        A tuple of:
        - ``duplicate_pairs``: list of cluster dicts, each with keys
          ``nyt_article`` (primary/first article), ``gnews_article`` (second),
          ``cluster`` (all articles in the group), and ``similarity_score``.
        - ``unmatched_articles``: list of ArticleObject dicts that are the
          sole article about their story (cluster size 1).
    """
    if not articles:
        return [], []

    # Build clusters via single-linkage: each article starts in its own cluster
    clusters: list[list[int]] = [[i] for i in range(len(articles))]

    def find_cluster(idx: int) -> int:
        for ci, cluster in enumerate(clusters):
            if idx in cluster:
                return ci
        return -1

    # Merge clusters greedily by similarity
    merged = True
    while merged:
        merged = False
        for ci in range(len(clusters)):
            for cj in range(ci + 1, len(clusters)):
                if not clusters[ci] or not clusters[cj]:
                    continue
                # Check if any pair across the two clusters exceeds threshold
                for i in clusters[ci]:
                    for j in clusters[cj]:
                        score = cosine_similarity(
                            articles[i]["embedding"], articles[j]["embedding"]
                        )
                        if score >= threshold:
                            # Merge cj into ci
                            clusters[ci].extend(clusters[cj])
                            clusters[cj] = []
                            merged = True
                            break
                    if merged:
                        break
                if merged:
                    break

    # Remove empty clusters
    clusters = [c for c in clusters if c]

    duplicate_pairs: list[DuplicatePair] = []
    unmatched_articles: list[ArticleObject] = []

    for cluster in clusters:
        if len(cluster) == 1:
            unmatched_articles.append(articles[cluster[0]])
        else:
            # Primary = first article; secondary = second; all stored in cluster
            primary = articles[cluster[0]]
            secondary = articles[cluster[1]]
            # Compute max similarity score within cluster for reference
            max_score = max(
                cosine_similarity(articles[i]["embedding"], articles[j]["embedding"])
                for i in cluster for j in cluster if i < j
            )
            duplicate_pairs.append({
                "nyt_article": primary,
                "gnews_article": secondary,
                "cluster": [articles[i] for i in cluster],
                "similarity_score": max_score,
            })

    return duplicate_pairs, unmatched_articles
