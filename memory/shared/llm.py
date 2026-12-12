"""Model and embedding access shared by every stage.

One place to reach the model and the embedder, so each stage file stays focused
on the memory idea it introduces, not on plumbing.

Chat model (LLM_PROVIDER):
  anthropic (default)  Anthropic API. Needs ANTHROPIC_API_KEY.
  bedrock              Claude on Amazon Bedrock through the standard AWS
                       credential chain (AWS_PROFILE / AWS_REGION, or any other
                       way boto3 finds credentials). AWS_REGION is required.
  CLAUDE_MODEL overrides the model id (default claude-sonnet-5-5; on Bedrock the
  default is anthropic.claude-sonnet-5-5).

Embeddings (EMBED_PROVIDER):
  local (default)      sentence-transformers on your machine, no account needed.
                       EMBED_MODEL overrides the model (default all-MiniLM-L6-v2).
  bedrock              Amazon Titan Text Embeddings v2 on Bedrock (needs boto3
                       and AWS credentials, as above).
"""

import json
import math
import os

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").lower()
EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", "local").lower()

_chat_client = None
_embedder = None


def _client():
    """Create the chat client on first use (so importing this module is cheap)."""
    global _chat_client
    if _chat_client is None:
        if LLM_PROVIDER == "bedrock":
            from anthropic import AnthropicBedrockMantle

            _chat_client = AnthropicBedrockMantle(aws_region=os.environ["AWS_REGION"])
        elif LLM_PROVIDER == "anthropic":
            from anthropic import Anthropic

            _chat_client = Anthropic()  # reads ANTHROPIC_API_KEY
        else:
            raise ValueError(f"LLM_PROVIDER must be 'anthropic' or 'bedrock', not {LLM_PROVIDER!r}")
    return _chat_client


def _model():
    default = "anthropic.claude-sonnet-5-5" if LLM_PROVIDER == "bedrock" else "claude-sonnet-5-5"
    return os.environ.get("CLAUDE_MODEL", default)


def chat(messages, system=None, max_tokens=2048):
    """Send a conversation to Claude and return the reply text.

    messages: list of {"role": "user"|"assistant", "content": "<text>"}
    """
    kwargs = {
        "model": _model(),
        "max_tokens": max_tokens,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
    }
    if system:
        kwargs["system"] = system
    resp = _client().messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        return "(the model declined to answer)"
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def embed(text):
    """Return an embedding vector for `text`."""
    global _embedder
    if EMBED_PROVIDER == "bedrock":
        if _embedder is None:
            import boto3

            _embedder = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"])
        resp = _embedder.invoke_model(
            modelId="amazon.titan-embed-text-v2:0", body=json.dumps({"inputText": text})
        )
        return json.loads(resp["body"].read())["embedding"]
    if EMBED_PROVIDER == "local":
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            _embedder = SentenceTransformer(os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2"))
        return _embedder.encode(text).tolist()
    raise ValueError(f"EMBED_PROVIDER must be 'local' or 'bedrock', not {EMBED_PROVIDER!r}")


def cosine(a, b):
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
