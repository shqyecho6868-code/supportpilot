"""Signatures of webhook calls: only someone who knows the shared secret can wake a case."""

import hashlib
import hmac


def sign(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def valid(secret: str, body: bytes, signature: str | None) -> bool:
    # As bytes: compare_digest refuses text that is not ASCII, and the header is whatever the caller sends.
    return signature is not None and hmac.compare_digest(sign(secret, body).encode(), signature.encode())
