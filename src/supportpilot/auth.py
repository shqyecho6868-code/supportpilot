"""Who is asking: short-lived signed tokens (JWT).

The token is the only source of identity. It says who somebody is and whether they are a customer or staff;
tools and queries get the customer's id from it and never from the model or a request body.
"""

import datetime as dt
from dataclasses import dataclass
from typing import Literal

import jwt

Role = Literal["customer", "staff"]
ISSUER = "supportpilot"


@dataclass(frozen=True)
class Identity:
    id: str
    role: Role
    expires_at: dt.datetime


class InvalidToken(Exception):
    pass


def issue(secret: str, user_id: str, role: Role, *, minutes: float) -> str:
    now = dt.datetime.now(dt.UTC)
    claims = {
        "iss": ISSUER,
        "sub": user_id,
        "role": role,
        "iat": now,
        "exp": now + dt.timedelta(minutes=minutes),
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def verify(secret: str, token: str) -> Identity:
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],  # fixed here: a token must not choose how it is checked
            issuer=ISSUER,
            options={"require": ["exp", "sub", "iss"]},
        )
    except jwt.InvalidTokenError as exc:
        raise InvalidToken(type(exc).__name__) from exc
    if claims.get("role") not in ("customer", "staff"):
        raise InvalidToken("role")
    return Identity(claims["sub"], claims["role"], dt.datetime.fromtimestamp(claims["exp"], dt.UTC))
