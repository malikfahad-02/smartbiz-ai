"""
auth_middleware.py — JWT authentication & authorization for SmartBiz AI.

Provides:
    create_access_token(data)  -> signed JWT string
    get_current_user(token)    -> decoded payload (FastAPI dependency)
    require_admin(current_user) -> payload, 403 unless role == "Admin"

The token payload carries: {"sub": "<user_id>", "role": "Admin"|"Employee",
"name": "<display name>", "exp": <expiry>}. Role is derived from the user's
department at login time (the users table has no dedicated role column).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

# Load .env into os.environ so SECRET_KEY is available regardless of which
# module imports this one first (no-op if python-dotenv is missing).
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

# ── Config ───────────────────────────────────────────────────────────────────
SECRET_KEY = os.environ.get("SECRET_KEY", "smartbiz-dev-secret-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 8  # 8-hour sessions

# tokenUrl is only used by Swagger's "Authorize" button; token verification
# itself works off the Authorization: Bearer header regardless of this value.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=True)


def create_access_token(data: dict) -> str:
    """Return a signed JWT for *data* with an 8-hour expiry."""
    to_encode = dict(data)
    to_encode["exp"] = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """Decode and validate the JWT; return its payload or raise 401."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise credentials_exception
    if payload.get("sub") is None:
        raise credentials_exception
    return payload


def require_admin(current_user: dict = Depends(get_current_user)) -> dict:
    """Allow only Admin-role tokens; raise 403 otherwise."""
    if current_user.get("role") != "Admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user
