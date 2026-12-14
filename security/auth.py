"""JWT authentication, role-based access control (RBAC), and institutional ДАН SSO adapter."""

from __future__ import annotations

import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Coroutine, Literal, Optional
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext

logger = logging.getLogger(__name__)

Role = Literal["admin", "analyst", "reader"]
VALID_ROLES: tuple[Role, ...] = ("admin", "analyst", "reader")

_PWD_CONTEXT = CryptContext(schemes=["bcrypt"], deprecated="auto")
_BEARER_SCHEME = HTTPBearer(auto_error=False)
_EPHEMERAL_DEV_SECRET: Optional[str] = None


class AuthenticationError(ValueError):
    """Raised when credentials or JWT tokens fail verification."""


@dataclass
class AuthUser:
    """Authenticated user identity and RBAC quota profile."""

    id: str
    username: str
    email: Optional[str] = None
    role: Role = "reader"
    is_active: bool = True
    daily_quota: int = 100


def _resolve_jwt_secret(explicit_secret: Optional[str] = None) -> str:
    """Read JWT_SECRET_KEY from environment or lazily mint an ephemeral in-memory dev secret."""
    global _EPHEMERAL_DEV_SECRET
    if explicit_secret and explicit_secret.strip():
        return explicit_secret.strip()

    env_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret

    if _EPHEMERAL_DEV_SECRET is None:
        _EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(32)
        logger.warning(
            "JWT_SECRET_KEY is not set; generated an ephemeral in-memory dev secret. "
            "Set JWT_SECRET_KEY in environment variables for production."
        )
    return _EPHEMERAL_DEV_SECRET


def _normalize_role(raw_role: Any, default: Role = "reader") -> Role:
    val = str(raw_role or "").strip().lower()
    if val == "admin":
        return "admin"
    if val == "analyst":
        return "analyst"
    if val == "reader":
        return "reader"
    return default


def _is_auth_required() -> bool:
    return os.getenv("AUTH_REQUIRED", "false").strip().lower() in {"1", "true", "yes", "on"}


class AuthManager:
    """Handles password hashing, PyJWT HS256 tokens, and store/in-memory authentication."""

    def __init__(
        self,
        secret_key: Optional[str] = None,
        algorithm: str = "HS256",
        access_token_expire_minutes: int = 60,
    ) -> None:
        self._explicit_secret = secret_key
        self.algorithm = algorithm
        self.access_token_expire_minutes = access_token_expire_minutes
        self._users: dict[str, dict[str, Any]] = {}

    @property
    def secret_key(self) -> str:
        return _resolve_jwt_secret(self._explicit_secret)

    @staticmethod
    def hash_password(password: str) -> str:
        """Hash a plain password with bcrypt."""
        if not password:
            raise ValueError("Password must not be empty.")
        return str(_PWD_CONTEXT.hash(password))

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        """Verify a plain password against a bcrypt hash."""
        if not plain_password or not hashed_password:
            return False
        try:
            return bool(_PWD_CONTEXT.verify(plain_password, hashed_password))
        except Exception:
            return False

    def register_user(
        self,
        username: str,
        password: str,
        email: Optional[str] = None,
        role: Role = "reader",
        is_active: bool = True,
        daily_quota: int = 100,
        user_id: Optional[str] = None,
    ) -> AuthUser:
        """Register or update a user in the in-memory registry (for standalone/test runs)."""
        norm_role = _normalize_role(role)
        uid = user_id or str(uuid.uuid4())
        record = {
            "id": uid,
            "username": username,
            "email": email,
            "hashed_password": self.hash_password(password),
            "role": norm_role,
            "is_active": bool(is_active),
            "daily_quota": int(daily_quota),
        }
        self._users[username] = record
        return AuthUser(
            id=uid,
            username=username,
            email=email,
            role=norm_role,
            is_active=bool(is_active),
            daily_quota=int(daily_quota),
        )

    def seed_dev_users(
        self,
        passwords: Optional[dict[str, str]] = None,
        force: bool = False,
    ) -> dict[str, str]:
        """Seed sample dev/test users only when DEV_SEED_USERS=true or force=True.

        Returns a mapping of username -> generated/supplied dev password.
        """
        enabled = force or os.getenv("DEV_SEED_USERS", "false").strip().lower() in {"1", "true", "yes"}
        if not enabled:
            return {}

        supplied = passwords or {}
        env_default = os.getenv("DEV_SEED_PASSWORD", "").strip()
        seeded_passwords: dict[str, str] = {}
        specs: tuple[tuple[str, str, Role, int], ...] = (
            ("admin", "admin@legal.gov.mn", "admin", 10000),
            ("analyst", "analyst@legal.gov.mn", "analyst", 500),
            ("reader", "reader@legal.gov.mn", "reader", 100),
        )
        for uname, email, role, quota in specs:
            pwd = supplied.get(uname) or env_default or secrets.token_urlsafe(12)
            self.register_user(
                username=uname,
                password=pwd,
                email=email,
                role=role,
                is_active=True,
                daily_quota=quota,
            )
            seeded_passwords[uname] = pwd
        return seeded_passwords

    def authenticate(
        self,
        username: str,
        password: str,
        store: Any = None,
    ) -> Optional[AuthUser]:
        """Authenticate username & password against PostgresLegalStore or in-memory registry."""
        if not username or not password:
            return None

        record: Optional[dict[str, Any]] = None
        if store is not None and hasattr(store, "get_user_by_username"):
            try:
                record = store.get_user_by_username(username)
            except Exception as exc:
                logger.warning("Store user lookup failed for %s: %s", username, exc)

        if record is None:
            record = self._users.get(username)

        if record is None or not record.get("is_active", True):
            return None

        hashed = str(record.get("hashed_password") or "")
        if not self.verify_password(password, hashed):
            return None

        return AuthUser(
            id=str(record.get("id") or username),
            username=str(record.get("username") or username),
            email=record.get("email"),
            role=_normalize_role(record.get("role")),
            is_active=bool(record.get("is_active", True)),
            daily_quota=int(record.get("daily_quota", 100)),
        )

    def create_access_token(
        self,
        user: AuthUser,
        expires_delta: Optional[timedelta] = None,
    ) -> str:
        """Create a signed HS256 JWT access token for an AuthUser."""
        now = datetime.now(timezone.utc)
        delta = expires_delta or timedelta(minutes=self.access_token_expire_minutes)
        payload: dict[str, Any] = {
            "sub": user.id,
            "username": user.username,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
            "daily_quota": user.daily_quota,
            "iat": int(now.timestamp()),
            "exp": int((now + delta).timestamp()),
            "jti": str(uuid.uuid4()),
        }
        return str(jwt.encode(payload, self.secret_key, algorithm=self.algorithm))

    def decode_token(self, token: str) -> AuthUser:
        """Decode and validate an HS256 JWT access token."""
        if not token or not token.strip():
            raise AuthenticationError("Token хоосон байна.")
        try:
            payload = jwt.decode(token.strip(), self.secret_key, algorithms=[self.algorithm])
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError("Нэвтрэх токен хугацаа дууссан байна.") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("Хүчингүй нэвтрэх токен.") from exc

        sub = str(payload.get("sub") or "").strip()
        username = str(payload.get("username") or sub).strip()
        if not sub or not username:
            raise AuthenticationError("Токены хэрэглэгчийн мэдээлэл дутуу байна.")

        raw_role = str(payload.get("role") or "").strip().lower()
        if raw_role not in VALID_ROLES:
            raise AuthenticationError("Хүчингүй хэрэглэгчийн эрх (role).")

        is_active = bool(payload.get("is_active", True))
        if not is_active:
            raise AuthenticationError("Хэрэглэгчийн эрх идэвхгүй байна.")

        return AuthUser(
            id=sub,
            username=username,
            email=payload.get("email"),
            role=_normalize_role(raw_role),
            is_active=is_active,
            daily_quota=int(payload.get("daily_quota", 100)),
        )


class DANSSOAdapter:
    """Institutional SSO / ДАН (Mongolian Digital Authentication Network) OAuth2/OIDC adapter."""

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        authorize_url: Optional[str] = None,
        token_url: Optional[str] = None,
        userinfo_url: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        default_role: Role = "reader",
    ) -> None:
        self.client_id = (client_id if client_id is not None else os.getenv("DAN_CLIENT_ID", "")).strip()
        self.client_secret = (
            client_secret if client_secret is not None else os.getenv("DAN_CLIENT_SECRET", "")
        ).strip()
        self.authorize_url = (
            authorize_url
            if authorize_url is not None
            else os.getenv("DAN_AUTHORIZE_URL", "https://sso.gov.mn/oauth2/authorize")
        ).strip()
        self.token_url = (
            token_url if token_url is not None else os.getenv("DAN_TOKEN_URL", "https://sso.gov.mn/oauth2/token")
        ).strip()
        self.userinfo_url = (
            userinfo_url
            if userinfo_url is not None
            else os.getenv("DAN_USERINFO_URL", "https://sso.gov.mn/oauth2/userinfo")
        ).strip()
        self.redirect_uri = (
            redirect_uri
            if redirect_uri is not None
            else os.getenv("DAN_REDIRECT_URI", "http://localhost:8000/api/v1/auth/dan/callback")
        ).strip()
        self.default_role: Role = _normalize_role(default_role)

    def get_authorization_url(self, state: str, scope: str = "openid profile email") -> str:
        """Build the ДАН OAuth2 authorization redirect URL."""
        if not state or not state.strip():
            raise ValueError("OAuth state must not be empty.")
        params = urlencode(
            {
                "response_type": "code",
                "client_id": self.client_id or "unconfigured-dan-client",
                "redirect_uri": self.redirect_uri,
                "scope": scope,
                "state": state.strip(),
            }
        )
        separator = "&" if "?" in self.authorize_url else "?"
        return f"{self.authorize_url}{separator}{params}"

    def _profile_to_user(self, profile: dict[str, Any]) -> AuthUser:
        sub = str(profile.get("sub") or profile.get("id") or profile.get("regnum") or "").strip()
        username = str(
            profile.get("username")
            or profile.get("preferred_username")
            or profile.get("regnum")
            or sub
        ).strip()
        if not sub or not username:
            raise AuthenticationError("ДАН хэрэглэгчийн мэдээлэлд ялгах код олдсонгүй.")

        role = _normalize_role(profile.get("role"), default=self.default_role)
        return AuthUser(
            id=sub,
            username=username,
            email=profile.get("email"),
            role=role,
            is_active=bool(profile.get("is_active", True)),
            daily_quota=int(profile.get("daily_quota", 100)),
        )

    def exchange_code_for_user(
        self,
        code: str,
        mock_profile: Optional[dict[str, Any]] = None,
    ) -> AuthUser:
        """Exchange a ДАН authorization code for an AuthUser (supports mock_profile for testing)."""
        if not code or not code.strip():
            raise AuthenticationError("ДАН баталгаажуулалтын code хоосон байна.")

        if mock_profile is not None:
            return self._profile_to_user(mock_profile)

        if not self.client_id or not self.client_secret:
            raise AuthenticationError("ДАН SSO (DAN_CLIENT_ID / DAN_CLIENT_SECRET) тохируулаагүй байна.")

        try:
            token_resp = httpx.post(
                self.token_url,
                data={
                    "grant_type": "authorization_code",
                    "code": code.strip(),
                    "redirect_uri": self.redirect_uri,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                timeout=15.0,
            )
            token_resp.raise_for_status()
            token_data = token_resp.json()
            access_token = str(token_data.get("access_token") or "").strip()
            if not access_token:
                raise AuthenticationError("ДАН серверээс access_token ирсэнгүй.")

            userinfo_resp = httpx.get(
                self.userinfo_url,
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=15.0,
            )
            userinfo_resp.raise_for_status()
            profile = userinfo_resp.json()
            return self._profile_to_user(profile)
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError(f"ДАН SSO баталгаажуулалт амжилтгүй боллоо: {exc}") from exc


_DEFAULT_AUTH_MANAGER = AuthManager()


def get_auth_manager() -> AuthManager:
    """Return the shared default AuthManager instance."""
    return _DEFAULT_AUTH_MANAGER


def _anonymous_reader() -> AuthUser:
    return AuthUser(
        id="anonymous-reader",
        username="anonymous",
        email=None,
        role="reader",
        is_active=True,
        daily_quota=100,
    )


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    auth_manager: AuthManager = Depends(get_auth_manager),
) -> Optional[AuthUser]:
    """Return authenticated AuthUser if a valid Bearer token is present, else None.

    When AUTH_REQUIRED=true and a malformed/invalid token is supplied, raises HTTP 401.
    """
    if credentials is None or not credentials.credentials:
        return None
    try:
        return auth_manager.decode_token(credentials.credentials)
    except AuthenticationError as exc:
        if _is_auth_required():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        return None


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
    auth_manager: AuthManager = Depends(get_auth_manager),
) -> AuthUser:
    """Resolve the current user.

    - When AUTH_REQUIRED=true: missing or invalid Bearer token raises HTTP 401.
    - When AUTH_REQUIRED=false: returns authenticated user if Bearer token is valid,
      otherwise returns an unauthenticated reader identity.
    """
    if credentials is not None and credentials.credentials:
        try:
            return auth_manager.decode_token(credentials.credentials)
        except AuthenticationError as exc:
            if _is_auth_required():
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=str(exc),
                    headers={"WWW-Authenticate": "Bearer"},
                ) from exc
            return _anonymous_reader()

    if _is_auth_required():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Нэвтрэх шаардлагатай (Authorization: Bearer <token>).",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _anonymous_reader()


def require_roles(*roles: Role) -> Callable[..., Coroutine[Any, Any, AuthUser]]:
    """FastAPI dependency factory enforcing that the current user holds one of the allowed roles."""
    allowed: set[str] = {str(r) for r in roles}

    async def _role_guard(user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Энэ үйлдэлд эрх хүрэлцэхгүй байна (шаардагдах эрх: {', '.join(sorted(allowed))}).",
            )
        return user

    return _role_guard
