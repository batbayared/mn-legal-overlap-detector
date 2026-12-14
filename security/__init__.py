"""Security, authentication, RBAC, upload validation, and audit logging utilities."""

from security.audit_log import AuditLogger
from security.auth import (
    VALID_ROLES,
    AuthenticationError,
    AuthManager,
    AuthUser,
    DANSSOAdapter,
    Role,
    get_auth_manager,
    get_current_user,
    get_optional_user,
    require_roles,
)
from security.validators import (
    DocumentValidationError,
    extract_pdf_text,
    validate_uploaded_document,
)

__all__ = [
    "AuthenticationError",
    "AuthManager",
    "AuthUser",
    "AuditLogger",
    "DANSSOAdapter",
    "DocumentValidationError",
    "Role",
    "VALID_ROLES",
    "extract_pdf_text",
    "get_auth_manager",
    "get_current_user",
    "get_optional_user",
    "require_roles",
    "validate_uploaded_document",
]
