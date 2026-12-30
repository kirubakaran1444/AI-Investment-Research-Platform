"""Custom domain exceptions for clean centralized API error handling."""

from __future__ import annotations


class AppError(Exception):
    """Base application error."""

    def __init__(self, message: str, status_code: int = 400, code: str = "app_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class ValidationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=422, code="validation_error")


class NotFoundError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404, code="not_found")


class DuplicateDocumentError(AppError):
    def __init__(self, message: str, existing_document_id: str | None = None) -> None:
        super().__init__(message, status_code=409, code="duplicate_document")
        self.existing_document_id = existing_document_id


class AuthError(AppError):
    def __init__(self, message: str = "Authentication required", status_code: int = 401) -> None:
        super().__init__(message, status_code=status_code, code="auth_error")


class ForbiddenError(AppError):
    def __init__(self, message: str = "Insufficient permissions") -> None:
        super().__init__(message, status_code=403, code="forbidden")


class VaultConflictError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=409, code="vault_conflict")
