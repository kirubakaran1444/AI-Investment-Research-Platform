"""HTTP client helpers for the Streamlit frontend."""

from __future__ import annotations

from typing import Any

import httpx


class APIRequestError(RuntimeError):
    """A user-safe explanation of a failed backend request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


def _status_error(response: httpx.Response) -> APIRequestError:
    request_id = response.headers.get("X-Request-ID")
    if response.status_code >= 500:
        message = f"The research API could not complete the request (HTTP {response.status_code})."
    else:
        try:
            body = response.json()
        except ValueError:
            body = {}
        detail = body.get("message") or body.get("detail") if isinstance(body, dict) else None
        message = (
            detail
            if isinstance(detail, str) and detail.strip()
            else f"The research API rejected the request (HTTP {response.status_code})."
        )
    return APIRequestError(
        message,
        status_code=response.status_code,
        request_id=request_id,
    )


def request_json(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    files: Any = None,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> Any:
    """Request a JSON response and convert expected transport failures to APIRequestError."""
    request_kwargs: dict[str, Any] = {"params": params}
    if json_body is not None:
        request_kwargs["json"] = json_body
    if files is not None:
        request_kwargs["files"] = files

    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.request(method, url, **request_kwargs)
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException as exc:
        raise APIRequestError("The research API request timed out. Check the backend and retry.") from exc
    except httpx.HTTPStatusError as exc:
        raise _status_error(exc.response) from exc
    except httpx.RequestError as exc:
        raise APIRequestError(
            "Cannot reach the research API. Confirm the backend is running and API_BASE_URL is correct."
        ) from exc
    except ValueError as exc:
        raise APIRequestError("The research API returned an invalid JSON response.") from exc
