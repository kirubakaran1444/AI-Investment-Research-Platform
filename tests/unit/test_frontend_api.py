"""Tests for frontend API error handling."""

from __future__ import annotations

import httpx
import pytest
from frontend.api_client import APIRequestError, request_json


def test_request_json_returns_response_body_and_query_params():
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["limit"] == "10"
        return httpx.Response(200, json={"items": [1, 2]})

    result = request_json(
        "GET",
        "http://research-api.test/history",
        params={"limit": 10},
        transport=httpx.MockTransport(respond),
    )

    assert result == {"items": [1, 2]}


def test_request_json_includes_backend_message_and_request_id():
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            409,
            json={"error": "duplicate_document", "message": "This document is already indexed."},
            headers={"X-Request-ID": "req-123"},
        )
    )

    with pytest.raises(APIRequestError, match="already indexed") as error:
        request_json("POST", "http://research-api.test/documents", transport=transport)

    assert error.value.status_code == 409
    assert error.value.request_id == "req-123"


def test_request_json_hides_internal_server_error_body():
    transport = httpx.MockTransport(
        lambda _: httpx.Response(500, text="internal stack trace", headers={"X-Request-ID": "req-500"})
    )

    with pytest.raises(APIRequestError, match="could not complete") as error:
        request_json("GET", "http://research-api.test/system", transport=transport)

    assert "internal stack trace" not in str(error.value)
    assert error.value.request_id == "req-500"


def test_request_json_reports_unreachable_backend():
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with pytest.raises(APIRequestError, match="Cannot reach the research API"):
        request_json(
            "GET",
            "http://research-api.test/health",
            transport=httpx.MockTransport(fail),
        )


def test_request_json_reports_invalid_json():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text="not JSON"))

    with pytest.raises(APIRequestError, match="invalid JSON"):
        request_json("GET", "http://research-api.test/health", transport=transport)
