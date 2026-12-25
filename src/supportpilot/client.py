"""Log in to the API from scripts: gets a token when needed, and a new one when it has expired."""

from collections.abc import AsyncGenerator, Generator

import httpx


class DemoLogin(httpx.Auth):
    def __init__(self, user_id: str):
        self._user_id = user_id
        self._token: str | None = None

    def _request(self, url: httpx.URL) -> httpx.Request:
        return httpx.Request("POST", url.copy_with(raw_path=b"/auth/login"), json={"user_id": self._user_id})

    def _signed(self, request: httpx.Request) -> httpx.Request:
        request.headers["Authorization"] = f"Bearer {self._token}"
        return request

    def _keep(self, response: httpx.Response) -> None:
        self._token = response.json()["access_token"] if response.status_code == 200 else None

    def sync_auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        for attempt in range(2):
            if self._token is None:
                response = yield self._request(request.url)
                response.read()
                self._keep(response)
            response = yield self._signed(request)
            if response.status_code != 401 or attempt:
                return
            self._token = None

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        for attempt in range(2):
            if self._token is None:
                response = yield self._request(request.url)
                await response.aread()
                self._keep(response)
            response = yield self._signed(request)
            if response.status_code != 401 or attempt:
                return
            self._token = None
