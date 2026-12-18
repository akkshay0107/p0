"""Showdown series and challenge-based authentication for Pikapro."""

import asyncio
import random
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlencode, urlsplit

import orjson
from pikapro.showdown import BattleHandler, LoginError, SeriesResult, ServerConfig, ShowdownClient

from p0.format_config import FORMAT
from p0.teams.corpus import TeamCorpus


async def play_series(
    client: ShowdownClient,
    opponent: str | None,
    teams: TeamCorpus,
    rng: random.Random,
    *,
    challenge: bool = False,
) -> tuple[str, SeriesResult]:
    """Sample once per parent and retain the played team for evaluation."""
    team = teams.sample(rng)
    if challenge:
        if not opponent:
            raise ValueError("A challenge requires an opponent")
        (result,) = await client.challenge(opponent, FORMAT.bo3_format, team)
    else:
        (result,) = await client.accept_challenges(opponent, team=team, format=FORMAT.bo3_format)
    if not isinstance(result, SeriesResult) or not result.finished:
        raise RuntimeError("Missing completed Showdown parent result")
    # Pikapro contains handler failures by defaulting or forfeiting the game.
    if result.fallbacks or any((g.reason or "").startswith("handler error") for g in result.games):
        raise RuntimeError(f"Showdown handler failed in {result.room}")
    return team, result


class PasswordClient(ShowdownClient):
    """Exchange each connection's challenge for a new assertion before /trn."""

    def __init__(
        self,
        username: str,
        password: str,
        websocket_url: str,
        authentication_url: str,
        handler: BattleHandler,
    ):
        url = urlsplit(authentication_url)
        if not url.hostname or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"})
        ):
            raise ValueError("Showdown password login requires HTTPS outside loopback")
        self._url = url
        self._password = password
        # Enable Pikapro's transport and log protections for tokens. The actual
        # assertion is connection-specific and can't exist until |challstr|.
        super().__init__(
            username,
            token="<pending>",
            server=ServerConfig(websocket_url, token_login=True),
            handler=handler,
        )

    def _on_global(self, line: str) -> None:
        if line.startswith("|challstr|"):
            self._challenge = line.removeprefix("|challstr|")
        super()._on_global(line)

    def _fetch_assertion(self, challenge: str) -> str:
        # Use a direct POST. Never forward credentials through a redirect.
        url = self._url
        connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
        assert url.hostname
        http = connection(url.hostname, url.port, timeout=10)
        try:
            body = urlencode(
                {
                    "act": "login",
                    "name": self.username,
                    "pass": self._password,
                    "challstr": challenge,
                }
            )
            path = url.path + ("?" + url.query if url.query else "")
            http.request(
                "POST", path or "/", body, {"Content-Type": "application/x-www-form-urlencoded"}
            )
            response = http.getresponse()
            if response.status != 200:
                raise LoginError(f"Login service returned HTTP {response.status}")
            data = orjson.loads(response.read().removeprefix(b"]"))
            token = data.get("assertion") if isinstance(data, dict) else None
            if not isinstance(token, str) or not token or not token.isprintable() or "|" in token:
                raise LoginError("Login service rejected authentication")
            return token
        finally:
            http.close()

    async def _login(self) -> None:
        ws = self._ws
        try:
            token = await asyncio.to_thread(self._fetch_assertion, self._challenge)
        except (OSError, HTTPException, ValueError, LoginError) as exc:
            if ws is not None and ws is self._ws:
                self._login_error = (
                    exc if isinstance(exc, LoginError) else LoginError("Login service failed")
                )
                await self._close_ws(ws)
            return
        if ws is not None and ws is self._ws:
            self._token = token
            await super()._login()
