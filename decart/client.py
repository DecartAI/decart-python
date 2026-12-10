import os
from types import TracebackType
from typing import Optional
import aiohttp
from .errors import InvalidAPIKeyError, InvalidBaseURLError
from .queue.client import QueueClient
from .tokens.client import TokensClient

try:
    from .realtime.client import RealtimeClient

    REALTIME_AVAILABLE = True
except ImportError:
    REALTIME_AVAILABLE = False
    RealtimeClient = None  # type: ignore


class DecartClient:
    """
    Decart API client for video editing and realtime workflows.

    Args:
        api_key: Your Decart API key. Defaults to the DECART_API_KEY environment variable.
        base_url: API base URL for batch/queue endpoints (defaults to https://api.decart.ai)
        realtime_base_url: WebSocket base URL for realtime streaming (defaults to wss://api.decart.ai)
        integration: Optional integration identifier (e.g., "langchain/0.1.0")

    Example:
        ```python
        # Option 1: Explicit API key
        client = DecartClient(api_key="your-key")

        # Option 2: Using DECART_API_KEY environment variable
        client = DecartClient()

        # Video editing (async) - use queue
        result = await client.queue.submit_and_poll({
            "model": models.video("lucy-latest"),
            "prompt": "Restyle this footage with anime shading and vibrant neon highlights",
            "data": open("input.mp4", "rb"),
        })
        ```
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.decart.ai",
        realtime_base_url: str = "wss://api.decart.ai",
        integration: Optional[str] = None,
    ) -> None:
        resolved_api_key = api_key or os.environ.get("DECART_API_KEY", "").strip() or None

        if not resolved_api_key:
            raise InvalidAPIKeyError()

        if not base_url.startswith(("http://", "https://")):
            raise InvalidBaseURLError(base_url)

        self.api_key = resolved_api_key
        self.base_url = base_url
        self.realtime_base_url = realtime_base_url
        self.integration = integration
        self._session: Optional[aiohttp.ClientSession] = None
        self._queue: Optional[QueueClient] = None
        self._tokens: Optional[TokensClient] = None

    @property
    def queue(self) -> QueueClient:
        """
        Queue client for async jobs.

        Example:
            ```python
            # Submit and poll automatically
            result = await client.queue.submit_and_poll({
                "model": models.video("lucy-latest"),
                "prompt": "Restyle this footage with anime shading and vibrant neon highlights",
                "data": open("input.mp4", "rb"),
            })

            # Or submit and poll manually
            job = await client.queue.submit({...})
            status = await client.queue.status(job.job_id)
            data = await client.queue.result(job.job_id)
            ```
        """
        if self._queue is None:
            self._queue = QueueClient(self)
        return self._queue

    @property
    def tokens(self) -> TokensClient:
        """
        Client for creating client tokens.
        Client tokens are short-lived API keys safe for client-side use.

        Example:
            ```python
            client = DecartClient(api_key=os.getenv("DECART_API_KEY"))
            token = await client.tokens.create()
            # Returns: CreateTokenResponse(api_key="ek_...", expires_at="...")
            ```
        """
        if self._tokens is None:
            self._tokens = TokensClient(self)
        return self._tokens

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the aiohttp session."""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=300)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        """Close the HTTP session and cleanup resources."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def __aenter__(self) -> "DecartClient":
        """Async context manager entry."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Async context manager exit."""
        await self.close()
