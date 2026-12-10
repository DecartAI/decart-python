import aiohttp
import aiofiles
import asyncio
from pathlib import Path
from ..types import FileInput
from ..errors import InvalidInputError


async def file_input_to_bytes(
    input_data: FileInput, session: aiohttp.ClientSession
) -> tuple[bytes, str]:
    """Convert various file input types to bytes asynchronously.

    A ``str`` input is read from disk when it names an existing file, otherwise
    fetched as an ``http(s)`` URL.

    Security note: the local-file read and the URL fetch are conveniences meant
    for *trusted* inputs. Do not pass an untrusted / user-supplied string here
    from a server — a filesystem path is read from your server's disk (local
    file disclosure) and an ``http(s)`` value is fetched from your server's
    network position (SSRF — internal services, cloud metadata). For untrusted
    input, resolve it yourself and pass ``bytes``.

    Args:
        input_data: The file input (bytes, Path, str, or file-like object)
        session: Reusable aiohttp session for URL fetching

    Returns:
        Tuple of (content bytes, content type)

    Raises:
        InvalidInputError: If input is invalid or processing fails
    """

    if isinstance(input_data, bytes):
        return input_data, "application/octet-stream"

    if isinstance(input_data, Path):
        # Async file reading with aiofiles
        try:
            async with aiofiles.open(input_data, mode="rb") as f:
                content = await f.read()
            return content, "application/octet-stream"
        except FileNotFoundError:
            raise InvalidInputError(f"File not found: {input_data}")
        except Exception as e:
            raise InvalidInputError(f"Failed to read file {input_data}: {str(e)}")

    if isinstance(input_data, str):
        # Check if it's a file path
        path = Path(input_data)
        if path.exists():
            try:
                async with aiofiles.open(path, mode="rb") as f:
                    content = await f.read()
                return content, "application/octet-stream"
            except Exception as e:
                raise InvalidInputError(f"Failed to read file {input_data}: {str(e)}")

        # Otherwise treat as URL
        if not input_data.startswith(("http://", "https://")):
            raise InvalidInputError(
                f"Input must be a URL (http:// or https://) or existing file path: {input_data}"
            )

        # Use the provided session instead of creating a new one
        async with session.get(input_data) as response:
            if not response.ok:
                raise InvalidInputError(f"Failed to fetch file from URL: {response.status}")
            content = await response.read()
            content_type = response.headers.get("Content-Type", "application/octet-stream")
            return content, content_type

    from ..types import HasRead

    if isinstance(input_data, HasRead):
        # Sync file-like objects (for backwards compatibility)
        content = await asyncio.to_thread(input_data.read)
        if isinstance(content, str):
            content = content.encode()
        return content, "application/octet-stream"

    raise InvalidInputError(f"Invalid file input type: {type(input_data)}")
