from sqlalchemy.ext.asyncio import create_async_engine, AsyncEngine
from typing import Optional
from app.config import get_settings

_engine: Optional[AsyncEngine] = None


async def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.database_url.replace("postgresql://", "postgresql+asyncpg://")
        _engine = create_async_engine(url, pool_size=10, max_overflow=20, echo=False)
    return _engine


async def close_engine() -> None:
    global _engine
    if _engine:
        await _engine.dispose()
        _engine = None
