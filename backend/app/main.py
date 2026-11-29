import asyncio
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.config import Settings, get_settings
from backend.app.gemini_client import GeminiService
from backend.app.routes import router
from backend.app.session_manager import SessionManager
from backend.app.session_store import SessionStore, create_session_store


async def session_sweep_worker(manager: SessionManager, interval_seconds: int = 60):
    """Background task to periodically sweep expired sessions."""
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            await manager.sweep_expired_sessions_async()
    except asyncio.CancelledError:
        pass


def create_app(
    gemini_service: Optional[GeminiService] = None,
    session_manager: Optional[SessionManager] = None,
    settings: Optional[Settings] = None,
    session_store: Optional[SessionStore] = None,
) -> FastAPI:
    current_settings = settings or get_settings()
    current_gemini = gemini_service or GeminiService(settings=current_settings)
    if session_manager is not None:
        current_manager = session_manager
    else:
        chosen_store = session_store or create_session_store(current_settings)
        current_manager = SessionManager(
            idle_timeout_minutes=current_settings.session_idle_minutes,
            settings=current_settings,
            store=chosen_store,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await app.state.session_manager.initialize()
        sweep_task = asyncio.create_task(
            session_sweep_worker(
                app.state.session_manager,
                interval_seconds=current_settings.session_sweep_interval_seconds,
            )
        )
        try:
            yield
        finally:
            sweep_task.cancel()
            try:
                await sweep_task
            except asyncio.CancelledError:
                pass
            await app.state.session_manager.close()
            aclose_fn = getattr(app.state.gemini_service, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if asyncio.iscoroutine(res):
                    await res

    app = FastAPI(
        title="Fathy Stateful Chatbot API",
        description="Local-first conversational chatbot with RAM fast path and optional PostgreSQL JSONB persistence.",
        version="1.1.0",
        lifespan=lifespan,
    )

    # Initialize state directly on the app instance so it is available even without lifespan context
    app.state.settings = current_settings
    app.state.gemini_service = current_gemini
    app.state.session_manager = current_manager

    # Restrict CORS to local loopback origins only
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    @app.get("/healthz", tags=["health"])
    async def health_check():
        return {
            "status": "ok",
            "model": current_settings.gemini_model,
            "session_store": current_settings.session_store,
            "session_idle_minutes": current_settings.session_idle_minutes,
        }

    return app


app = create_app()
