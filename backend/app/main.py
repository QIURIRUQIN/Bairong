from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.chat_routes import router as chat_router
from .api.routes import router as api_router
from .core.config import settings


def create_app() -> FastAPI:
    app = FastAPI(title="信贷分析多智能体系统", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix="/api")
    app.include_router(chat_router, prefix="/api")

    @app.get("/")
    async def index():
        return {
            "service": "credit_agent_system",
            "docs": "/docs",
            "api_prefix": "/api",
        }

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("app.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=False)


if __name__ == "__main__":
    main()
