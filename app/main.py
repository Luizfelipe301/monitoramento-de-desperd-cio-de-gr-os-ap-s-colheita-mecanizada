# Monta a aplicação FastAPI a partir dos controllers MVC.

from fastapi import FastAPI  # Cria a aplicação ASGI que será executada pelo servidor.
from fastapi.staticfiles import StaticFiles  # Serve os arquivos locais da interface móvel.

from app.controllers.farm_controller import router as farm_router  # Importa as rotas de propriedades.
from app.controllers.auth_controller import router as auth_router  # Importa cadastro, login e membros por tenant.
from app.controllers.system_controller import router as system_router  # Importa as rotas operacionais.
from app.controllers.analysis_controller import router as analysis_router  # Importa a detecção configurável de imagens.
from app.controllers.ui_controller import STATIC_DIR, router as ui_router  # Importa a tela inicial do scanner.
from app.core.config import API_PREFIX, APP_NAME  # Reutiliza nome e prefixo configuráveis.

app = FastAPI(title=APP_NAME, version="0.1.0")  # Publica metadados para OpenAPI e documentação interativa.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")  # Disponibiliza CSS e JavaScript da interface.
app.include_router(system_router, prefix=API_PREFIX)  # Versiona as rotas de saúde, requisitos e roadmap.
app.include_router(auth_router, prefix=API_PREFIX)  # Versiona as rotas de autenticação e organizações.
app.include_router(farm_router, prefix=API_PREFIX)  # Versiona as rotas espaciais de propriedades.
app.include_router(analysis_router, prefix=API_PREFIX)  # Versiona as rotas de análise de imagens.
app.include_router(ui_router)  # Disponibiliza o scanner na página inicial sem prefixo de API.
