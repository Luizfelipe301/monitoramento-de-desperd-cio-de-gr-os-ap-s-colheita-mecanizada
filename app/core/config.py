# Centraliza configurações carregadas do ambiente.

import os  # Lê configurações externas sem fixá-las no código-fonte.
from pathlib import Path  # Resolve arquivos do projeto sem depender da pasta atual.

from dotenv import load_dotenv  # Lê um arquivo .env local sem expor configurações no código.
from sqlalchemy.engine import URL  # Escapa credenciais corretamente ao montar a conexão PostgreSQL.

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # Localiza a raiz do repositório.
load_dotenv(PROJECT_ROOT / ".env")  # Carrega variáveis locais antes de definir os valores da aplicação.
APP_NAME = os.getenv("APP_NAME", "MOQPA API")  # Permite personalizar o nome da API.
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")  # Permite versionar e ajustar as rotas.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()  # Usa uma URL explícita quando ela for fornecida.
if not DATABASE_URL:  # Monta a URL a partir dos campos separados quando não existe configuração completa.
    DATABASE_URL = URL.create(  # Deixa o SQLAlchemy escapar senhas com caracteres especiais.
        "postgresql+psycopg",  # Seleciona o driver PostgreSQL assíncrono/síncrono usado pelo projeto.
        username=os.getenv("POSTGRES_USER", "moqpa"),  # Lê o usuário do banco configurado no Compose.
        password=os.getenv("POSTGRES_PASSWORD", "moqpa-dev-only"),  # Lê e escapa a senha sem expô-la no código.
        host=os.getenv("POSTGRES_HOST", "localhost"),  # Usa localhost fora do Compose e o nome do serviço dentro dele.
        port=int(os.getenv("POSTGRES_INTERNAL_PORT", "5432")),  # Mantém a porta interna independente da porta do host.
        database=os.getenv("POSTGRES_DB", "moqpa"),  # Seleciona o banco da organização/aplicação.
    ).render_as_string(hide_password=False)  # Produz a URL usada pelos engines SQLAlchemy e Alembic.
REQUIREMENTS_FILE = os.getenv(  # Permite apontar para outro arquivo de requisitos.
    "REQUIREMENTS_FILE",  # Usa o caminho configurado pelo ambiente, se existir.
    "Requisitos.md",  # Usa o arquivo de requisitos existente na raiz do projeto.
)  # Finaliza a leitura da configuração dos requisitos.
ROADMAP_FILE = os.getenv(  # Permite apontar para outro arquivo de roadmap.
    "ROADMAP_FILE",  # Usa o caminho configurado pelo ambiente, se existir.
    "ROADMAP.md",  # Usa o roadmap versionado na raiz do projeto.
)  # Finaliza a leitura da configuração do roadmap.
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "development-only-change-this-secret-key-before-deploying")  # Assina tokens somente com uma chave configurada no ambiente.
JWT_ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))  # Define o tempo de vida dos tokens de acesso.
APP_ENV = os.getenv("APP_ENV", "development")  # Distingue a configuração local da configuração de produção.
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "").strip()  # Mantém pesos treinados fora do código e configuráveis por ambiente.
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.25"))  # Define o limiar mínimo de confiança para exibir detecções.
SOYBEAN_SEGMENTATION_MODEL_PATH = os.getenv(
    "SOYBEAN_SEGMENTATION_MODEL_PATH",
    "models/production/soybean_unet_4class.pt",
).strip()
if not 0 <= YOLO_CONFIDENCE <= 1:  # Evita iniciar com um limiar fora do intervalo aceito pelo YOLO.
    raise ValueError("YOLO_CONFIDENCE deve estar entre 0 e 1.")  # Falha explicitamente diante de configuração inválida.
if APP_ENV == "production" and JWT_SECRET_KEY.startswith("development-only"):  # Impede iniciar produção com a chave de exemplo.
    raise ValueError("Defina uma JWT_SECRET_KEY segura antes de executar em produção.")  # Falha explicitamente diante de uma configuração insegura.
