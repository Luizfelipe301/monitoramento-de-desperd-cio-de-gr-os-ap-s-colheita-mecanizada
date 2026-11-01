# Aplica migrações versionadas para preparar o banco de dados.

from alembic import command  # Executa a migração de schema mantida junto ao código.
from alembic.config import Config  # Carrega configurações do diretório do projeto.

from app.core.config import DATABASE_URL, PROJECT_ROOT  # Reutiliza os caminhos e conexão configurados.


def initialize_database() -> None:  # Atualiza o banco para a última revisão versionada.
    configuration = Config(str(PROJECT_ROOT / "alembic.ini"))  # Localiza a configuração de migrações na raiz.
    configuration.set_main_option("sqlalchemy.url", DATABASE_URL.replace("%", "%%"))  # Fornece a URL ativa sem interferir na interpolação do Alembic.
    command.upgrade(configuration, "head")  # Aplica apenas as alterações ainda não executadas.


if __name__ == "__main__":  # Permite usar o comando python -m para desenvolvimento local.
    initialize_database()  # Executa as migrações quando o módulo é iniciado diretamente.
