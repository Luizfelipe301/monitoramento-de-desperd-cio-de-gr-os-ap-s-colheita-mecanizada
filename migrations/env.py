# Carrega a configuração do Alembic e registra os modelos para futuras migrações.

from alembic import context  # Obtém a configuração e a conexão de migração atuais.
from sqlalchemy import engine_from_config, pool  # Cria uma conexão SQLAlchemy a partir da configuração ativa.

from app.core.config import DATABASE_URL  # Reutiliza a conexão escolhida pelo ambiente.
from app.database.base import Base  # Fornece os metadados dos modelos para autogenerate.
from app.models import Farm, Tenant, TenantUser  # Registra as entidades e suas relações no metadata.

config = context.config  # Mantém acesso à configuração carregada pelo comando Alembic.
config.set_main_option("sqlalchemy.url", DATABASE_URL.replace("%", "%%"))  # Aponta as migrações para o banco ativo.
target_metadata = Base.metadata  # Permite que autogenerate compare os modelos registrados.
registered_tables = {model.__tablename__ for model in (Farm, Tenant, TenantUser)}  # Confirma quais entidades foram importadas para esta migração.
if not registered_tables.issubset(target_metadata.tables):  # Confirma que todos os modelos obrigatórios foram registrados no metadata.
    raise RuntimeError("Os modelos tenant-aware não foram registrados no metadata do Alembic.")  # Interrompe a migração se faltar uma entidade.


def run_migrations_offline() -> None:  # Gera SQL de migração sem abrir uma conexão de banco.
    context.configure(url=DATABASE_URL, target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"})  # Configura o modo de geração SQL por URL.
    with context.begin_transaction():  # Mantém a execução lógica da migração em uma transação.
        context.run_migrations()  # Executa as revisões disponíveis no modo offline.


def run_migrations_online() -> None:  # Executa migrações conectando-se ao PostgreSQL ativo.
    connectable = engine_from_config(config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.", poolclass=pool.NullPool)  # Cria uma conexão sem pool persistente para o comando.
    with connectable.connect() as connection:  # Fecha a conexão ao terminar o processo de migração.
        context.configure(connection=connection, target_metadata=target_metadata)  # Associa a conexão e os metadados aos scripts de revisão.
        with context.begin_transaction():  # Abre a transação controlada pelo Alembic.
            context.run_migrations()  # Aplica as revisões pendentes no banco conectado.


if context.is_offline_mode():  # Escolhe a geração de SQL quando o comando usa --sql.
    run_migrations_offline()  # Executa a estratégia sem conexão.
else:  # Escolhe a conexão normal em comandos como upgrade head.
    run_migrations_online()  # Aplica as alterações no banco ativo.
