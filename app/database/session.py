# Cria conexões e sessões de banco de dados sob demanda.

from collections.abc import Generator  # Tipifica a dependência que libera a sessão.

from sqlalchemy import create_engine  # Cria o mecanismo de conexão PostgreSQL.
from sqlalchemy.orm import Session, sessionmaker  # Fornece sessões tipadas para as rotas.

from app.core.config import DATABASE_URL  # Reutiliza a configuração central do banco.

engine = create_engine(DATABASE_URL, pool_pre_ping=True)  # Detecta conexões expiradas antes de usá-las.
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)  # Cria sessões independentes por requisição.


def get_session() -> Generator[Session, None, None]:  # Disponibiliza uma sessão para injeção nas rotas.
    session = SessionLocal()  # Abre uma sessão para a requisição atual.
    try:  # Garante que a sessão será encerrada mesmo quando ocorrer erro.
        yield session  # Entrega a sessão para o controller ou serviço.
    finally:  # Executa a limpeza após a resposta.
        session.close()  # Devolve os recursos da conexão ao pool.
