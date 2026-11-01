# Declara a classe base compartilhada pelos modelos persistidos.

from sqlalchemy.orm import DeclarativeBase  # Importa a base tipada do SQLAlchemy moderno.


class Base(DeclarativeBase):  # Reúne os metadados usados na criação das tabelas.
    pass  # Mantém o ponto de extensão para os modelos da aplicação.
