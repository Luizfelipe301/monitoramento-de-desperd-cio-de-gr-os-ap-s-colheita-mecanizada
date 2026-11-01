# Define a entidade que representa a organização proprietária dos dados.

from datetime import datetime  # Tipifica a data de criação persistida pelo banco.
from uuid import UUID, uuid4  # Gera identificadores universais independentes por tenant.

from sqlalchemy import DateTime, String, Uuid, UniqueConstraint, func  # Importa tipos, restrições e funções SQL da tabela.
from sqlalchemy.orm import Mapped, mapped_column  # Declara colunas SQLAlchemy tipadas.

from app.database.base import Base  # Registra a entidade nos metadados da aplicação.


class Tenant(Base):  # Representa uma organização que possui dados isolados.
    __tablename__ = "tenants"  # Nomeia a tabela relacional das organizações.
    __table_args__ = (UniqueConstraint("slug", name="uq_tenants_slug"),)  # Mantém o slug único com nome compatível com a migração.

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)  # Cria um identificador UUID imprevisível.
    name: Mapped[str] = mapped_column(String(160), nullable=False)  # Armazena o nome visível da organização.
    slug: Mapped[str] = mapped_column(String(80), nullable=False)  # Identifica unicamente a organização no login.
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)  # Permite suspender um tenant sem apagar seus registros.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)  # Registra a criação no banco.
