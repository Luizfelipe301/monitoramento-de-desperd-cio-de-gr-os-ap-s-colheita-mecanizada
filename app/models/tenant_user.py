# Define usuários e permissões dentro do limite de cada tenant.

from datetime import datetime  # Tipifica a data de criação da conta.
from uuid import UUID, uuid4  # Gera identificadores independentes para cada usuário.

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, String, Uuid, UniqueConstraint, func  # Importa tipos, validações e restrições da tabela.
from sqlalchemy.orm import Mapped, mapped_column, relationship  # Declara colunas tipadas e a relação com o tenant.

from app.database.base import Base  # Registra a entidade nos metadados da aplicação.
from app.models.tenant import Tenant  # Resolve a anotação tipada da organização relacionada.


class TenantUser(Base):  # Representa um usuário associado a uma única organização.
    __tablename__ = "tenant_users"  # Nomeia a tabela de membros dos tenants.
    __table_args__ = (UniqueConstraint("tenant_id", "email", name="uq_tenant_user_email"), UniqueConstraint("tenant_id", "id", name="uq_tenant_user_tenant_id_id"), CheckConstraint("role IN ('owner', 'admin', 'member')", name="ck_tenant_user_role"))  # Garante login, autoria e papéis válidos dentro da organização.

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)  # Cria um identificador UUID imprevisível.
    tenant_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)  # Vincula a conta a um único tenant.
    tenant: Mapped["Tenant"] = relationship(lazy="joined")  # Carrega o contexto da organização para autenticação e respostas.
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)  # Guarda o nome de exibição do membro.
    email: Mapped[str] = mapped_column(String(254), nullable=False)  # Armazena o endereço de login normalizado.
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)  # Armazena somente o hash resistente da senha.
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # Distingue administradores de membros comuns.
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)  # Permite desativar contas sem apagar seu histórico.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)  # Registra a criação no banco.
