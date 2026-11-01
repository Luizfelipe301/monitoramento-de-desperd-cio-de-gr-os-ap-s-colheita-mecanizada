# Define o modelo espacial de propriedades rurais.

from datetime import datetime  # Tipifica o momento de criação do cadastro.
from uuid import UUID  # Representa identificadores universais de tenants e usuários.

from geoalchemy2 import Geometry  # Mapeia polígonos PostGIS com SRID geográfico.
from geoalchemy2.elements import WKBElement  # Tipifica a geometria binária entregue pelo PostGIS.
from sqlalchemy import DateTime, ForeignKey, ForeignKeyConstraint, Integer, String, Uuid, func  # Importa tipos, relações compostas e funções SQL da tabela.
from sqlalchemy.orm import Mapped, mapped_column  # Declara colunas tipadas do SQLAlchemy.

from app.database.base import Base  # Compartilha os metadados da aplicação.


class Farm(Base):  # Representa uma propriedade rural registrada no sistema.
    __tablename__ = "farms"  # Define o nome estável da tabela no PostgreSQL.
    __table_args__ = (ForeignKeyConstraint(["tenant_id", "created_by_user_id"], ["tenant_users.tenant_id", "tenant_users.id"], ondelete="RESTRICT", name="fk_farms_tenant_creator"),)  # Impede que a propriedade aponte para um criador de outra organização.

    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # Identifica cada propriedade.
    tenant_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)  # Separa esta propriedade dos dados pertencentes a outros tenants.
    created_by_user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)  # Rastreia qual membro do tenant criou a propriedade.
    name: Mapped[str] = mapped_column(String(160), nullable=False)  # Armazena o nome informado pelo usuário.
    owner_name: Mapped[str] = mapped_column(String(160), nullable=False)  # Guarda o nome do responsável sem criar autenticação prematura.
    boundary: Mapped[WKBElement] = mapped_column(Geometry(geometry_type="MULTIPOLYGON", srid=4326, spatial_index=True), nullable=False)  # Armazena o limite espacial em coordenadas geográficas.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)  # Registra a criação usando o horário do banco.
