# Cria o schema inicial com isolamento de tenants, contas e propriedades PostGIS.

from alembic import context, op  # Executa alterações de schema versionadas e identifica o modo offline.
import sqlalchemy as sa  # Declara tipos e comandos usados na revisão.
from geoalchemy2 import Geometry  # Declara o tipo espacial nativo da coluna PostGIS.
from sqlalchemy import inspect, text  # Detecta schemas existentes e consulta migrações seguras.

revision = "0001_initial_tenant_schema"  # Identifica unicamente esta revisão inicial.
down_revision = None  # Indica que esta é a primeira revisão da cadeia.
branch_labels = None  # Mantém a revisão na cadeia principal.
depends_on = None  # Declara que a revisão não depende de outras cadeias.


def upgrade() -> None:  # Cria as tabelas tenant-aware e preserva dados legados sem associação segura.
    connection = op.get_bind()  # Usa a conexão transacional controlada pelo Alembic.
    op.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))  # Habilita as funções espaciais antes de criar colunas Geometry.
    if not context.is_offline_mode() and "farms" in inspect(connection).get_table_names() and "tenant_id" not in {column["name"] for column in inspect(connection).get_columns("farms")}:  # Detecta a tabela antiga sem isolamento de organizações ao conectar ao banco.
        legacy_rows = connection.execute(text("SELECT COUNT(*) FROM farms")).scalar_one()  # Verifica se existem registros que exigem atribuição explícita de tenant.
        if legacy_rows:  # Interrompe a migração caso haja dados sem proprietário organizacional verificável.
            raise RuntimeError("A tabela farms antiga contém dados sem tenant. Faça backup e atribua cada propriedade a uma organização antes de migrar.")  # Evita expor dados legados a um tenant arbitrário.
        op.drop_table("farms")  # Recria somente a tabela legada vazia com as restrições tenant-aware.
    op.create_table(  # Cria a organização antes de suas contas e propriedades.
        "tenants",  # Nome da tabela de organizações.
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),  # Armazena o UUID do tenant.
        sa.Column("name", sa.String(length=160), nullable=False),  # Armazena o nome da organização.
        sa.Column("slug", sa.String(length=80), nullable=False),  # Armazena a chave única usada no login.
        sa.Column("is_active", sa.Boolean(), nullable=False),  # Permite desativar uma organização.
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),  # Registra a criação da organização.
        sa.PrimaryKeyConstraint("id"),  # Garante identificadores únicos para cada organização.
        sa.UniqueConstraint("slug", name="uq_tenants_slug"),  # Evita colisões de organização no login.
    )  # Finaliza a declaração da tabela de tenants.
    op.create_table(  # Cria contas vinculadas a exatamente uma organização.
        "tenant_users",  # Nome da tabela de membros organizacionais.
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),  # Armazena o UUID do usuário.
        sa.Column("tenant_id", sa.Uuid(as_uuid=True), nullable=False),  # Armazena o tenant dono da conta.
        sa.Column("full_name", sa.String(length=160), nullable=False),  # Armazena o nome de exibição da conta.
        sa.Column("email", sa.String(length=254), nullable=False),  # Armazena o e-mail de login normalizado.
        sa.Column("password_hash", sa.String(length=512), nullable=False),  # Armazena somente o hash da senha.
        sa.Column("role", sa.String(length=20), nullable=False),  # Armazena o papel de acesso da conta.
        sa.Column("is_active", sa.Boolean(), nullable=False),  # Permite suspender a conta sem apagar seu histórico.
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),  # Registra a criação da conta.
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),  # Apaga membros somente quando seu tenant é removido.
        sa.CheckConstraint("role IN ('owner', 'admin', 'member')", name="ck_tenant_user_role"),  # Limita permissões a papéis reconhecidos pela API.
        sa.PrimaryKeyConstraint("id"),  # Garante identificadores únicos para cada membro.
        sa.UniqueConstraint("tenant_id", "email", name="uq_tenant_user_email"),  # Restringe duplicidade de e-mail ao mesmo tenant.
        sa.UniqueConstraint("tenant_id", "id", name="uq_tenant_user_tenant_id_id"),  # Habilita relação composta que valida a organização do autor.
    )  # Finaliza a declaração da tabela de usuários.
    op.create_index("ix_tenant_users_tenant_id", "tenant_users", ["tenant_id"], unique=False)  # Acelera consultas de membros por organização.
    op.create_table(  # Cria propriedades vinculadas à organização e ao membro criador.
        "farms",  # Nome da tabela de propriedades rurais.
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),  # Armazena o identificador relacional da propriedade.
        sa.Column("tenant_id", sa.Uuid(as_uuid=True), nullable=False),  # Isola o registro por organização.
        sa.Column("created_by_user_id", sa.Uuid(as_uuid=True), nullable=False),  # Registra qual membro criou o cadastro.
        sa.Column("name", sa.String(length=160), nullable=False),  # Armazena o nome da propriedade.
        sa.Column("owner_name", sa.String(length=160), nullable=False),  # Armazena o nome do responsável rural.
        sa.Column("boundary", Geometry(geometry_type="MULTIPOLYGON", srid=4326, spatial_index=False), nullable=False),  # Armazena o limite geográfico no PostGIS.
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),  # Registra quando a propriedade foi criada.
        sa.ForeignKeyConstraint(["tenant_id", "created_by_user_id"], ["tenant_users.tenant_id", "tenant_users.id"], ondelete="RESTRICT", name="fk_farms_tenant_creator"),  # Garante que o autor da propriedade pertence ao mesmo tenant.
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),  # Mantém todos os registros vinculados a uma organização.
        sa.PrimaryKeyConstraint("id"),  # Garante identificadores únicos das propriedades.
    )  # Finaliza a declaração da tabela espacial de propriedades.
    op.create_index("ix_farms_tenant_id", "farms", ["tenant_id"], unique=False)  # Acelera filtros obrigatórios por tenant.
    op.create_index("ix_farms_tenant_name", "farms", ["tenant_id", "name"], unique=False)  # Acelera pesquisas por nome dentro da organização.
    op.create_index("idx_farms_boundary", "farms", ["boundary"], unique=False, postgresql_using="gist")  # Habilita consultas espaciais indexadas no PostGIS.


def downgrade() -> None:  # Remove o schema inicial quando um operador reverte a primeira migração.
    op.drop_index("idx_farms_boundary", table_name="farms")  # Remove o índice espacial antes de remover a coluna.
    op.drop_index("ix_farms_tenant_name", table_name="farms")  # Remove o índice composto das propriedades.
    op.drop_index("ix_farms_tenant_id", table_name="farms")  # Remove o índice de isolamento tenant.
    op.drop_table("farms")  # Remove dados de propriedades somente quando a revisão é revertida explicitamente.
    op.drop_index("ix_tenant_users_tenant_id", table_name="tenant_users")  # Remove o índice dos membros.
    op.drop_table("tenant_users")  # Remove contas e hashes de senha durante rollback explícito.
    op.drop_table("tenants")  # Remove organizações depois de suas tabelas dependentes.
