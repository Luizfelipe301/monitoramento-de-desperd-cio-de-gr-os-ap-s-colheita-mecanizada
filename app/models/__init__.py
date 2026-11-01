# Marca a pasta de modelos como um pacote Python.

from app.models.tenant import Tenant  # Registra a tabela de tenants antes das entidades dependentes.
from app.models.tenant_user import TenantUser  # Registra membros e suas relações com tenants.
from app.models.farm import Farm  # Registra propriedades e relações com tenants e usuários.

__all__ = ["Farm", "Tenant", "TenantUser"]  # Expõe explicitamente os modelos suportados pelo pacote.
