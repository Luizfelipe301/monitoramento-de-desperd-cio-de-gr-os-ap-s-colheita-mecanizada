# Expõe rotas de saúde e documentos operacionais.

from fastapi import APIRouter, HTTPException, status  # Define rotas e erros HTTP explícitos.

from app.core.config import APP_NAME  # Reutiliza a identificação configurável da API.
from app.services.document_service import read_requirements, read_roadmap  # Lê documentos diretamente da raiz.
from app.services.roadmap_service import build_roadmap_progress  # Calcula o avanço a partir das caixas marcadas.

router = APIRouter(tags=["sistema"])  # Agrupa endpoints operacionais da aplicação.


@router.get("/health")  # Publica uma verificação simples de disponibilidade do processo.
def health_check() -> dict[str, str]:  # Retorna somente o estado da API, sem prometer saúde do banco.
    return {"status": "ok", "application": APP_NAME}  # Identifica a aplicação que respondeu.


@router.get("/requirements")  # Publica os requisitos atuais sem copiá-los para a lógica da aplicação.
def get_requirements() -> dict[str, str]:  # Lê o arquivo a cada chamada para refletir edições sem reinício.
    try:  # Converte ausência de documento em resposta HTTP explícita.
        content, source_name = read_requirements()  # Lê o conteúdo atual e o nome real do arquivo.
    except FileNotFoundError as error:  # Não mascara a configuração incorreta do caminho.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error  # Explica qual documento está ausente.
    return {"source": source_name, "content": content}  # Devolve a fonte e o conteúdo lido.


@router.get("/roadmap")  # Publica percentual calculado dinamicamente a partir do arquivo Markdown.
def get_roadmap() -> dict[str, object]:  # Recalcula o progresso a cada chamada sem guardar percentuais duplicados.
    try:  # Converte ausência de roadmap em resposta HTTP explícita.
        content, source_name = read_roadmap()  # Lê o roadmap atual diretamente da raiz do projeto.
    except FileNotFoundError as error:  # Não transforma uma falha de leitura em resposta de sucesso.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error  # Explica qual documento está ausente.
    return build_roadmap_progress(content, source_name)  # Devolve tarefas e percentuais derivados do documento.
