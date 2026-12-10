# Arquitetura atual do MOQPA

## Visão geral

O repositório contém um backend inicial em Python com FastAPI, PostgreSQL e
PostGIS. A aplicação está organizada em camadas MVC com serviços e repositórios
para manter rotas HTTP, validação, regras de negócio e consultas ao banco
separadas.

```text
Cliente HTTP
    |
    v
Controllers (FastAPI) ---> Schemas (Pydantic / entrada e saída JSON)
    |
    v
Services (regras de negócio)
    |
    v
Repositories (consultas SQLAlchemy)
    |
    v
Models (SQLAlchemy) ---> PostgreSQL + PostGIS
```

## Organização do código

- `app/main.py`: monta a aplicação FastAPI e conecta os controllers.
- `app/controllers/`: publica endpoints e encaminha requisições aos serviços.
- `app/schemas/`: valida os dados HTTP e define respostas documentadas no OpenAPI.
- `app/services/`: contém regras de negócio e leitura dinâmica dos documentos.
- `app/repositories/`: concentra consultas e gravações no banco.
- `app/models/`: define entidades persistidas e tipos espaciais.
- `app/database/`: configura sessões e inicialização local do schema.
- `app/core/`: centraliza configuração carregada do ambiente ou de `.env`.
- `tests/`: valida leitura dinâmica dos documentos, percentuais e rotas públicas.

## Isolamento multi-tenant

`Tenant` representa uma organização e `TenantUser` representa um membro vinculado
a exatamente uma organização. O cadastro cria a organização e seu primeiro
administrador; login exige o slug da organização, e-mail e senha. Senhas são
armazenadas com Argon2 e as rotas protegidas exigem tokens JWT de curta duração.
Administradores só podem criar membros no próprio tenant.

Cada registro empresarial deve incluir `tenant_id` obrigatório e toda consulta,
gravação, atualização ou exclusão futura deve derivar esse escopo do usuário
autenticado, nunca de um identificador enviado livremente pelo cliente. O modelo
atual de propriedades já segue essa regra e registra também o usuário criador.

## Dados espaciais

O primeiro modelo é `Farm`, correspondente a uma propriedade rural. Seu limite é
armazenado como `MULTIPOLYGON` no PostGIS com SRID 4326. O endpoint de cadastro
recebe geometria GeoJSON `Polygon` ou `MultiPolygon`; o serviço valida a
geometria e o PostGIS calcula a área em hectares usando medidas geodésicas.

## Endpoints implementados

- `GET /api/v1/health`: confirma que o processo da API responde; não verifica o banco.
- `GET /api/v1/requirements`: relê `Requisitos.md` na raiz a cada chamada.
- `GET /api/v1/roadmap`: calcula o progresso geral e por fase com base nas tarefas
  `[x]` de `ROADMAP.md`.
- `POST /api/v1/auth/register`: cria uma organização e seu primeiro administrador.
- `POST /api/v1/auth/login`: autentica no slug da organização indicado.
- `GET /api/v1/auth/me`: mostra o usuário e tenant associados ao token.
- `POST /api/v1/auth/users`: permite ao administrador criar usuários no próprio tenant.
- `POST /api/v1/farms`: exige JWT e cadastra a propriedade no tenant do usuário.
- `GET /api/v1/farms` e `GET /api/v1/farms/{farm_id}`: exigem JWT e filtram pelo tenant.
- `POST /api/v1/analyses/detect`: exige JWT e executa YOLO quando pesos treinados estão configurados.
- `POST /api/v1/analyses/segment`: exige JWT e executa inferência automática com a
  U-Net semântica, retornando sobreposição, máscara em resolução original e
  componentes conectados com estatísticas e visualização numerada.
- `/`: interface móvel para captura ou seleção de imagens e envio da análise automática.
- `/docs`: documentação interativa OpenAPI.

O Swagger continua disponível para explorar a API. A página inicial oferece o
scanner móvel, com captura pela câmera ou seleção de imagem, cadastro/login e
envio à análise automática. O resultado permite alternar entre foto original,
foto processada, máscara pixel a pixel e visualização numerada de componentes.
A inferência agrupa as classes U-Net `grao_quebrado` e `grao_intacto`, amplia a
probabilidade para a resolução original e calcula os componentes nessa máscara.
Essa ampliação preserva as dimensões da resposta, mas não recupera detalhes
perdidos ao reduzir a imagem para a entrada do modelo. Os componentes conectados
podem conter mais de um grão. O modelo foi validado
somente em imagens de uma plataforma experimental, não em fotos de perdas no
campo; não há validação agronômica nem persistência das análises. Cobertura
prevista de pelo menos 95% da imagem gera um aviso de revisão não bloqueante,
heurística baseada no domínio azul e não uma confiança calibrada. A rota YOLO
continua independente. As fotografias anotadas de campo ficam em
`datasets/field_validation/`; treino, avaliação por condições e comparação de
checkpoints permanecem fora da rota de produção.

## Configuração e execução

`Dockerfile` cria a imagem da API e `compose.yaml` define os serviços da API e
do PostgreSQL/PostGIS. `alembic upgrade head` aplica as migrações versionadas
antes de iniciar a aplicação. A migração inicial detecta o schema legado: se
existirem propriedades sem tenant, ela interrompe o upgrade e exige uma decisão
explícita de migração, em vez de atribuir ou expor registros arbitrariamente.
O código Python e os documentos raiz são montados para permitir iteração sem
reconstruir a imagem. Os dados persistem no volume nomeado do PostgreSQL.
O container instala PyTorch CPU-only para evitar dependências CUDA; o
treinamento com GPU deve usar um ambiente local configurado para CUDA.

## Limites atuais e próximos passos

O cadastro espacial de propriedades e o scanner móvel estão implementados,
mas análises ainda não são persistidas e não há histórico, relatórios ou
cálculos agronômicos de perdas. A segmentação automática U-Net é um protótipo
baseado em imagens de laboratório e pode falhar em fundos e condições fora
desse domínio; não há pesos YOLO treinados para grãos perdidos no campo.
A validação automatizada de persistência e o piloto em propriedades reais
seguem pendentes.
O arquivo `ROADMAP.md` acompanha essas tarefas e calcula o percentual a partir
das caixas marcadas. O `main.py` legado permanece na raiz, mas não é usado pela
API.

`Requisitos.md` consolida necessidades preliminares do produto. Cultura inicial,
metodologia agronômica, critérios mensuráveis e requisitos não funcionais ainda
dependem da pesquisa e validação previstas na Fase 1; as estimativas de perdas
não fazem parte da API atual.
