Sobre o projeto

Este projeto tem como objetivo utilizar a Inteligência Artificial (IA) para identificar, mapear e reduzir o desperdício de grãos no agronegócio. A proposta é analisar dados relacionados às perdas de grãos, e à perda de valor econômico, contribuindo para uma produção agrícola mais eficiente, sustentável e econômica.

A solução busca transformar dados em informações úteis para auxiliar produtores rurais e empresas do setor agrícola na identificação de problemas e na tomada de decisões.

Problema identificado

O desperdício de grãos representa um desafio para o agronegócio, causando prejuízos financeiros e impactos ambientais. Essas perdas podem acontecer durante a colheita, o transporte, o armazenamento e o processamento dos produtos agrícolas.

Além disso, a falta de monitoramento adequado dificulta a identificação das principais causas do desperdício e a criação de estratégias para reduzi-lo.

Objetivo geral

Desenvolver uma solução baseada em Inteligência Artificial capaz de analisar dados agrícolas, mapear ineficiências e auxiliar na redução do desperdício de grãos.

Funcionalidades propostas

* Mapeamento de desperdícios: identificar e registrar a quantidade de grãos perdidos durante as etapas da produção.
* Análise de consumo de água: avaliar o uso de recursos hídricos e identificar possíveis ineficiências.
* Análise de perdas financeiras: estimar o valor econômico dos grãos desperdiçados.
* Identificação de padrões: utilizar técnicas de análise de dados e Inteligência Artificial para encontrar possíveis causas das perdas.
* Geração de relatórios: apresentar informações que auxiliem na tomada de decisões.
* Sugestões de melhorias: indicar oportunidades para reduzir desperdícios e otimizar recursos, conforme os dados disponíveis.

👥 Público-alvo

* Produtores rurais;
* Empresas do agronegócio;
* Cooperativas agrícolas;
* Profissionais de logística e armazenamento de grãos;
* Pesquisadores e estudantes da área agrícola.

🌍 Objetivos de Desenvolvimento Sustentável (ODS)

O projeto está relacionado principalmente aos seguintes Objetivos de Desenvolvimento Sustentável da ONU:

* ODS 2 — Fome Zero e Agricultura Sustentável: contribuir para uma produção agrícola mais eficiente e sustentável.
* ODS 6 — Água Potável e Saneamento: incentivar o uso eficiente dos recursos hídricos.
* ODS 12 — Consumo e Produção Responsáveis: reduzir perdas de alimentos e promover o uso responsável dos recursos naturais.

💡 Como a Inteligência Artificial será utilizada?

A Inteligência Artificial poderá auxiliar na análise dos dados coletados, identificando padrões de desperdício, comparando resultados e apontando situações que merecem atenção.

Inicialmente, o projeto poderá trabalhar com dados registrados em planilhas ou arquivos de texto. Em etapas futuras, poderá incorporar modelos de aprendizado de máquina, bancos de dados e painéis de visualização para tornar as análises mais completas.

📊 Resultados esperados

Espera-se que a solução contribua para:

* Reduzir o desperdício de grãos;
* Diminuir prejuízos financeiros;
* Melhorar o controle da produção;
* Incentivar o uso eficiente da água;
* Apoiar decisões baseadas em dados;
* Promover práticas mais sustentáveis no agronegócio.

🚀 Conclusão

A proposta demonstra como a Inteligência Artificial pode ser aplicada a problemas reais do agronegócio. Ao mapear perdas, analisar recursos e transformar dados em informações relevantes, o projeto busca contribuir para uma agricultura mais produtiva, econômica e sustentável.

Tecnologia e sustentabilidade trabalhando juntas para reduzir desperdícios e melhorar o futuro do agronegócio.

## Arquitetura inicial da aplicação

O backend agora utiliza Python, FastAPI, SQLAlchemy e PostgreSQL com PostGIS.
A organização segue MVC em camadas: `controllers` recebe requisições HTTP,
`schemas` valida entradas e saídas, `services` aplica regras, `repositories`
consulta o banco e `models` define as entidades persistidas. Como a API entrega
JSON, os schemas e a documentação OpenAPI compõem a camada de apresentação.

O primeiro recurso espacial é o cadastro de propriedades com polígonos GeoJSON
em SRID 4326. O PostGIS calcula a área em hectares. A API também disponibiliza
`/api/v1/requirements`, que relê o arquivo `Requisitos.md` da raiz em cada
requisição, e `/api/v1/roadmap`, cujo percentual é derivado das caixas `[x]`
no arquivo `ROADMAP.md`.

## Iniciar toda a aplicação com Docker

Docker Desktop (incluindo Docker Compose) é o único pré-requisito externo. Crie
as configurações locais uma vez e suba a API e o PostgreSQL/PostGIS juntos:

```powershell
Copy-Item .env.example .env # Cria as configurações locais usadas pelos containers.
docker compose up --build -d # Constrói a imagem da API e inicia API e banco em segundo plano.
docker compose ps # Confirma o estado e a saúde de cada container.
docker compose logs -f api # Acompanha inicialização e erros da aplicação.
docker compose run --rm --no-deps api python -m pytest -q tests # Executa os testes automatizados dentro de um container.
```

Os containers carregam as dependências, habilitam PostGIS e inicializam as
tabelas de desenvolvimento automaticamente. O código em `app/` e os documentos
`Requisitos.md` e `ROADMAP.md` são montados do repositório, então mudanças nos
arquivos ficam disponíveis sem reconstruir a imagem. Os documentos são montados
somente para leitura. Dados PostgreSQL ficam no volume nomeado
`moqpa_postgres_data` e sobrevivem à recriação dos containers.

Com a stack iniciada, acesse `http://localhost:8000/docs` para explorar a API;
os endpoints ficam sob `/api/v1`. O PostGIS também fica disponível para
ferramentas locais na porta `5432`, vinculada somente ao próprio computador.
Para parar os containers sem apagar os dados, execute `docker compose down`.
Personalize as portas, as credenciais do banco e as configurações da aplicação
editando `.env`; a conexão interna com o banco acompanha as credenciais
configuradas para PostgreSQL.

## Primeiro tenant e acesso à API

Em `/docs`, execute `POST /api/v1/auth/register` para criar a organização e
seu primeiro administrador. Informe um `tenant_slug` exclusivo, nome, e-mail e
uma senha com pelo menos 12 caracteres. A resposta contém um token Bearer;
use **Authorize** no Swagger para autenticar e chamar as rotas protegidas.
O login em `POST /api/v1/auth/login` sempre pede slug, e-mail e senha. Um
administrador pode criar membros da própria organização em
`POST /api/v1/auth/users`; não é permitido escolher o tenant do novo membro.

Exemplo de cadastro de organização pelo Swagger ou pelo terminal:

```json
{
  "tenant_name": "Cooperativa Norte",
  "tenant_slug": "cooperativa-norte",
  "full_name": "Ana Produtora",
  "email": "ana@example.com",
  "password": "Minha-Senha-Segura-123"
}
```

Com o token autorizado no Swagger, `POST /api/v1/farms` recebe, por exemplo,
uma propriedade delimitada por um polígono GeoJSON:

```json
{
  "name": "Talhão 01",
  "owner_name": "Ana Produtora",
  "boundary": {
    "type": "Polygon",
    "coordinates": [[[-47.0, -23.0], [-46.999, -23.0], [-46.999, -23.001], [-47.0, -23.001], [-47.0, -23.0]]]
  }
}
```

O cadastro de propriedade em `POST /api/v1/farms` agora exige autenticação.
Seu `tenant_id` e `created_by_user_id` são obtidos do usuário validado e não
podem ser definidos no JSON de entrada. A listagem e a consulta individual
filtram os registros pela organização autenticada.

Para um banco que tenha propriedades criadas pela versão anterior sem tenant,
a migração interrompe a inicialização se encontrar registros existentes.
Faça backup e decida como atribuí-los antes de continuar; não remova o volume
do banco para contornar a proteção sem antes decidir se os dados precisam ser
preservados.

O Swagger em `/docs` é a interface disponível para explorar e testar o MVP; ainda
não foi criada uma interface visual própria de login, câmera ou dashboard. O
Compose disponibiliza uma configuração de desenvolvimento com recarga
automática. para produção, use uma chave JWT secreta e exclusiva por ambiente,
credenciais seguras, TLS e configurações de operação apropriadas. Alterações
futuras no schema também devem entrar em novas migrações Alembic.

## Detecção de imagens com YOLO

`POST /api/v1/analyses/detect` recebe uma imagem JPEG, PNG ou WEBP no campo
`image` e exige autenticação Bearer. Configure `YOLO_MODEL_PATH` com o caminho
dos pesos YOLO treinados; caminhos relativos são resolvidos a partir da raiz
do projeto. A confiança mínima pode ser ajustada em `YOLO_CONFIDENCE` (de 0 a
1). No Compose, os arquivos em `models/` são montados somente para leitura e
não são versionados.

O repositório não inclui pesos nem conjunto de imagens anotadas. Sem pesos
configurados, o endpoint retorna `503 Service Unavailable`; a detecção é
carregada sob demanda para que as demais rotas continuem disponíveis. A
resposta contém classes, confiança e caixas delimitadoras brutas do modelo.
Ela não representa contagem ou estimativa agronômica validada, nem é salva no
banco. Use pesos treinados e avaliados para as classes e condições de campo do
projeto antes de interpretar os resultados como grãos perdidos.

### Treinar o primeiro detector de soja

O projeto inclui um pipeline que valida e treina uma classe (`grao_soja`), mas
ainda não há imagens no repositório. Fotografe grãos de soja que realmente
ficaram no solo após a colheita, em condições variadas de solo, palha,
iluminação e câmera; inclua imagens sem grãos e anote-as manualmente com caixas
delimitadoras no formato YOLO. Não use imagens de grãos isolados em laboratório
como substitutas de cenas de campo.

Organize imagens e arquivos `.txt` correspondentes em
`datasets/soja/images/{train,val,test}` e `datasets/soja/labels/{train,val,test}`.
Cada linha de anotação deve seguir `0 x_center y_center width height`, com
coordenadas normalizadas entre 0 e 1. Use um arquivo `.txt` vazio para cada
imagem negativa sem grãos. Separe treino, validação e teste por talhão, data ou
sequência de captura para evitar que fotos quase idênticas apareçam em mais de
um conjunto. O [formato YOLO documentado pelo Ultralytics](https://docs.ultralytics.com/datasets/detect/)
usa um arquivo de rótulos por imagem e caixas normalizadas. O validador do
pipeline rejeita anotações inválidas, imagens sem arquivo de rótulo e
duplicatas exatas no dataset.

Depois de completar os três conjuntos, execute na raiz do repositório:

```powershell
python -m app.ml.train --data datasets/soja.yaml --model yolo26n.pt --epochs 100 --imgsz 640 --batch 16
```

O primeiro uso de `yolo26n.pt` pode baixar os pesos base oficiais do
[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/). O
[modo de treinamento](https://docs.ultralytics.com/modes/train/) aceita dataset
customizado e permite treinar a partir de pesos pré-treinados.
O pipeline treina com a partição de treino, valida durante o treinamento e
avalia os melhores pesos uma vez na partição de teste. Ele imprime o caminho de
`best.pt` e as métricas do teste; configure esse caminho em `YOLO_MODEL_PATH`
para servir o detector pela API. Não interprete métricas de teste como validação
agronômica: compare também com contagem manual em imagens independentes de campo.

O Ultralytics oferece os termos [AGPL-3.0 e Enterprise](https://www.ultralytics.com/license),
e a página oficial lista SaaS e serviços comerciais entre os casos que exigem
atenção à licença Enterprise. Antes de oferecer a API como serviço, revise os
termos e confirme a opção apropriada para o produto.