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
O container instala PyTorch CPU-only para manter a imagem sem as bibliotecas
CUDA; para treinar usando GPU, execute o pipeline em um ambiente local com
PyTorch CUDA configurado.

Com a stack iniciada, acesse `http://localhost:8000/docs` para explorar a API;
os endpoints ficam sob `/api/v1`. O PostGIS também fica disponível para
ferramentas locais na porta `5432` por padrão, vinculada somente ao próprio
computador. Se essa porta estiver ocupada, defina `POSTGRES_PORT=5433` no `.env`.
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

O Swagger em `/docs` continua disponível para explorar e testar a API. A
interface móvel do scanner pode ser aberta em `http://localhost:8000/`. Ao
abrir a página, o navegador solicita acesso à câmera e inicia a câmera traseira
quando disponível. A câmera é acessada pelo navegador no dispositivo, não pelo
container da API. Fora de `localhost`, os navegadores exigem HTTPS; também é
necessário conceder permissão à câmera. Se ela não estiver disponível, é
possível selecionar uma imagem JPEG, PNG ou WEBP.

Na tela, capture ou selecione uma imagem e escolha **Analisar imagem**; não é
necessário marcar grãos, pontos de fundo ou treinar o classificador. O envio
exige entrar com organização, e-mail e senha; a tela também permite criar uma
organização. A imagem é enviada ao endpoint autenticado
`POST /api/v1/analyses/segment`, que executa a U-Net automaticamente. Verde
indica pixels classificados como provável grão; a máscara usa verde sobre fundo
preto. Após processar, alterne entre **Original**, **Processada**, **Máscara**
e **Componentes**. É possível analisar outra imagem sem recarregar a página.
Veja os detalhes e as limitações abaixo. Área, cultura, densidade, estimativas
em peso e valor permanecem sem definição até validação agronômica. O acesso ao
scanner não substitui as demais rotas da API.

O Compose disponibiliza uma configuração de desenvolvimento com recarga
automática. Para produção, use uma chave JWT secreta e exclusiva por ambiente,
credenciais seguras, TLS e configurações de operação apropriadas. Alterações
futuras no schema também devem entrar em novas migrações Alembic.

## Segmentação automática e detecção com YOLO

O endpoint autenticado `POST /api/v1/analyses/segment` recebe somente a imagem
no campo `image`; não aceita nem exige amostras manuais. A inferência usa
`SmallSoybeanUNet`, treinada para quatro classes semânticas (`fundo`,
`grao_quebrado`, `grao_intacto`, `impureza`). O serviço soma as probabilidades
das duas classes de grão e agrupa fundo e impurezas como não-grão. A imagem é
redimensionada preservando proporção para caber na entrada de treinamento
(320 x 256); as probabilidades são interpoladas de volta à resolução original
antes de gerar a máscara e analisar componentes conectados. Isso preserva as
dimensões da resposta, mas não recupera detalhes perdidos ao reduzir a entrada.
O endpoint retorna imagem processada, máscara binária colorida e componentes;
não emite caixas nem pontuações de confiança por componente, pois a segmentação
semântica não é um detector de instâncias.
Para imagens de exibição acima de 1280 pixels no maior lado, as visualizações
são reduzidas; a máscara e as estatísticas permanecem na resolução original.
Quando a máscara classifica 95% ou mais da fotografia como grão, a resposta
inclui um aviso não bloqueante para revisão. Esse limite é uma heurística
ancorada na maior cobertura observada no conjunto azul de referência; não é uma
probabilidade de confiança nem um detector geral de imagens fora do domínio.

O checkpoint incluído em `models/production/soybean_unet_4class.pt` foi
selecionado entre os pesos existentes usando métricas no conjunto de validação
separado por famílias de origem. O relatório binário registrado em
`models/production/validation_binary_metrics.json` usa 560 imagens de treino,
120 de validação e 120 de teste, agrupadas em 28/6/6 famílias. Avaliadas em
320 x 256 pixels, as máscaras de teste obtiveram IoU 0,940, precisão 0,967 e
recall 0,970. O loop de avaliação do modelo em CPU levou 0,113 s por imagem em lotes de
8. A função de serviço completa (decodificação, inferência, componentes e
visualizações) levou em média 1,05 s em seis imagens reservadas de 1280 x 1024,
ou 1,00 s após a primeira chamada que carregou os pesos. Esses tempos não
incluem transporte HTTP/rede nem serialização da resposta.

Esse resultado mede somente as variantes reservadas do dataset de plataforma
experimental, capturado com câmera industrial sobre fundo azul. Não demonstra
generalização para fotografias independentes em fundo branco, solo, palha,
sombras ou cenas após a colheita. Um teste exploratório com fundo branco
sintético mostrou que o modelo pode classificar quase todo o fundo como grão;
não use esse resultado como validação em uma fotografia real. As métricas são
de pixels, não de grãos individuais. Componentes que se tocam podem continuar
unidos e não são uma contagem validada. A máscara não confirma a espécie nem
estima perdas; análises não são salvas no banco. Use `SOYBEAN_SEGMENTATION_MODEL_PATH`
para selecionar outro checkpoint compatível.

O endpoint YOLO original `POST /api/v1/analyses/detect` continua disponível e
recebe uma imagem no campo `image`. Configure `YOLO_MODEL_PATH` com pesos YOLO
treinados; sem esse arquivo, esse endpoint retorna `503 Service Unavailable`.
A confiança mínima pode ser ajustada em `YOLO_CONFIDENCE` (de 0 a 1). No
Compose, os arquivos em `models/` são montados somente para leitura. O checkpoint
U-Net de produção está incluído no repositório; pesos YOLO personalizados não.

O repositório agora inclui um dataset de segmentação de qualidade da soja, mas
ele foi capturado em uma plataforma experimental com câmera industrial; não
representa grãos perdidos no chão após a colheita. Ainda não há imagens de
cenas de campo anotadas nem pesos YOLO treinados. O k-NN supervisionado por
marcações permanece somente na trilha experimental de comparação, não no fluxo
do produto. Para uso no campo, reúna dados de campo, treine e avalie o detector
com o protocolo descrito abaixo e valide os resultados manualmente.

### Treinar o primeiro detector de soja

O projeto inclui um pipeline que valida e treina uma classe (`grao_soja`), mas
ainda não há imagens de cenas de campo no formato YOLO. Fotografe grãos de soja
que realmente ficaram no solo após a colheita, em condições variadas de solo,
palha, iluminação e câmera; inclua imagens sem grãos e anote-as manualmente
com caixas delimitadoras no formato YOLO. Não use imagens de grãos isolados em
laboratório como substitutas de cenas de campo.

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

### Treinar o segmentador do dataset de qualidade

`Mechanical-harvest Soybean Images Dataset/VOC2007` contém 800 imagens e 800
máscaras semânticas com fundo, grão quebrado, grão intacto e impureza. As
máscaras são usadas diretamente: não são convertidas em caixas YOLO. O novo
treinador usa uma U-Net pequena e mantém esse objetivo separado do detector de
perdas em campo e do classificador k-NN interativo. O script `main.py` dentro
do dataset é apenas uma visualização das máscaras, não um modelo treinado.

As 800 imagens correspondem a 40 famílias de origem com 20 variantes
augmentadas por família. Os arquivos oficiais `train.txt`, `val.txt` e
`test.txt` distribuem variantes das mesmas 40 famílias entre os três
conjuntos, o que vazaria informação entre treino e avaliação. O treinador
ignora essa divisão e cria uma divisão determinística por família, com 28
famílias para treino, 6 para validação e 6 para teste (560/120/120 imagens).

Na raiz do repositório, execute:

```powershell
python -m app.ml.train_segmentation --epochs 30 --batch 8 --imgsz 320
```

O dispositivo é escolhido automaticamente; `--device cpu` ou `--device cuda`
pode ser informado. Os pesos `best.pt` e `metrics.json` são gravados em uma
nova pasta dentro de `models/runs/segmentation/`, que não é versionada. A
avaliação final usa somente famílias reservadas para teste e informa IoU por
classe, mIoU e acurácia por pixel. Esse checkpoint é de segmentação semântica,
não é compatível com `YOLO_MODEL_PATH`; a rota de segmentação automática usa
`SOYBEAN_SEGMENTATION_MODEL_PATH`. Não interprete o resultado como validação de
perdas no campo: há apenas 40 cenas de origem, capturadas em uma plataforma
experimental, e são necessárias novas imagens independentes para avaliar
generalização.

### Coleta, ajuste e avaliação com fotos de campo

O diretório `datasets/field_validation/` contém apenas a estrutura e exemplos
de esquema; atualmente não há fotografias de campo anotadas. Para registrar
fotos, siga o [protocolo de coleta e anotação](./datasets/field_validation/README.md).
Use um ID de família comum para variantes da mesma cena ou sequência e registre
superfície, iluminação, arranjo, câmera e distância:

```powershell
python -m app.experiments.field_validation register --image "C:\fotos\solo.jpg" --image-id solo_001 --family-id talhaoA_sessao1_area03 --surface soil --lighting sunlight --arrangement isolated --camera celular_modelo --distance-cm 45
python -m app.experiments.field_validation import-labelme --image-id solo_001 --labelme-json "C:\anotacoes\solo_001.json"
python -m app.experiments.field_validation validate
```

Anote com rótulos LabelMe explícitos `grao_quebrado`, `grao_intacto` e
`impureza`; pixels sem polígono são fundo. IDs semânticos v2: `0=fundo`,
`1=grão quebrado`, `2=grão intacto`, `3=impureza`. A máscara de instâncias
mantém um ID por grão/fragmento. Dois grãos encostados precisam de dois
polígonos distintos. O modelo de produção continua agrupando as classes
intacto/quebrado como provável grão durante a inferência.

Quando houver famílias anotadas em treino, validação e teste, é possível
ajustar o checkpoint atual com mistura balanceada do VOC azul e das fotos de
campo. O melhor checkpoint é escolhido pela validação de campo, e a partição de
teste de campo fica separada:

```powershell
python -m app.ml.train_segmentation --field-data datasets/field_validation --initial-checkpoint models/production/soybean_unet_4class.pt --field-fraction 0.5 --epochs 30 --batch 8 --imgsz 320
```

O ajuste exige máscaras semânticas anotadas em cada divisão familiar; omitir
`--initial-checkpoint` treina a U-Net do zero. `--field-fraction` controla a
fração amostrada de imagens de campo em cada época. O treinamento reporta
métricas de validação e teste de campo separadamente e não promove os pesos
automaticamente para produção. O carregador não aplica augmentation; sem
fotografias de campo suficientes não há evidência para escolher transformações
ou afirmar que melhoram a generalização.

Compare o checkpoint de produção e um candidato no mesmo conjunto de teste,
agrupado por família:

```powershell
python -m app.experiments.field_validation evaluate-models --baseline models/production/soybean_unet_4class.pt --candidate models/runs/segmentation/SEU_RUN/best.pt --split test
```

O relatório JSON inclui IoU, precisão, recall, F1, acurácia por pixel,
falsos positivos no fundo, pixels de grão não identificados e tempo de
inferência, com resultados por família, superfície, iluminação, arranjo,
câmera e distância. Métricas de instância (uniões, fragmentações, falsos
positivos e objetos não identificados) só aparecem com máscaras individuais e
usam componentes conectados como proposta experimental. Sem imagens anotadas,
o comando grava `no_annotated_images`, sem inventar métricas. No estado atual
não há métricas válidas para condições de campo.