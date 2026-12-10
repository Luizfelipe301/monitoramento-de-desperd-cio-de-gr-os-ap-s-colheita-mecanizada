# Requisitos do MOQPA

## Situação desta revisão

Este documento consolida os requisitos preliminares encontrados nas notas do
projeto. Eles ainda não foram validados com agricultores, agrônomos ou operadores
de colheitadeiras. Portanto, nenhuma estimativa, unidade, cultura ou protocolo
abaixo deve ser tratado como decisão agronômica final.

Os itens marcados como **Pendente de validação** precisam ser discutidos na
Fase 1 do roadmap. A ausência de uma decisão também está registrada
explicitamente, em vez de ser preenchida por suposição.

## Objetivo e usuários

O sistema pretende apoiar a medição de grãos que permanecem no solo após a
colheita mecanizada, apresentando informações que ajudem o produtor a entender
e acompanhar as perdas. Os públicos inicialmente considerados são produtores
rurais, agrônomos e operadores de colheitadeiras; confirmar seus perfis e
necessidades é uma atividade pendente de pesquisa.

## Requisitos funcionais preliminares

| ID | Requisito | Situação |
| --- | --- | --- |
| RF-01 | Permitir que uma pessoa crie uma conta e informe os dados necessários para identificar sua organização e propriedade rural. | Levantado; campos e fluxo pendentes de validação |
| RF-02 | Permitir autenticação de usuários cadastrados. | Levantado; fluxo de acesso pendente de validação |
| RF-03 | Permitir informar a área usada na análise em uma unidade de superfície aceita pelo sistema. As notas mencionam hectares, alqueires e metros quadrados. | Levantado; unidade padrão, conversões e tipos de alqueire pendentes de validação |
| RF-04 | Permitir informar o preço de referência da saca para estimar o valor financeiro da perda. | Candidato; cultura, massa da saca, moeda e momento de aplicação do preço pendentes de validação |
| RF-05 | Permitir capturar e revisar uma imagem da área analisada, com opção de descartar e capturar novamente. | Protótipo web móvel implementado; dispositivos, qualidade mínima e condições de captura pendentes de validação |
| RF-06 | Apresentar uma estimativa de grãos perdidos a partir da imagem e da área amostrada. | Objetivo do produto; método, unidade e critérios de aceitação pendentes de validação |
| RF-07 | Apresentar a perda estimada em sacas e, se validado, em peso e valor financeiro. | Candidato; fórmulas, fatores de conversão e limites de confiança pendentes de validação |
| RF-08 | Permitir registrar amostras de diferentes pontos e calcular um resultado agregado, caso a metodologia de campo confirme essa abordagem. | Candidato; quantidade, distribuição e regra de agregação pendentes de validação |
| RF-09 | Manter histórico de análises para acompanhar resultados ao longo do tempo. | Candidato; dados registrados, retenção e acesso pendentes de validação |
| RF-10 | Permitir comparar resultados entre talhões ou regulagens de colheitadeira. | Candidato; dados necessários e método de comparação pendentes de validação |

## Requisitos não funcionais preliminares

O material anterior não especificava requisitos não funcionais mensuráveis. Os
tópicos abaixo são perguntas para a Fase 1, não compromissos de desempenho ou
decisões já aprovadas:

- **Usabilidade:** qual é o fluxo mínimo aceitável para capturar uma amostra e
  entender o resultado? O uso precisa funcionar com conectividade limitada?
- **Desempenho:** qual tempo de resposta é aceitável para envio e análise de uma
  imagem no campo?
- **Qualidade da estimativa:** quais erros de contagem e de conversão são
  aceitáveis quando comparados a uma medição manual padronizada?
- **Privacidade e segurança:** quais dados pessoais, da propriedade e da
  operação serão armazenados, por quanto tempo e com quem poderão ser
  compartilhados?
- **Compatibilidade e acessibilidade:** quais dispositivos, sistemas
  operacionais e condições de uso precisam ser atendidos?
- **Disponibilidade e operação:** como o sistema deve comunicar falhas de
  captura, conectividade ou processamento e permitir a recuperação da análise?

## Decisões e evidências pendentes

1. Entrevistar agricultores, agrônomos e operadores para confirmar problemas,
   usuários, fluxo e prioridades.
2. Identificar a cultura inicial e o tipo de grão que será reconhecido.
3. Definir com orientação agronômica a área de referência, a coleta de amostras,
   a contagem manual de comparação e os fatores de conversão.
4. Confirmar unidades de área, definição de saca e parâmetros para estimar
   peso e valor financeiro.
5. Definir critérios de aceitação mensuráveis para a estimativa e para os
   requisitos não funcionais.
6. Registrar decisões, participantes, evidências e data de validação antes de
   considerar os requisitos aprovados.

## Relação com a implementação atual

Este documento descreve necessidades preliminares do produto, não uma lista de
funcionalidades já disponíveis. A API atual implementa cadastro e autenticação
multi-tenant, cadastro de propriedades com área calculada a partir de limites
espaciais, um endpoint autenticado de detecção YOLO com pesos configuráveis e
um endpoint autenticado de segmentação automática com U-Net. A interface web
móvel inicia a câmera no navegador, permite capturar ou selecionar uma imagem
e enviá-la sem marcações manuais. O checkpoint semântico de quatro classes
agrupa grão quebrado e intacto no resultado binário. A validação disponível
usa famílias de imagens de uma plataforma experimental; não há fotos anotadas
de campo nem estimativas agronômicas validadas. Sem configurar pesos YOLO, a
rota correspondente informa que o serviço está indisponível.
Persistência e histórico de análises e estimativas de perdas ainda não estão
implementados.
