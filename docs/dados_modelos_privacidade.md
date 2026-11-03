# Fotografias, modelos e dados locais

## Tratamento na aplicação

A preparação lê as fotografias e extrai descritores numéricos com modelos previamente treinados. Não treina uma nova rede. A busca compara esses descritores e apresenta as imagens correspondentes.

Os índices são gravados em `outputs/collections`; as referências enviadas pela tela ficam em `outputs/app_uploads`. Fotos, recortes e descritores faciais continuam sendo dados vinculáveis às pessoas. Essas pastas e os pesos dos modelos são ignorados pelo Git. Preparar um álbum não cria um backup dos originais.

## Acervo indicado por Artur

O novo acervo está em `C:\Users\Artur\Downloads\Fotos`. Artur informou autorização para avaliação científica e exemplos/demonstrações, com a restrição de **não mostrar fotografias de crianças**. A seleção das imagens exibidas exige revisão humana; a aplicação não estima idade nem bloqueia automaticamente essas imagens. Vídeos do acervo não entram na indexação.

Os testes funcionais verificam preparação e recuperação. Um novo resultado científico exige consultas, relevância e protocolo documentados; o funcionamento da tela não mede acurácia.

## Modelos e preservação

O ambiente validado utiliza InsightFace 0.2.1, o pacote de modelos `buffalo_l` e ResNet50. O registro técnico anterior documentava condições específicas para uso dos pesos InsightFace em pesquisa não comercial. O nome do perfil **Uso pessoal** não altera essas condições. A reorganização não concedeu novas licenças e não publicou pesos.

O registro anterior de origens e restrições de Gallagher, LFW e Holidays permanece na documentação científica preservada. O ZIP congelado, a monografia e seus exemplos contêm material privado; permanecem no arquivo local.
