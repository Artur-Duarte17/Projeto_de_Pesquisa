# Fotuni

**momentos únicos, fáceis de encontrar.**

Aplicação local para encontrar uma pessoa em um álbum ou recuperar fotografias visualmente parecidas. A interface é feita em Streamlit e abre no navegador; as buscas e os índices são processados neste computador.

## Abrir no computador de Artur

No PowerShell:

```powershell
cd C:\Projeto_de_Pesquisa
& .\laboratorio\cibir_gpu\Scripts\python.exe -m streamlit run scripts\app\streamlit_app.py --server.address 127.0.0.1
```

Acesse **http://127.0.0.1:8501**. Para encerrar, pressione **Ctrl+C** no terminal. O ambiente existente em `laboratorio/cibir_gpu` foi mantido no mesmo caminho.

## Usar

1. Abra **Meus álbuns**, escolha **Adicionar álbum** e informe um nome e a pasta das fotografias ou o link de uma pasta do Google Drive.
2. Clique em **Preparar álbum** e aguarde a análise. CPU é o padrão; CUDA exige o ambiente e a GPU configurados.
3. Em **Buscar fotos**, escolha o álbum e o tipo de busca na seção **Defina a busca**. Envie uma foto de referência e, para encontrar uma pessoa, escolha o rosto desejado.
4. Clique em **Buscar fotos no álbum** e confira os resultados. Eles são paginados; o limite pode ser ajustado.

JPEG, PNG, WebP, BMP e HEIC/HEIF são reconhecidos. Vídeos não entram na indexação. Preparar ou atualizar um álbum grava descritores e metadados em `outputs/collections`; os originais precisam continuar disponíveis. A remoção de um álbum exige confirmação e remove seus índices, preservando as fotografias.

Para uma pasta do Google Drive, use um link que já permita listar e baixar as fotos sem login. A preparação analisa todas as fotos compatíveis da pasta e das subpastas. As etapas facial e visual leem os arquivos do Drive em temporários removidos após o uso. A galeria e o ZIP consultam os originais sob demanda e exigem internet.

A preparação continua em segundo plano ao navegar ou fechar a aba. Ao voltar, o acompanhamento mostra a etapa atual, as fotos analisadas em cada uma das duas etapas e o tempo decorrido, com atualização a cada dois segundos. Mantenha a aplicação e o computador ligados. O estado fica salvo por álbum; falhas e interrupções ficam visíveis para uma nova tentativa. A contagem mede fotos examinadas, incluindo as que não puderam ser lidas; completar a primeira etapa ainda não libera a busca. Preparações iniciadas antes desse acompanhamento mostram o estado disponível, sem contagens parciais retroativas.

O perfil **Pesquisa** libera a fusão facial + global e índices externos informados manualmente. A fusão é experimental e não tem superioridade garantida. Os resultados ordenam semelhanças; a pontuação não é uma porcentagem de certeza sobre a identidade.

As opções **Buscar fotos** e **Meus álbuns** ficam no alto da área principal, também em janelas estreitas. As etapas da busca são: definir álbum e tipo, enviar referência e confirmar a busca. **Preferências**, na lateral, reúne o perfil de uso e o processamento; a ajuda fica em **Como usar o Fotuni**. Em telas pequenas, os campos e as fotos se organizam verticalmente.

O **Resumo da preparação · fotos disponíveis e avisos** distingue arquivos analisados, fotos disponíveis na busca visual, fotos com rosto e falhas de leitura. Uma foto sem rosto ainda pode participar da busca visual. Quando houver falhas, abra o resumo para conferir os arquivos e a orientação de correção. Mensagens de erro mantêm o diagnóstico em **Detalhes técnicos do erro**. O cadastro indica campos inválidos antes de iniciar a preparação e oferece uma ação para voltar aos álbuns.

Os resultados seguem a ordem de classificação também na leitura por teclado e em telas estreitas. Use **Anterior**, **Próxima** ou o número da página para percorrer até 24 fotos por vez. **Ampliar foto** abre uma prévia e a localização do original; isso não copia nem exporta o arquivo. Se a referência não tiver rosto detectável, a interface oferece **Procurar fotos parecidas**, usando a imagem inteira. As prévias têm texto alternativo com posição e nome do arquivo, sem inferir o conteúdo da fotografia.

## Organização

| Pasta | Conteúdo |
|---|---|
| `scripts/app` | Interface, estado da sessão e páginas de álbuns |
| `scripts/retrieval` | Regras de ranking, busca, modelos, imagens e armazenamento |
| `scripts/face`, `scripts/global`, `scripts/fusion` | Indexadores e comandos operacionais de busca |
| `tests` | Testes da aplicação e do núcleo compartilhado |
| `requirements` | Dependências de referência e lock do ambiente validado |
| `docs` | Uso, arquitetura e tratamento dos dados |
| `outputs` | Dados locais gerados durante o uso, ignorados pelo Git |
| `laboratorio` | Ambiente Python local, ignorado pelo Git |

O repositório Git continua nesta raiz. Monografia, bases, avaliações, scripts históricos e evidências foram realocados para o arquivo local. O [registro da organização](docs/organizacao_aplicacao_20261021.md) informa os caminhos e a preservação.

## Ambiente e verificação

O ambiente de referência utiliza Python 3.10, InsightFace/ArcFace com SCRFD e ResNet50. O ranking usa NumPy em memória. O arquivo canônico continua com seu nome histórico: `requirements/experiment-gpu.lock.txt`; os antigos arquivos de dependências por etapa foram arquivados. Veja [as instruções de ambiente](requirements/README.md).

```powershell
cd C:\Projeto_de_Pesquisa
& .\laboratorio\cibir_gpu\Scripts\python.exe -m unittest discover -s tests -v
& .\laboratorio\cibir_gpu\Scripts\python.exe scripts\validate_environment.py --require-cuda
```

O teste integrado `scripts/validate_app_acceptance.py` é separado da suíte: processa fotos reais e cria um álbum exclusivo de validação. Consulte [a documentação](docs/README.md) antes de executá-lo.

Recortes, vetores e pesos são processados neste computador. Os originais ficam na pasta local ou no Google Drive, conforme a origem do álbum. Para o novo acervo autorizado, a restrição informada por Artur é **não exibir fotografias de crianças** em demonstrações e documentos. A aplicação não faz essa triagem automaticamente. Veja [dados e modelos](docs/dados_modelos_privacidade.md).
