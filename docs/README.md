# Documentação da aplicação

## Produto Fotuni

Comece pelo [índice da documentação por marcos](produto/README.md). O índice identifica o marco atual, os rascunhos e as condições para avançar.

## Aplicação local de pesquisa

- [Como abrir e usar](../README.md).
- [Arquitetura e responsabilidades](arquitetura_software.md).
- [Interface da aplicação local](interface_fotuni.md).
- [Fotografias, modelos e dados locais](dados_modelos_privacidade.md).
- [Separação da aplicação e da pesquisa](organizacao_aplicacao_20261021.md).
- [Ambiente e dependências](../requirements/README.md).

Índices externos devem apontar para fotografias disponíveis. As instruções de restauração do ZIP preservado permitem recuperar os índices históricos em um destino novo, quando necessário.

## Verificação funcional com fotografias reais

`scripts/validate_app_acceptance.py` executa preparação, buscas, paginação, atualização e remoção de um álbum exclusivo de teste. Para consultar os parâmetros:

```powershell
cd C:\Projeto_de_Pesquisa
& .\laboratorio\cibir_gpu\Scripts\python.exe scripts\validate_app_acceptance.py --help
```

Use uma pasta externa de teste, com mais de 50 fotos, uma referência com várias pessoas e os formatos a verificar. Os 62 exemplares do teste anterior estão preservados somente no ZIP, em `Projeto_de_Pesquisa/outputs/acceptance_runs/usuario_20261021/fotos_teste`; extraia apenas essa amostra para uma pasta temporária se quiser repetir o mesmo teste. Forneça essa pasta em `--photo-dir`, um destino novo em `--run-root` e um nome exclusivo em `--album-name`.

Essa amostra não possui JPEG acima do limite normal do decodificador: use `--skip-oversized-jpeg` para registrar explicitamente a ausência dessa prova. O simulador fornece o upload programaticamente; os modelos e as buscas são reais. Os testes funcionais não medem acurácia.
