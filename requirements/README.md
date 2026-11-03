# Ambiente de referência

`experiment-gpu.in` é a definição canônica e `experiment-gpu.lock.txt` fixa suas dependências. Os nomes históricos foram mantidos para conservar o vínculo com o ambiente já validado. Os seis arquivos antigos por etapa estão na pesquisa preservada.

O lock é específico de **Python 3.10 no Windows de 64 bits**, com PyTorch/torchvision para CUDA 12.8 e ONNX Runtime GPU. O ambiente existente também permite selecionar CPU na interface. Não houve reinstalação ou atualização de pacotes durante a reorganização.

Neste computador, use `laboratorio/cibir_gpu/Scripts/python.exe`. O ambiente não integra o Git nem o ZIP congelado; as versões e pesos de referência foram documentados no ZIP. A definição ainda contém dependências científicas do ambiente compartilhado, evitando alterar uma instalação que funciona.

Para recriar em outro diretório compatível, com Python 3.10 instalado:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements\experiment-gpu.lock.txt
& .\.venv\Scripts\python.exe scripts\validate_environment.py --require-cuda
```

O teste CUDA depende também da GPU e do driver disponíveis. Esse procedimento de instalação é uma referência; a reorganização validou o ambiente existente, sem repetir uma instalação limpa.
