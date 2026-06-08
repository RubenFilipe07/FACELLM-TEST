# FaceLLM — Como rodar

Instruções rápidas para executar o script `facellm.py` neste repositório.

Pré-requisitos
- Python 3.10+ (teste com 3.11). Recomenda-se ter GPU NVIDIA com CUDA compatível.
- Espaço em disco e largura de banda para baixar o modelo (~vários GB).

Passos

1. Criar e ativar um virtualenv (Windows - cmd):

```powershell
python -m venv facellm
.\facellm\Scripts\activate.bat
```

ou (PowerShell):

```powershell
python -m venv facellm
.\facellm\Scripts\Activate.ps1
```

2. Atualizar `pip` e instalar dependências essenciais.

Observação: a instalação de `torch` depende da sua placa/CUDA; adapte o comando conforme o configurador do PyTorch (https://pytorch.org/get-started/locally/).

Exemplo (CUDA 12.8):

```powershell
python -m pip install -U pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
python -m pip install transformers==5.10.2 accelerate bitsandbytes safetensors huggingface-hub
```

Se você não tiver GPU, instale a versão CPU de `torch` conforme as instruções do PyTorch.

3. (Opcional) Configure seu token Hugging Face para evitar limites de download:

```powershell
set HUGGINGFACE_HUB_TOKEN=SEU_TOKEN_AQUI   # cmd
$env:HUGGINGFACE_HUB_TOKEN='SEU_TOKEN_AQUI' # PowerShell
```

4. Coloque a imagem que quer analisar no mesmo diretório ou atualize `IMAGE_PATH` em `facellm.py`.

5. Executar o script (com a venv ativada):

```powershell
python facellm.py
```

Para salvar logs:

```powershell
python facellm.py > run.log 2>&1
```

# Observação
- O código com o modelo de 8B foi testado em uma RTX 5070, o processo costuma ser lento devido ao tamanho do modelo.
