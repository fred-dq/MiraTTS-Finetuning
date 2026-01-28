# MiraTTS Training with Configuration Files

Este documento explica como treinar o modelo MiraTTS usando arquivos de configuração YAML.

## Visão Geral

O script `train.py` agora suporta configuração via arquivo YAML, permitindo treinar com:
- **LJSpeech dataset**: Dataset padrão para TTS
- **Custom datasets**: Qualquer dataset com arquivo metadata no formato `filepath|text`

## Arquivos de Configuração

### Estrutura do Config YAML

```yaml
# Dataset configuration
dataset:
  type: "ljspeech"  # ou "custom"
  path: "/path/to/dataset/"
  num_samples: 20  # null para todos
  metadata_file: "metadata.csv"  # apenas para custom

# Training configuration
training:
  max_steps: 60
  learning_rate: 2.0e-4
  batch_size: 2
  gradient_accumulation_steps: 1
  warmup_steps: 10
  weight_decay: 0.01
  max_grad_norm: 1.0

# Model configuration
model:
  pretrained_model: "YatharthS/MiraTTS"
  output_dir: "outputs"
  save_steps: 50
  logging_steps: 10

# Logging configuration (optional)
logging:
  use_wandb: false
  wandb_project: "miratts-finetuning"
  wandb_run_name: null
  wandb_entity: null
  wandb_api_key: null
  use_tensorboard: false
  tensorboard_log_dir: "runs"

# HuggingFace Hub (optional)
hub:
  push_to_hub: false
  repo_name: null
  token: null
```

## Exemplos de Uso

### 1. Treinar com LJSpeech

```bash
# Usar config padrão
python train.py --config config_ljspeech.yaml

# Sobrescrever número de samples
python train.py --config config_ljspeech.yaml --override-num-samples 50

# Sobrescrever diretório de saída
python train.py --config config_ljspeech.yaml --override-output-dir ./my_outputs
```

### 2. Treinar com Dataset Customizado

#### Passo 1: Preparar o Dataset

Organize seu dataset assim:

```
my_dataset/
├── metadata.csv          # Arquivo com formato: filepath|text
├── wavs/
│   ├── audio001.wav
│   ├── audio002.wav
│   └── ...
```

#### Passo 2: Formato do Metadata

O arquivo metadata deve ter o formato `filepath|text` (um por linha):

```
wavs/audio001.wav|Esta é a primeira frase.
wavs/audio002.wav|Esta é a segunda frase.
wavs/audio003.wav|Mais uma frase de exemplo.
```

**Notas importantes:**
- Use `|` como separador
- O filepath pode ser absoluto ou relativo ao diretório do dataset
- Linhas vazias e começando com `#` são ignoradas
- Cada linha deve ter exatamente um `|` separando o caminho do texto

#### Passo 3: Criar Config

Crie ou edite `config_custom.yaml`:

```yaml
dataset:
  type: "custom"
  path: "/path/to/my_dataset/"
  metadata_file: "metadata.csv"
  num_samples: null  # null = todos os samples

training:
  max_steps: 100
  learning_rate: 2.0e-4
  batch_size: 2

model:
  output_dir: "outputs_custom"
```

#### Passo 4: Executar Treinamento

```bash
python train.py --config config_custom.yaml
```

## Parâmetros de Override (Linha de Comando)

Você pode sobrescrever alguns parâmetros via linha de comando:

```bash
python train.py --config config.yaml \
  --override-output-dir ./custom_output \
  --override-num-samples 100 \
  --override-max-steps 200
```

## Exemplos de Metadata

### Exemplo 1: Caminhos Relativos

```
audio/sample1.wav|Olá, mundo!
audio/sample2.wav|Este é um teste.
audio/sample3.wav|Treinamento de TTS.
```

### Exemplo 2: Caminhos Absolutos

```
/home/user/dataset/wavs/001.wav|Primeira frase.
/home/user/dataset/wavs/002.wav|Segunda frase.
/home/user/dataset/wavs/003.wav|Terceira frase.
```

### Exemplo 3: Com Comentários

```
# Este é um comentário - será ignorado
wavs/audio1.wav|Frase de exemplo um.

# Linhas vazias também são ignoradas
wavs/audio2.wav|Frase de exemplo dois.
```

## Logging com WandB (Weights & Biases)

O treinamento suporta logging automático com WandB para monitorar métricas em tempo real.

### Ativar WandB

#### Opção 1: Configurar no YAML

```yaml
logging:
  use_wandb: true
  wandb_project: "miratts-finetuning"
  wandb_run_name: "ljspeech-experiment-1"  # opcional
  wandb_entity: "seu-username"  # opcional
  wandb_api_key: null  # ou seu token
```

#### Opção 2: Usar Variável de Ambiente (Recomendado)

```bash
# Configure sua API key
export WANDB_API_KEY="seu_wandb_token_aqui"

# Execute o treinamento com WandB habilitado
python train.py --config config_with_wandb.yaml
```

#### Opção 3: Login Interativo

```bash
# Faça login uma vez
wandb login

# Execute o treinamento
python train.py --config config_with_wandb.yaml
```

### Métricas Logadas

O WandB irá registrar automaticamente:
- **Training loss** a cada step
- **Learning rate** ao longo do tempo
- **Configurações**: batch_size, learning_rate, max_steps, model_name, num_samples
- **GPU stats** (se disponível)

### Exemplo de Config com WandB

Veja o arquivo `config_with_wandb.yaml` para um exemplo completo.

## Upload para HuggingFace Hub

Para fazer upload do modelo treinado:

```yaml
hub:
  push_to_hub: true
  repo_name: "seu-usuario/seu-modelo"
  token: "hf_seu_token_aqui"  # ou use variável de ambiente HF_TOKEN
```

Ou use a variável de ambiente:

```bash
export HF_TOKEN="hf_seu_token_aqui"
python train.py --config config.yaml
```

## Troubleshooting

### Erro: "Metadata file not found"
- Verifique se o caminho do dataset está correto
- Verifique se o nome do arquivo metadata está correto no config

### Erro: "Audio file not found"
- Verifique se os caminhos no metadata estão corretos
- Use caminhos absolutos ou relativos ao diretório do dataset

### Erro: "No valid samples found"
- Verifique o formato do arquivo metadata (`filepath|text`)
- Verifique se os arquivos de áudio existem
- Certifique-se de usar `|` como separador (não vírgula ou tab)

### Warning: "Skipping malformed line"
- A linha não está no formato correto `filepath|text`
- Pode haver mais de um `|` na linha
- Pode faltar o separador `|`

## Script Antigo (train_ljspeech.py)

O script antigo `train_ljspeech.py` ainda está disponível para compatibilidade, mas recomenda-se usar o novo `train.py` com arquivos de configuração.

```bash
# Modo antigo (ainda funciona)
python train_ljspeech.py --ljspeech-path /path/to/ljspeech --num-samples 20

# Modo novo (recomendado)
python train.py --config config_ljspeech.yaml
```
