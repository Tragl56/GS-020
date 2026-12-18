# Blue Horizon: classificação de animais marinhos

Experimento de visão computacional desenvolvido em equipe com Python e TensorFlow/Keras. A versão atual classifica imagens nas **categorias fornecidas pelo dataset**. Ela não identifica o estado de conservação de um animal: os rótulos de ameaça não estão disponíveis na base usada.

## O experimento

- Dados: [Sea Animals Image Dataset — Kaggle](https://www.kaggle.com/datasets/vencerlanz09/sea-animals-image-dataste), organizado em pastas de categorias. Confira a licença e as condições de uso no Kaggle.
- Auditoria: validação de arquivos com Pillow; SHA-256 para remover cópias exatas e excluir imagens com rótulos conflitantes. A auditoria não identifica imagens quase iguais.
- Divisão: estratificada por categoria, com 70% para treino, 15% para validação e 15% para teste; semente `42`. As imagens idênticas são tratadas antes da divisão.
- Modelo: MobileNetV2 com pesos ImageNet, camadas de extração congeladas e uma camada de saída *softmax* treinada para as categorias disponíveis. As imagens são redimensionadas para 96 × 96 e recebem o pré-processamento da MobileNetV2.
- Seleção: *early stopping* pela perda de validação, com restauração dos melhores pesos. O conjunto de teste é usado somente após o treinamento e seleção pela validação.

## Resultados

Execução local em CPU, com TensorFlow 2.22.0, semente 42 e até 15 épocas. Após remover 30 cópias duplicadas e 42 grupos com rótulos conflitantes (87 arquivos), restaram **13.594 imagens únicas** em 23 categorias. A divisão foi de 9.515 imagens para treino, 2.039 para validação e 2.040 para teste. Nenhuma imagem com hash idêntico aparece em mais de um conjunto.

| Métrica no teste independente | Resultado |
|---|---:|
| Acurácia | 71,91% |
| Acurácia balanceada | 69,02% |
| F1 macro | 68,72% |

O treinamento parou após seis épocas e restaurou os pesos da época 3, que teve a menor perda de validação. O F1 variou entre as categorias: por exemplo, 92,31% em `Turtle_Tortoise` (286 imagens de teste) e 52,55% em `Fish` (74 imagens de teste). O [relatório completo](results/run-2026-12-18/classification_report.json), a [matriz de confusão](results/run-2026-12-18/confusion_matrix.csv) (linhas: classe real; colunas: classe predita; ordem em `classes.json`), o [manifesto de divisão](results/run-2026-12-18/split_manifest.csv), a auditoria e os pesos da cabeça treinada estão disponíveis em [results/run-2026-12-18](results/run-2026-12-18/).

Essas métricas são de uma divisão por imagem e não asseguram generalização para outro conjunto, ambiente ou fonte. Fotografias visualmente semelhantes, versões editadas ou registros do mesmo animal podem aparecer em conjuntos diferentes; duplicatas por SHA-256 não detectam esses casos. Algumas classes representam grupos amplos ou sobrepostos, e é possível que imagens da base tenham aparecido no pré-treinamento ImageNet. As pontuações não foram calibradas.

## Reproduzir

Requisitos: Python 3.12, acesso à internet para baixar pesos ImageNet e dados, e memória e tempo de processamento suficientes. Os dados não estão incluídos no repositório.

1. Baixe e descompacte a base do Kaggle. Não inclua credenciais `kaggle.json` no repositório. Use o diretório que contém diretamente uma pasta por categoria:

   ```text
   sea-animals-data/
   ├── Clams/
   ├── Corals/
   └── ...
   ```

2. No diretório do projeto, crie um ambiente virtual e instale as dependências:

   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Treine e avalie. Ajuste os caminhos para sua instalação:

   ```bash
   python train.py --data /caminho/sea-animals-data --output outputs/run --epochs 15 --batch-size 32
   ```

4. Para classificar uma imagem com os pesos gerados:

   ```bash
   python predict.py /caminho/imagem.jpg --artifacts results/run-2026-12-18
   ```

O comando de predição usa a cabeça treinada, as classes registradas e os pesos públicos ImageNet da MobileNetV2. As porcentagens são saídas do modelo, sem garantia de calibração; não determinam risco de extinção.

## Arquivos e saídas

- [`train.py`](train.py): auditoria, separação, extração de características, treinamento e avaliação.
- [`predict.py`](predict.py): exemplo de inferência com a cabeça salva e as classes registradas.
- [`Projeto.ipynb`](Projeto.ipynb): interface para executar o novo pipeline em ambiente Jupyter/Colab.
- [`test_data.py`](test_data.py): testes de separação, duplicatas e rótulos conflitantes; execute `python -m unittest -v test_data`.
- [`archive/Projeto-original.ipynb`](archive/Projeto-original.ipynb): experimento anterior preservado para consulta histórica. Seus resultados não são válidos como avaliação independente.
- [`results/run-2026-12-18/`](results/run-2026-12-18/): resultados registrados e cabeça treinada para o experimento documentado.
- `outputs/run/`: artefatos locais, incluindo a cabeça treinada, classes, histórico, auditoria, manifesto de divisão, métricas, relatório por classe e matriz de confusão. A pasta é ignorada pelo Git para evitar versionar dados ou arquivos gerados acidentalmente.

## Limitações e próximos passos

Revisar rótulos e imagens, investigar quase duplicatas e separar por fonte, local ou indivíduo quando houver metadados; avaliar em um conjunto externo independente e analisar confusões por categoria; comparar uma linha de base e estudar calibração. Uma tarefa de conservação exigiria rótulos de ameaça confiáveis, documentados e atualizados, além de validação apropriada — eles não foram inferidos neste projeto.

## Equipe

Enrico do Nascimento Ferreira Galdino · Eduardo Ferreira Silva de Jesus · Leonardo Matheus Mariano Guedes da Silva · Luiz Felipe dos Santos Tragl · Pedro Henrique Chersoni Lins
