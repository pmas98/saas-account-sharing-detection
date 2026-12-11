# Detecção Não Supervisionada de Compartilhamento de Contas e Multi-Contas em SaaS

Modelo de **Aprendizado de Máquina Não Supervisionado** baseado na base pública [**RBA Dataset (`das-group/rba-dataset`)**](https://github.com/das-group/rba-dataset) para detectar **conexões duplicatas**, **compartilhamento de senhas (*Account Sharing*)** e **uso de múltiplas contas (*Multi-Accounting*)** em plataformas SaaS — inspirado na estratégia adotada pela **Netflix** (*Paid Sharing / Household Fingerprinting*).

## Estratégia ("Caminho da Netflix")

Bloquear acessos apenas por **endereço IP** gera altos índices de falsos positivos (redes móveis 4G/5G com CGNAT, IPs dinâmicos, viagens, Wi-Fi corporativo) e falsos negativos (múltiplas contas no mesmo IP residencial ou uso de VPN).

A solução modela o **contexto completo** de cada sessão, combinando:
- **Rede & Geolocalização:** IP, sub-rede `/24`, ASN (provedor), País, Região, Cidade e Latência de Rede (**RTT**).
- **Device Fingerprint:** Tipo de dispositivo, Sistema Operacional (nome/versão), Navegador (nome/versão) e User-Agent.
- **Comportamento Temporal:** Entropia de contextos, proporção de uso no **Contexto Principal ("Residência")**, sessões concorrentes / trocas rápidas de contexto (< 60 min) e dispersão horária.

### Duas Dimensões Modeladas
1. **Account Sharing (1 Conta → Múltiplos Contextos):** Uma mesma conta (`User ID`) sendo utilizada de forma recorrente ou simultânea em múltiplas "residências"/dispositivos distintos.
2. **Multi-Accounting (1 Contexto → Múltiplas Contas):** Um mesmo contexto completo (`device_fingerprint + rede`) autenticando em múltiplos `User ID`s distintos (ex.: abuso de *free-tier* ou contorno de limite de assentos).

### Modelos Não Supervisionados Utilizados
- **K-Means** (segmentação comportamental com seleção de *k* via Elbow e Silhouette Score)
- **Isolation Forest** (detecção de anomalias de alto risco)
- **DBSCAN** (agrupamento baseado em densidade para detecção natural de outliers)
- **PCA** (redução de dimensionalidade para visualização e interpretabilidade)
- **Consenso / Risk Score (0–100)** mapeado em **3 ações de produto estilo Netflix**:
  - **Verde (Normal):** Acesso contínuo.
  - **Amarelo (Suspeito / Viagem):** *Step-up MFA* / código temporário de viagem.
  - **Vermelho (Compartilhamento / Multi-Conta):** Restrição de sessão concorrente / oferta de *Assento Extra* (*Extra Member*).

## Estrutura do Repositório

```text
.
├── Trab_Aprendizado_de_Maquina.ipynb   # Notebook completo (com gráficos e outputs executados)
├── account_sharing/                   # Engenharia de atributos, modelos e CLI reutilizáveis
├── tests/                             # Testes com logs sintéticos, sem download do dataset
├── requirements.txt                    # Dependências Python
├── requirements-dev.txt                # Dependências para testes
├── .github/workflows/tests.yml          # Verificação automática no GitHub
├── .gitignore
└── README.md
```

## Como Executar

### Google Colab (Recomendado)
Abra `Trab_Aprendizado_de_Maquina.ipynb` diretamente no Google Colab. O notebook faz *streaming* eficiente de uma amostra real diretamente do release oficial `v1.0.0` do `das-group/rba-dataset` via HTTP Range Request (sem precisar baixar 1,1 GB ou extrair 9 GB em disco), ou lê automaticamente `rba-dataset.csv` / `rba-dataset.zip` caso já estejam no diretório local.

### Localmente
```bash
pip install -r requirements.txt
jupyter notebook Trab_Aprendizado_de_Maquina.ipynb
```

### Modelo Python e linha de comando

O pacote `account_sharing` implementa as duas visões do notebook sem depender do
Jupyter. Execute os comandos na raiz do repositório, com Python 3.10 ou superior:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Treinar com uma janela histórica e salvar modelos, escalas e limiares.
python -m account_sharing train \
  --input rba-dataset.csv --rows 200000 \
  --model artifacts/detector.joblib --output-dir outputs/train

# Avaliar outra janela completa usando o modelo salvo, sem retreinamento.
python -m account_sharing predict \
  --input novos-logins.csv \
  --model artifacts/detector.joblib --output-dir outputs/predict
```

Também é possível ler um ZIP contendo um único CSV. A CLI usa arquivos locais;
o carregador por HTTP permanece disponível no notebook. `--rows` limita os
eventos lidos antes dos filtros, portanto pode reduzir o histórico de cada entidade.

Cada execução gera `accounts.csv`, `contexts.csv` e `report.json`. Os CSVs incluem
atributos, scores de 0 a 100, projeções PCA e recomendações. As contas recebem
`risk_tier` (`low`, `medium`, `high`), `recommended_action` e `reasons`;
contextos recebem `multi_account_suspect` e uma recomendação de revisão.
O relatório registra contagens, Silhouette (quando calculável), quantidade de
clusters e limiares aprendidos no treinamento.

```python
import pandas as pd
from account_sharing import AccountSharingDetector

historico = pd.read_csv("rba-dataset.csv", nrows=200_000, dtype={"User ID": "string"})
detector = AccountSharingDetector(random_state=42)
resultado = detector.fit_predict(historico)
print(resultado.accounts[["sharing_risk_score", "risk_tier", "reasons"]].head())
detector.save("detector.joblib")

novos_logs = pd.read_csv("novos-logins.csv", dtype={"User ID": "string"})
resultado_novo = AccountSharingDetector.load("detector.joblib").predict(novos_logs)
```

**Contrato dos dados:** são obrigatórias as colunas `User ID`, `Login Timestamp`,
`Login Successful`, `IP Address`, `ASN`, `Country`, `Region`, `City`, `Device Type`,
`OS Name and Version` e `Browser Name and Version`.
`Round-Trip Time [ms]` é opcional; sua dispersão é zero quando não há medições
suficientes. `Is Attack IP` e `Is Account Takeover` são ignoradas pelo pacote.
Somente logins bem-sucedidos entram na análise. Datas inválidas e IDs ausentes
são descartados; datas sem fuso são interpretadas em UTC. IPv4 usa sub-rede `/24`
e IPv6 usa `/64`. Cada entidade precisa de pelo menos dois logins bem-sucedidos;
o treinamento exige pelo menos duas contas e dois contextos elegíveis. A avaliação
aceita tabelas vazias ou entidades sem histórico suficiente e retorna tabelas vazias
para as respectivas visões.

**Detalhes do modelo:** RobustScaler, Isolation Forest, K-Means e escalas dos
scores são ajustados no treino. K-Means usa até três clusters (reduzidos quando
faltam perfis distintos), ordenados pelos sinais comportamentais; PCA adapta a
dimensionalidade a bases pequenas. Os limiares de conta são os percentis 85 e 95
do treino e exigem diversidade de contextos, com diversidade de dispositivo ou
ASN adicional para alto risco. Multi-accounting exige pelo menos dois usuários
no contexto e score >=55. Para novos dados, o sinal DBSCAN considera a distância
aos pontos centrais do treino (`eps=0.85`, `min_samples=20`), sem reagrupar o lote.
Se não houver pontos centrais, todos os perfis recebem esse sinal de outlier.

**Limites de interpretação:** o score é um indicador relativo de anomalia,
sem calibração como probabilidade de abuso. As assinaturas usam tipo de dispositivo,
SO e navegador; não identificam uma pessoa ou um dispositivo físico de forma única.
Trocas rápidas são proxies de comportamento, pois o dataset não informa fim de
sessão. Redes corporativas, NAT e viagens ainda podem gerar alertas. As recomendações
são saídas para revisão; o código não executa bloqueios. A validação automatizada
usa dados sintéticos e não demonstra precisão na identificação de compartilhamento
real. Cada chamada usa somente a janela fornecida, sem acumular histórico entre
chamadas; mantenha janelas comparáveis às do treino. Carregue apenas artefatos
`joblib` confiáveis e com as mesmas versões das dependências usadas ao salvar.

### Testes

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Referência do Dataset
Stephan Wiefling, Paul René Jørgensen, Sigurd Thunem, and Luigi Lo Iacono (2022). *Pump Up Password Security! Evaluating and Enhancing Risk-Based Authentication on a Real-World Large-Scale Online Service*. ACM Transactions on Privacy and Security. DOI: `10.1145/3546069`.
