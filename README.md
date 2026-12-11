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
├── requirements.txt                    # Dependências Python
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

## Referência do Dataset
Stephan Wiefling, Paul René Jørgensen, Sigurd Thunem, and Luigi Lo Iacono (2022). *Pump Up Password Security! Evaluating and Enhancing Risk-Based Authentication on a Real-World Large-Scale Online Service*. ACM Transactions on Privacy and Security. DOI: `10.1145/3546069`.
