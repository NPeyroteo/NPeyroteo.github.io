# eqintel — Equity Intelligence Engine (Phase 1: data foundation)

Camada **complementar** ao que já existe em `~/jarvis` (Book, alpha-engine, CrisisRadar). Não substitui o Book:
o Book (ISIN, ponto-no-tempo, 10,8 M de factos XBRL, 2,6 M de preços, controlo de sobrevivência) é a fonte de dados;
este pacote acrescenta o que ainda não existe:

| Módulo | O quê |
|---|---|
| `sources.py` + `book_adapter.import_license_registry` | registo de fontes com licença (comercial / redistribuição); importa `licencas_fontes.csv` |
| `graph.py` + tabela `relationship` | grafo de relações (propriedade, fornecedor, cliente, JV…) — **sem `source_document` não há aresta**; confiança 0–1 |
| `quality.py` | OHLC, saltos, gaps, identidade contabilística A=L+E, cobertura, reconciliação entre fornecedores |
| `ingest/` | EDGAR companyfacts, FRED, preços (CSV) com registo de execução; úteis para o produto autónomo/cloud |
| `book_adapter.py` | lê o `armazem.db` do Book só-leitura (entidades, preços até 2023-12-31, registo de licenças) |
| `quant/scanner.py` | Estratégia A: gap, volume relativo, ATR, vol, aceleração, breakout, força relativa; deteta dislocações ≥7% com ≥3× volume e deixa as 5 perguntas de investigação como flags por preencher |
| `quant/backtest.py` | sinal em t negociado em t+1, custos + slippage, limite de liquidez, walk-forward com embargo, placebo de permutação, Sharpe/Sortino/Calmar/MDD/win rate/profit factor/turnover |
| `quant/scoring.py` | score M,F,C,S,R com reponderação dos componentes em falta e `coverage`; pesos calibrados só no treino |
| `quant/risk.py` | VaR/ES histórico, exposições, limites verificáveis |

Esquema (`schema.sql`) é portátil para PostgreSQL/Timescale; toda a linha tem `source_id`, `ingested_at` e, nos
fundamentais, `filed_at` (ponto-no-tempo).

```
pip install -e .[dev] && pytest
python -m eqintel.monitor --serve 8777 --loop 60 --repo ~/eqintel-work --book-db ~/jarvis/dados/book/armazem.db --results-dir ~/jarvis/dados/eqintel --log-dir ~/jarvis/jarvis-infra/logs   # painel em http://127.0.0.1:8777
EQINTEL_USER_AGENT='Empresa contacto@exemplo.pt' eqintel edgar 320193
eqintel licenses     # fontes ainda não liberadas para uso comercial
```

Limitações conhecidas: o contentor cloud não alcança sec.gov/fred (lista de hosts), por isso os adaptadores
estão testados só com fixtures; o adaptador de preços (Stooq) é protótipo com licença "verify".
