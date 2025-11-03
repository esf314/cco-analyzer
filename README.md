
# CCO Analyzer — MVP (neutral)

Analisador de padrões numéricos com **Círculo de 8 clusters** (0–36), **Elemento Focal + 4 orbitais de cada lado**,
e leitura em **dois níveis** (Confiança Primária e Confirmação Secundária).

## Executar localmente

1) Instale as dependências:
```
pip install -r requirements.txt
```

2) Rode o app:
```
streamlit run app.py
```

3) Abra o link local (geralmente http://localhost:8501).

## Uso
- Cole **20–50** valores (0–36) e clique **Carregar base**.
- Depois, insira novos valores **um a um** e clique **Adicionar valor**.
- Painel mostra:
  - **Elemento Focal** e **Orbitais (±4)**;
  - **NÍVEL 1** — Confiança (%) + Status (*FRACO/REGULAR/BOM/FORTE*);
  - **NÍVEL 2** — Confirmação ✅/❌ + % (compara o novo valor com o focal anterior).
