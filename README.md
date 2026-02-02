# GNN Portfolio Demo (Amazon Purchases → Customer–Category Graph)

Portfolio project for customer→category prediction using graph + sequence models on Amazon purchase data.

Main notebook: `notebooks/amazon_purchases.ipynb`  
Main runnable pipeline: `scripts/run_amazon_gnn.py` (config-driven)

## What this repo does
- Builds a customer–category bipartite graph from purchases + survey metadata
- Trains graph models (including post-processing variant) and LSTM baseline
- Logs validation metrics and exports customer embeddings
- Optionally pushes graph + embeddings to Neo4j for visualization

## GNN Primer (Short)
Graph Neural Networks (GNNs) learn from entities and their relationships by passing messages over graph edges.  
In this project, customers and product categories are nodes, and purchases are edges with behavior features (count, recency, quantity, price).  
The model learns embeddings and interaction scores to support recommendation-style tasks (which categories a user is likely to interact with next).

Architectures explored in this repo:
- Simple GNN (node features)
- GraphSAGE-style variants with edge features
- Post-processing GNN variant (main script)
- LSTM baseline (non-graph comparator)

For a slightly deeper explanation, see `docs/gnn-primer.md`.

## Quickstart
1) Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Open the main notebook:

```bash
jupyter lab notebooks/amazon_purchases.ipynb
```

3) Run training (uses config):

```bash
python3 scripts/run_amazon_gnn.py
```

4) Optional Neo4j export:

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USER='neo4j'
export NEO4J_PASSWORD='your-password'
# set export_neo4j = true in config/run_amazon_gnn.ini
python3 scripts/run_amazon_gnn.py
```

Config file: `config/run_amazon_gnn.ini`

## Project structure
```
.
├── notebooks/                 # Main analysis (amazon_purchases.ipynb)
├── src/                       # Reusable demo code
├── config/                    # Run configs (edit these before training)
├── data/                      # Raw/external datasets (ignored by git)
├── logs/                      # Training logs (ignored by git)
├── outputs/                   # Generated artifacts (ignored by git)
├── requirements.txt
└── README.md
```

## Data notes
This repo tracks a smaller sample dataset for portability:
- `data/raw/dataverse_files/amazon-purchases-sample.csv` (~20% sample)
- `data/raw/dataverse_files/survey.csv`

The full `amazon-purchases.csv` is intentionally ignored (too large for GitHub).

## Reuse For Your Dataset
1) Update data paths in `config/run_amazon_gnn.ini`.
2) Ensure required columns map to: `Survey ResponseID`, `Category`, `Order Date`, `Quantity`, `Purchase Price Per Unit`.
3) Run `python3 scripts/run_amazon_gnn.py`.
4) If needed, adapt mapping once in `src/amazon_graph.py`.
