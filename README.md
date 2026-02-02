# GNN Portfolio Demo (Amazon Purchases → Customer–Category Graph)

This repo is built around the real Amazon purchase + survey dataset from `dataverse_files/`, and explores multiple modeling approaches (GNNs and sequence models) for customer→category prediction.

The main analysis lives in `notebooks/amazon_purchases.ipynb`. Core data prep helpers live in `src/`.
The Neo4j export uses the same helpers in `src/amazon_graph.py` for consistent graph construction.

## What this repo does
- Loads real Amazon purchase logs + survey demographics
- Builds a customer–category bipartite graph with edge features
- Trains multiple GNN variants (GraphSAGE, edge features, post-processing)
- Explores an LSTM baseline on purchase sequences
- Logs training metrics for comparison

## GNN Primer (Short)
Graph Neural Networks (GNNs) learn from entities and their relationships by passing messages over graph edges.  
In this project, customers and product categories are nodes, and purchases are edges with behavior features (count, recency, quantity, price).  
The model learns embeddings and interaction scores to support recommendation-style tasks (which categories a user is likely to interact with next).

Architectures explored in this repo:
- Simple GNN (node features)
- GraphSAGE-style variants with edge features
- Post-processing GNN variant (main script)
- LSTM baseline (non-graph comparator)

![Repository architecture flow](docs/repo_flow.png)

For a slightly deeper explanation, see `docs/gnn-primer.md`.

## Quickstart
1) Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Open the main notebook:

```bash
jupyter lab notebooks/amazon_purchases.ipynb
```

3) (Optional) Run the small synthetic demo:

```bash
python3 src/demos/gnn_demo.py --epochs 20
```

4) (Optional) Build graph frames from the real dataset:

```bash
python3 scripts/run_amazon_graph.py
```

5) (Optional) Train the main graph model on real data and export embeddings:

```bash
python3 scripts/run_amazon_gnn.py
```

This run reads settings from `config/run_amazon_gnn.ini`, performs a time-based train/validation split, and logs:
- validation loss
- precision / recall / accuracy / F1

To customize, edit:
```bash
config/run_amazon_gnn.ini
```

You can also run with a different config:
```bash
python3 scripts/run_amazon_gnn.py --config config/run_amazon_gnn.ini
```

6) (Optional) Train and export to Neo4j (uses env creds):

```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USER='neo4j'
export NEO4J_PASSWORD='your-password'
python3 scripts/run_amazon_gnn.py
```

The current main graph script uses the notebook's stronger post-processing GNN variant (the one aligned with `training_log_multi.csv`, which had higher peak validation F1 than `training_log_graph.csv`).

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
Use this project as a template for any customer-item or user-content interaction graph.

1) Prepare two files:
- `purchases.csv` with: user id, item/category id, timestamp, quantity, price
- `survey.csv` (optional metadata) with: user id + demographic/context features

2) Map your columns to the expected ones in `src/amazon_graph.py`:
- `Survey ResponseID` (user id)
- `Category` (target/item node id)
- `Order Date`
- `Quantity`
- `Purchase Price Per Unit`

3) Update paths in `config/run_amazon_gnn.ini`:
```bash
# [data]
# purchases_path = /path/to/purchases.csv
# surveys_path = /path/to/survey.csv
```

4) Run training:
```bash
python3 scripts/run_amazon_gnn.py
```

5) Optional: export to Neo4j using env credentials (and set `export_neo4j = true` in config):
```bash
export NEO4J_URI='bolt://localhost:7687'
export NEO4J_USER='neo4j'
export NEO4J_PASSWORD='your-password'
python3 scripts/run_amazon_gnn.py
```

If your schema is different, adjust `build_graph_frames()` in `src/amazon_graph.py` once, and both training + Neo4j export pipelines will use the same mapping.

## Visualization notes
- The notebook demonstrates PCA of the learned embeddings.
- For graph topology visualization, consider NetworkX + PyVis, Gephi, or Graphistry.
- You can export nodes/edges to Neo4j for interactive exploration (see below).

## Neo4j (optional)
If you have Neo4j running locally, you can load the **real** Amazon purchase graph and explore it visually in Neo4j Browser.

1) Install the Neo4j driver:
```bash
pip install -r requirements.txt
```

2) Load the graph (set your password first):
```bash
export NEO4J_PASSWORD='your-password'
python3 scripts/export_amazon_to_neo4j.py --clear
```

3) Open Neo4j Browser and run a quick query:
```bash
MATCH (c:Customer)-[r:PURCHASED]->(cat:Category)
RETURN c, r, cat
LIMIT 100;
```

### Export embeddings (optional)
If you export customer embeddings from the notebook to `outputs/customer_embeddings.csv`,
you can attach them to Neo4j nodes:

```bash
python3 scripts/export_amazon_to_neo4j.py --clear --embeddings-path outputs/customer_embeddings.csv
```

### Example queries
```bash
// Most active customers
MATCH (c:Customer)-[r:PURCHASED]->()
RETURN c.id, count(r) AS purchases
ORDER BY purchases DESC
LIMIT 10;

// Popular categories
MATCH ()-[r:PURCHASED]->(cat:Category)
RETURN cat.name, sum(r.purchase_count) AS total_purchases
ORDER BY total_purchases DESC
LIMIT 10;
```

Neo4j Browser URL (default):
```
http://localhost:7474
```
