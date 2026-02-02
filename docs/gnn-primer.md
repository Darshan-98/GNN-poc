# GNN Primer For This Project

## What is a Graph Neural Network (GNN)?
A Graph Neural Network learns from connected entities (nodes) and their relationships (edges). Instead of treating each row independently, a GNN passes messages across neighbors so each node embedding captures local graph context.

![GNN aggregation and message passing overview](gnn-architectures.png)
*Sampling and aggregation intuition for graph neural nets.*

In this repo, the graph is bipartite:
- `Customer` nodes
- `Category` nodes
- `PURCHASED` edges with features like count, recency, quantity, and price stats

### Visual: Bipartite Purchase Graph
![Bipartite purchase graph example](bipartite_graph.png)
*Example customer-category bipartite graph used in this project.*

## What GNNs do here
The model learns embeddings that help score customer-category affinity (link prediction / next-interest style recommendation).

Typical outputs:
- Customer embeddings for personalization
- Category embeddings for similarity or retrieval
- Edge scores for ranking likely interactions

### Visual: Message Passing Intuition
![Message passing intuition](gnn-architectures.png)
*Neighborhood aggregation and message-passing intuition.*

## Common use cases
- Recommender systems (users-items, users-content)
- Fraud/risk detection (transaction/account networks)
- Social and knowledge graph tasks
- Supply chain / dependency graphs
- Biological and molecular graphs

## Architectures used in this repo
1) Simple GNN (node features only)
- Message passing between customer and category nodes
- Baseline graph model

2) GraphSAGE-style variants with edge features
- Uses edge attributes during aggregation
- Better captures interaction strength and recency patterns

3) Post-processing GNN variant (main script)
- Adds dropout/normalization/MLP blocks around message passing
- Chosen as main runnable graph pipeline due to stronger validation F1 in prior logs

4) LSTM baseline (non-graph)
- Sequence model over purchase histories + metadata
- Included for comparison against graph approaches

### Visual: Architecture Map In This Repo
![Repository architecture flow](repo_flow.png)
*End-to-end repository flow from data to models, metrics, and optional Neo4j export.*

## Why compare graph and sequence models?
- Sequence models capture order well
- Graph models capture multi-hop relational structure
- Comparing both gives clearer trade-offs for your product use case
