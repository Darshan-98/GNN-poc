# GNN Primer For This Project

## What is a Graph Neural Network (GNN)?
A Graph Neural Network learns from connected entities (nodes) and their relationships (edges). Instead of treating each row independently, a GNN passes messages across neighbors so each node embedding captures local graph context.

![GNN aggregation and message passing overview](gnn-architectures.png)
*Figure: neighborhood sampling and aggregation intuition for graph neural networks.*

In this repo, the graph is bipartite:
- `Customer` nodes
- `Category` nodes
- `PURCHASED` edges with features like count, recency, quantity, and price stats

### Visual: Bipartite Purchase Graph
![Bipartite purchase graph example](bipartite_graph.png)
*Figure: example customer-category bipartite graph used in this project.*

```mermaid
graph LR
  subgraph Customers
    C1[Customer A]
    C2[Customer B]
    C3[Customer C]
  end
  subgraph Categories
    K1[Headphones]
    K2[Flash Memory]
    K3[Books]
  end

  C1 -- PURCHASED --> K1
  C1 -- PURCHASED --> K2
  C2 -- PURCHASED --> K2
  C2 -- PURCHASED --> K3
  C3 -- PURCHASED --> K1
```

## What GNNs do here
The model learns embeddings that help score customer-category affinity (link prediction / next-interest style recommendation).

Typical outputs:
- Customer embeddings for personalization
- Category embeddings for similarity or retrieval
- Edge scores for ranking likely interactions

### Visual: Message Passing Intuition
```mermaid
flowchart LR
  N1[Customer Node Features] --> MP1[Aggregate Neighbor Messages]
  N2[Category Node Features] --> MP1
  E[Edge Features: count, recency, quantity, price] --> MP1
  MP1 --> U[Node Embedding Update]
  U --> S[Link Score: customer-category affinity]
```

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
```mermaid
flowchart TD
  A[Amazon Purchases + Survey Data] --> B[Graph Construction]
  B --> C1[Simple GNN]
  B --> C2[GraphSAGE + Edge Features]
  B --> C3[Post-processing GNN (Main Script)]
  A --> D[LSTM Baseline]
  C1 --> E[Metrics + Embeddings]
  C2 --> E
  C3 --> E
  D --> E
  E --> F[Optional Neo4j Export]
```

## Why compare graph and sequence models?
- Sequence models capture order well
- Graph models capture multi-hop relational structure
- Comparing both gives clearer trade-offs for your product use case
