import argparse
import os
from datetime import datetime

import numpy as np
from neo4j import GraphDatabase

from src.gnn_demo import (
    create_bipartite_graph_tensor,
    create_sample_transactions,
    create_simple_gnn_model,
    create_training_data,
    train_step,
)


def _chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _iso(ts):
    if isinstance(ts, str):
        return ts
    return ts.isoformat()


def load_graph(
    uri,
    user,
    password,
    database,
    epochs=5,
    embedding_dim=64,
    seed=42,
    include_embeddings=False,
    clear=False,
    batch_size=1000,
):
    driver = GraphDatabase.driver(uri, auth=(user, password))
    np.random.seed(seed)

    df = create_sample_transactions(seed=seed)
    graph_tensor, num_customers, num_items = create_bipartite_graph_tensor(df)

    customer_embeddings = None
    if include_embeddings:
        model = create_simple_gnn_model(graph_tensor.spec, embedding_dim=embedding_dim)
        sources, targets, labels = create_training_data(graph_tensor)
        optimizer = None
        for epoch in range(epochs):
            if optimizer is None:
                import tensorflow as tf

                optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
            loss = train_step(model, graph_tensor, sources, targets, labels, optimizer)
            if epoch % 5 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
        customer_embeddings = model(graph_tensor, training=False).numpy()

    customers = [{"id": int(i + 1)} for i in range(num_customers)]
    items = [{"id": int(i + 1)} for i in range(num_items)]

    edges = []
    for row in df.itertuples(index=False):
        edges.append(
            {
                "cust_id": int(row.cust_id),
                "item_id": int(row.item_id),
                "price": float(row.price),
                "quantity": int(row.quantity),
                "timestamp": _iso(row.timestamp),
            }
        )

    with driver.session(database=database) as session:
        if clear:
            session.execute_write(lambda tx: tx.run("MATCH (n) DETACH DELETE n"))

        session.execute_write(
            lambda tx: tx.run(
                "CREATE CONSTRAINT customer_id IF NOT EXISTS "
                "FOR (c:Customer) REQUIRE c.id IS UNIQUE"
            )
        )
        session.execute_write(
            lambda tx: tx.run(
                "CREATE CONSTRAINT item_id IF NOT EXISTS "
                "FOR (i:Item) REQUIRE i.id IS UNIQUE"
            )
        )

        for batch in _chunked(customers, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MERGE (c:Customer {id: row.id})",
                    rows=rows,
                )
            )

        for batch in _chunked(items, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MERGE (i:Item {id: row.id})",
                    rows=rows,
                )
            )

        for batch in _chunked(edges, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MATCH (c:Customer {id: row.cust_id}) "
                    "MATCH (i:Item {id: row.item_id}) "
                    "MERGE (c)-[r:PURCHASED]->(i) "
                    "SET r.price = row.price, "
                    "    r.quantity = row.quantity, "
                    "    r.timestamp = row.timestamp",
                    rows=rows,
                )
            )

        if customer_embeddings is not None:
            embedding_rows = [
                {"id": int(i + 1), "embedding": emb.tolist()}
                for i, emb in enumerate(customer_embeddings)
            ]
            for batch in _chunked(embedding_rows, batch_size):
                session.execute_write(
                    lambda tx, rows=batch: tx.run(
                        "UNWIND $rows AS row "
                        "MATCH (c:Customer {id: row.id}) "
                        "SET c.embedding = row.embedding",
                        rows=rows,
                    )
                )

    driver.close()
    print(
        f"Loaded {num_customers} customers, {num_items} items, "
        f"{len(edges)} edges into Neo4j."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load the demo graph into a local Neo4j instance."
    )
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-embeddings", action="store_true")
    parser.add_argument("--clear", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.password:
        raise SystemExit(
            "Missing password. Set NEO4J_PASSWORD env var or pass --password."
        )
    load_graph(
        uri=args.uri,
        user=args.user,
        password=args.password,
        database=args.database,
        epochs=args.epochs,
        embedding_dim=args.embedding_dim,
        seed=args.seed,
        include_embeddings=args.include_embeddings,
        clear=args.clear,
        batch_size=args.batch_size,
    )
