import ast
from typing import Optional

import pandas as pd
from neo4j import GraphDatabase

from src.amazon_graph import build_graph_frames, load_amazon_data


def _chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def export_to_neo4j(
    uri: str,
    user: str,
    password: str,
    database: str,
    purchases_path: str,
    surveys_path: str,
    embeddings_path: Optional[str] = None,
    clear: bool = False,
    batch_size: int = 1000,
):
    purchases_df, surveys_df = load_amazon_data(purchases_path, surveys_path)
    frames = build_graph_frames(purchases_df, surveys_df)

    customers = frames.customers.fillna("")
    categories = frames.categories
    edges = frames.edges

    driver = GraphDatabase.driver(uri, auth=(user, password))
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
                "CREATE CONSTRAINT category_name IF NOT EXISTS "
                "FOR (c:Category) REQUIRE c.name IS UNIQUE"
            )
        )

        customer_rows = customers.to_dict(orient="records")
        for batch in _chunked(customer_rows, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MERGE (c:Customer {id: row['Survey ResponseID']}) "
                    "SET c += row",
                    rows=rows,
                )
            )

        category_rows = categories.to_dict(orient="records")
        for batch in _chunked(category_rows, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MERGE (c:Category {name: row.Category})",
                    rows=rows,
                )
            )

        edge_rows = edges.to_dict(orient="records")
        for batch in _chunked(edge_rows, batch_size):
            session.execute_write(
                lambda tx, rows=batch: tx.run(
                    "UNWIND $rows AS row "
                    "MATCH (c:Customer {id: row['Survey ResponseID']}) "
                    "MATCH (cat:Category {name: row.Category}) "
                    "MERGE (c)-[r:PURCHASED]->(cat) "
                    "SET r.purchase_count = row.purchase_count, "
                    "    r.total_quantity = row.total_quantity, "
                    "    r.avg_price_per_unit = row.avg_price_per_unit, "
                    "    r.first_purchase_days = row.first_purchase_days, "
                    "    r.last_purchase_days = row.last_purchase_days, "
                    "    r.avg_recency_days = row.avg_recency_days",
                    rows=rows,
                )
            )

        if embeddings_path:
            emb_df = pd.read_csv(embeddings_path)
            if "Survey ResponseID" not in emb_df.columns or "embedding" not in emb_df.columns:
                raise ValueError(
                    "Embeddings CSV must have 'Survey ResponseID' and 'embedding' columns."
                )
            emb_df = emb_df.fillna("")
            emb_df["embedding"] = emb_df["embedding"].apply(
                lambda v: ast.literal_eval(v) if isinstance(v, str) else v
            )
            emb_rows = emb_df[["Survey ResponseID", "embedding"]].to_dict(orient="records")
            for batch in _chunked(emb_rows, batch_size):
                session.execute_write(
                    lambda tx, rows=batch: tx.run(
                        "UNWIND $rows AS row "
                        "MATCH (c:Customer {id: row['Survey ResponseID']}) "
                        "SET c.embedding = row.embedding",
                        rows=rows,
                    )
                )

    driver.close()
    print(
        "Export complete: "
        f"{len(customer_rows)} customers, "
        f"{len(category_rows)} categories, "
        f"{len(edge_rows)} edges."
    )
