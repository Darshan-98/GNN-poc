import argparse
import os

from src.neo4j_export import export_to_neo4j


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export Amazon purchase graph to Neo4j."
    )
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument(
        "--purchases-path",
        default="data/raw/dataverse_files/amazon-purchases-sample.csv",
    )
    parser.add_argument(
        "--surveys-path",
        default="data/raw/dataverse_files/survey.csv",
    )
    parser.add_argument(
        "--embeddings-path",
        default=None,
        help="CSV with columns: Survey ResponseID, embedding",
    )
    parser.add_argument("--clear", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.password:
        raise SystemExit(
            "Missing password. Set NEO4J_PASSWORD env var or pass --password."
        )
    export_to_neo4j(
        uri=args.uri,
        user=args.user,
        password=args.password,
        database=args.database,
        purchases_path=args.purchases_path,
        surveys_path=args.surveys_path,
        embeddings_path=args.embeddings_path,
        clear=args.clear,
        batch_size=args.batch_size,
    )
