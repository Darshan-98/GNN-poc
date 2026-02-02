import argparse
import configparser
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_gnn as tfgnn
from tensorflow.keras import layers

from src.amazon_graph import build_graph_frames, load_amazon_data
from src.neo4j_export import export_to_neo4j


os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


EDGE_FEATURE_COLS = [
    "purchase_count",
    "total_quantity",
    "avg_price_per_unit",
    "first_purchase_days",
    "last_purchase_days",
    "avg_recency_days",
]

CUSTOMER_FEATURE_COLS = [
    "age_group",
    "ethnicity_hispanic",
    "race",
    "education_level",
    "income_bracket",
    "gender",
    "state",
]


def _prepare_customer_features(customers_df, feature_cols, expected_columns=None):
    df = customers_df.copy()
    if "Survey ResponseID" not in df.columns:
        raise ValueError("customers_df must contain 'Survey ResponseID'.")

    for col in feature_cols:
        if col not in df.columns:
            df[col] = "Unknown"

    df[feature_cols] = df[feature_cols].fillna("Unknown")
    encoded = pd.get_dummies(df[feature_cols], dummy_na=False)

    if expected_columns is not None:
        encoded = encoded.reindex(columns=expected_columns, fill_value=0)

    encoded.index = df["Survey ResponseID"].tolist()
    return encoded


def _normalize_edge_features(edge_df, feature_cols):
    normalized = edge_df.copy()
    for col in feature_cols:
        values = normalized[col].astype(float).values
        if np.std(values) > 0:
            normalized[col] = (values - np.mean(values)) / np.std(values)
    return normalized


def _time_split_purchases(purchases_df, val_ratio):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")

    df = purchases_df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Order Date"]).sort_values("Order Date")

    if len(df) < 2:
        raise ValueError("Need at least 2 purchase rows to create train/val split.")

    split_idx = int(len(df) * (1 - val_ratio))
    split_idx = max(1, min(split_idx, len(df) - 1))
    cutoff_date = df.iloc[split_idx - 1]["Order Date"]

    train_df = df[df["Order Date"] <= cutoff_date].copy()
    val_df = df[df["Order Date"] > cutoff_date].copy()

    if train_df.empty or val_df.empty:
        raise ValueError("Train/val split produced an empty partition.")

    return train_df, val_df, cutoff_date


def build_graph_tensor(
    frames,
    seed=42,
    customer_ids=None,
    category_ids=None,
    customer_feature_columns=None,
    category_features=None,
):
    rng = np.random.default_rng(seed)

    customer_features = _prepare_customer_features(
        frames.customers,
        CUSTOMER_FEATURE_COLS,
        expected_columns=customer_feature_columns,
    )

    if customer_ids is None:
        customer_ids = customer_features.index.tolist()
    customer_features = customer_features.reindex(customer_ids, fill_value=0)

    if category_ids is None:
        category_ids = frames.categories["Category"].tolist()

    customer_id_map = {cid: i for i, cid in enumerate(customer_ids)}
    category_id_map = {cat: i for i, cat in enumerate(category_ids)}

    edge_df = frames.edges.copy()
    edge_df = edge_df.dropna(subset=["Survey ResponseID", "Category"])
    edge_df = edge_df[edge_df["Survey ResponseID"].isin(customer_id_map)]
    edge_df = edge_df[edge_df["Category"].isin(category_id_map)]

    if edge_df.empty:
        raise ValueError("No edges left after applying train mappings to this split.")

    edge_df = _normalize_edge_features(edge_df, EDGE_FEATURE_COLS)

    source_ids = edge_df["Survey ResponseID"].map(customer_id_map).astype(int).values
    target_ids = edge_df["Category"].map(category_id_map).astype(int).values

    customer_feat_array = customer_features.values.astype(np.float32)
    if category_features is None:
        category_features = rng.normal(0, 1, (len(category_ids), 8)).astype(np.float32)

    graph = tfgnn.GraphTensor.from_pieces(
        node_sets={
            "customer": tfgnn.NodeSet.from_fields(
                sizes=[len(customer_ids)],
                features={"feat": tf.constant(customer_feat_array)},
            ),
            "category": tfgnn.NodeSet.from_fields(
                sizes=[len(category_ids)],
                features={"feat": tf.constant(category_features)},
            ),
        },
        edge_sets={
            "purchased": tfgnn.EdgeSet.from_fields(
                sizes=[len(edge_df)],
                features={
                    name: tf.constant(edge_df[name].astype(np.float32).values)
                    for name in EDGE_FEATURE_COLS
                },
                adjacency=tfgnn.Adjacency.from_indices(
                    source=("customer", tf.constant(source_ids, dtype=tf.int32)),
                    target=("category", tf.constant(target_ids, dtype=tf.int32)),
                ),
            )
        },
    )

    return {
        "graph": graph,
        "customer_ids": customer_ids,
        "category_ids": category_ids,
        "customer_feature_columns": customer_features.columns.tolist(),
        "category_features": category_features,
    }


def create_best_graph_model(
    graph_spec,
    embedding_dim=64,
    num_layers=2,
    mlp_layers=1,
    dropout_rate=0.2,
    normalization="batch",
):
    input_graph = tf.keras.layers.Input(type_spec=graph_spec, name="graph")

    def init_node_features(node_set, node_set_name):
        del node_set_name
        x = node_set["feat"]
        x = layers.Dense(embedding_dim, activation="relu")(x)
        x = layers.Dropout(dropout_rate)(x)
        return x

    graph = tfgnn.keras.layers.MapFeatures(node_sets_fn=init_node_features)(input_graph)

    for _ in range(num_layers):
        graph = tfgnn.keras.layers.GraphUpdate(
            node_sets={
                "customer": tfgnn.keras.layers.NodeSetUpdate(
                    edge_set_inputs={
                        "purchased": tfgnn.keras.layers.SimpleConv(
                            message_fn=layers.Dense(embedding_dim, activation="relu"),
                            receiver_tag=tfgnn.SOURCE,
                            combine_type="sum",
                        )
                    },
                    next_state=tfgnn.keras.layers.NextStateFromConcat(
                        layers.Dense(embedding_dim, activation="relu")
                    ),
                ),
                "category": tfgnn.keras.layers.NodeSetUpdate(
                    edge_set_inputs={
                        "purchased": tfgnn.keras.layers.SimpleConv(
                            message_fn=layers.Dense(embedding_dim, activation="relu"),
                            receiver_tag=tfgnn.TARGET,
                            combine_type="sum",
                        )
                    },
                    next_state=tfgnn.keras.layers.NextStateFromConcat(
                        layers.Dense(embedding_dim, activation="relu")
                    ),
                ),
            }
        )(graph)

        def postprocess_hidden(node_set, node_set_name):
            del node_set_name
            h = node_set[tfgnn.HIDDEN_STATE]
            if normalization == "batch":
                h = layers.BatchNormalization()(h)
            elif normalization == "layer":
                h = layers.LayerNormalization()(h)
            for _ in range(mlp_layers):
                h = layers.Dense(embedding_dim, activation="relu")(h)
                h = layers.Dropout(dropout_rate)(h)
            return h

        graph = tfgnn.keras.layers.MapFeatures(node_sets_fn=postprocess_hidden)(graph)

    customer_embeddings = tfgnn.keras.layers.Readout(node_set_name="customer")(graph)
    category_embeddings = tfgnn.keras.layers.Readout(node_set_name="category")(graph)
    return tf.keras.Model(input_graph, [customer_embeddings, category_embeddings])


def create_training_data(graph_tensor, num_negative_samples=5):
    edge_set = graph_tensor.edge_sets["purchased"]
    source_nodes = edge_set.adjacency.source
    target_nodes = edge_set.adjacency.target

    num_edges = tf.shape(source_nodes)[0]
    positive_labels = tf.ones(num_edges, dtype=tf.float32)

    num_customers = graph_tensor.node_sets["customer"].total_size
    num_categories = graph_tensor.node_sets["category"].total_size

    negative_sources = tf.random.uniform(
        [num_edges * num_negative_samples], maxval=num_customers, dtype=tf.int32
    )
    negative_targets = tf.random.uniform(
        [num_edges * num_negative_samples], maxval=num_categories, dtype=tf.int32
    )
    negative_labels = tf.zeros(num_edges * num_negative_samples, dtype=tf.float32)

    all_sources = tf.concat([source_nodes, negative_sources], axis=0)
    all_targets = tf.concat([target_nodes, negative_targets], axis=0)
    all_labels = tf.concat([positive_labels, negative_labels], axis=0)

    return all_sources, all_targets, all_labels


def _compute_metrics(labels, logits):
    labels = tf.cast(labels, tf.float32)
    preds = tf.cast(logits > 0, tf.float32)

    tp = tf.reduce_sum(preds * labels)
    tn = tf.reduce_sum((1 - preds) * (1 - labels))
    fp = tf.reduce_sum(preds * (1 - labels))
    fn = tf.reduce_sum((1 - preds) * labels)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "precision": float(precision.numpy()),
        "recall": float(recall.numpy()),
        "accuracy": float(accuracy.numpy()),
        "f1": float(f1.numpy()),
    }


def train_step(model, graph, sources, targets, labels, optimizer, bce_loss):
    with tf.GradientTape() as tape:
        customer_emb, category_emb = model(graph, training=True)
        src_emb = tf.gather(customer_emb, sources)
        tgt_emb = tf.gather(category_emb, targets)
        logits = tf.reduce_sum(src_emb * tgt_emb, axis=1)
        loss = bce_loss(labels, logits)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


def eval_step(model, graph, sources, targets, labels, bce_loss):
    customer_emb, category_emb = model(graph, training=False)
    src_emb = tf.gather(customer_emb, sources)
    tgt_emb = tf.gather(category_emb, targets)
    logits = tf.reduce_sum(src_emb * tgt_emb, axis=1)
    loss = bce_loss(labels, logits)
    metrics = _compute_metrics(labels, logits)
    metrics["loss"] = float(loss.numpy())
    return metrics


def load_config(config_path):
    parser = configparser.ConfigParser()
    if not parser.read(config_path):
        raise FileNotFoundError(f"Could not read config file: {config_path}")

    return {
        "purchases_path": parser.get("data", "purchases_path"),
        "surveys_path": parser.get("data", "surveys_path"),
        "epochs": parser.getint("training", "epochs"),
        "embedding_dim": parser.getint("training", "embedding_dim"),
        "seed": parser.getint("training", "seed"),
        "val_ratio": parser.getfloat("training", "val_ratio"),
        "num_negative_samples": parser.getint("training", "num_negative_samples"),
        "log_path": parser.get("output", "log_path"),
        "output_embeddings_path": parser.get("output", "embeddings_path"),
        "export_neo4j": parser.getboolean("neo4j", "export_neo4j"),
        "clear_before_export": parser.getboolean("neo4j", "clear_before_export"),
    }


def run(config):
    np.random.seed(config["seed"])
    tf.random.set_seed(config["seed"])

    purchases_df, surveys_df = load_amazon_data(
        config["purchases_path"], config["surveys_path"]
    )
    train_purchases, val_purchases, cutoff_date = _time_split_purchases(
        purchases_df, config["val_ratio"]
    )

    train_frames = build_graph_frames(train_purchases, surveys_df)
    train_bundle = build_graph_tensor(train_frames, seed=config["seed"])

    val_frames = build_graph_frames(val_purchases, surveys_df)
    val_bundle = build_graph_tensor(
        val_frames,
        seed=config["seed"],
        customer_ids=train_bundle["customer_ids"],
        category_ids=train_bundle["category_ids"],
        customer_feature_columns=train_bundle["customer_feature_columns"],
        category_features=train_bundle["category_features"],
    )

    train_graph = train_bundle["graph"]
    val_graph = val_bundle["graph"]

    model = create_best_graph_model(
        train_graph.spec,
        embedding_dim=config["embedding_dim"],
    )
    train_sources, train_targets, train_labels = create_training_data(
        train_graph,
        num_negative_samples=config["num_negative_samples"],
    )
    val_sources, val_targets, val_labels = create_training_data(
        val_graph,
        num_negative_samples=config["num_negative_samples"],
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    bce_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    best_f1 = -1.0
    best_epoch = -1
    best_weights = None
    history = []

    print(
        f"Train/val split cutoff: {cutoff_date.date()} | "
        f"Train rows: {len(train_purchases)} | Val rows: {len(val_purchases)}"
    )

    for epoch in range(config["epochs"]):
        train_loss = train_step(
            model,
            train_graph,
            train_sources,
            train_targets,
            train_labels,
            optimizer,
            bce_loss,
        )
        val_metrics = eval_step(
            model,
            val_graph,
            val_sources,
            val_targets,
            val_labels,
            bce_loss,
        )

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss.numpy()),
            "val_loss": val_metrics["loss"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
        }
        history.append(row)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_weights = model.get_weights()

        if epoch % 10 == 0 or epoch == config["epochs"] - 1:
            print(
                f"Epoch {epoch:03d} | TrainLoss {row['train_loss']:.4f} | "
                f"ValLoss {row['val_loss']:.4f} | ValF1 {row['val_f1']:.4f}"
            )

    if best_weights is not None:
        model.set_weights(best_weights)

    log_file = Path(config["log_path"])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(log_file, index=False)
    print(f"Saved training log to {log_file} (best epoch: {best_epoch}, best ValF1: {best_f1:.4f})")

    customer_embeddings, _ = model(train_graph, training=False)
    embeddings = customer_embeddings.numpy()

    output_path = Path(config["output_embeddings_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    emb_df = pd.DataFrame(
        {
            "Survey ResponseID": train_bundle["customer_ids"],
            "embedding": embeddings.tolist(),
        }
    )
    emb_df.to_csv(output_path, index=False)
    print(f"Saved embeddings to {output_path}")

    if config["export_neo4j"]:
        password = os.getenv("NEO4J_PASSWORD", "")
        if not password:
            raise SystemExit("Missing NEO4J_PASSWORD env var for Neo4j export.")
        export_to_neo4j(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            user=os.getenv("NEO4J_USER", "neo4j"),
            password=password,
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
            purchases_path=config["purchases_path"],
            surveys_path=config["surveys_path"],
            embeddings_path=str(output_path),
            clear=config["clear_before_export"],
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Amazon GNN pipeline from a config file."
    )
    parser.add_argument(
        "--config",
        default="config/run_amazon_gnn.ini",
        help="Path to INI config file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(load_config(args.config))
