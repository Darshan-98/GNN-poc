import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_gnn as tfgnn


os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


def create_sample_transactions(
    num_customers=100,
    num_items=50,
    transactions_per_customer=3,
    seed=42,
):
    rng = np.random.default_rng(seed)
    sample_data = {
        "cust_id": np.repeat(
            np.arange(1, num_customers + 1), transactions_per_customer
        ),
        "timestamp": [
            datetime.now() - timedelta(days=int(rng.integers(0, 365)))
            for _ in range(num_customers * transactions_per_customer)
        ],
        "item_id": rng.integers(
            1, num_items + 1, num_customers * transactions_per_customer
        ),
        "price": rng.integers(10, 200, num_customers * transactions_per_customer),
        "quantity": rng.integers(1, 5, num_customers * transactions_per_customer),
    }
    return pd.DataFrame(sample_data)


def create_bipartite_graph_tensor(df):
    """Convert transaction dataframe to TensorFlow GNN GraphTensor."""
    unique_customers = df["cust_id"].unique()
    unique_items = df["item_id"].unique()

    num_customers = len(unique_customers)
    num_items = len(unique_items)

    customer_indices = df["cust_id"].values - 1
    item_indices = df["item_id"].values - 1

    edge_prices = df["price"].values.astype(np.float32)
    edge_quantities = df["quantity"].values.astype(np.float32)

    latest_date = df["timestamp"].max()
    edge_recency = np.array(
        [(latest_date - ts).days for ts in df["timestamp"]], dtype=np.float32
    )

    edge_prices = (edge_prices - edge_prices.mean()) / edge_prices.std()
    edge_quantities = (edge_quantities - edge_quantities.mean()) / edge_quantities.std()
    edge_recency = (edge_recency - edge_recency.mean()) / edge_recency.std()

    customer_features = np.random.normal(0, 1, (num_customers, 8)).astype(np.float32)
    item_features = np.random.normal(0, 1, (num_items, 8)).astype(np.float32)

    graph = tfgnn.GraphTensor.from_pieces(
        node_sets={
            "customer": tfgnn.NodeSet.from_fields(
                sizes=[num_customers],
                features={"feat": tf.constant(customer_features)},
            ),
            "item": tfgnn.NodeSet.from_fields(
                sizes=[num_items],
                features={"feat": tf.constant(item_features)},
            ),
        },
        edge_sets={
            "purchased": tfgnn.EdgeSet.from_fields(
                sizes=[len(df)],
                features={
                    "price": tf.constant(edge_prices),
                    "quantity": tf.constant(edge_quantities),
                    "recency": tf.constant(edge_recency),
                },
                adjacency=tfgnn.Adjacency.from_indices(
                    source=("customer", tf.constant(customer_indices, dtype=tf.int32)),
                    target=("item", tf.constant(item_indices, dtype=tf.int32)),
                ),
            )
        },
    )

    return graph, num_customers, num_items


def create_simple_gnn_model(graph_spec, embedding_dim=64):
    """Create a simple GNN model for customer embeddings."""
    input_graph = tf.keras.layers.Input(type_spec=graph_spec)

    def init_node_features(node_set, node_set_name):
        if node_set_name == "customer":
            return tf.keras.layers.Dense(embedding_dim, activation="relu")(
                node_set["feat"]
            )
        if node_set_name == "item":
            return tf.keras.layers.Dense(embedding_dim, activation="relu")(
                node_set["feat"]
            )
        return node_set

    graph = tfgnn.keras.layers.MapFeatures(node_sets_fn=init_node_features)(input_graph)

    for _ in range(2):
        graph = tfgnn.keras.layers.GraphUpdate(
            node_sets={
                "customer": tfgnn.keras.layers.NodeSetUpdate(
                    edge_set_inputs={
                        "purchased": tfgnn.keras.layers.SimpleConv(
                            tf.keras.layers.Dense(embedding_dim, activation="relu"),
                            receiver_tag=tfgnn.SOURCE,
                            reduce_type="mean",
                        )
                    },
                    next_state=tfgnn.keras.layers.NextStateFromConcat(
                        tf.keras.layers.Dense(embedding_dim, activation="relu")
                    ),
                ),
                "item": tfgnn.keras.layers.NodeSetUpdate(
                    edge_set_inputs={
                        "purchased": tfgnn.keras.layers.SimpleConv(
                            tf.keras.layers.Dense(embedding_dim, activation="relu"),
                            receiver_tag=tfgnn.TARGET,
                            reduce_type="mean",
                        )
                    },
                    next_state=tfgnn.keras.layers.NextStateFromConcat(
                        tf.keras.layers.Dense(embedding_dim, activation="relu")
                    ),
                ),
            }
        )(graph)

    customer_embeddings = tfgnn.keras.layers.Readout(node_set_name="customer")(graph)
    return tf.keras.Model(input_graph, customer_embeddings)


def create_training_data(graph_tensor, num_negative_samples=5):
    """Create self-supervised training data using link prediction."""
    edge_set = graph_tensor.edge_sets["purchased"]
    source_nodes = edge_set.adjacency.source
    target_nodes = edge_set.adjacency.target

    num_edges = tf.shape(source_nodes)[0]
    positive_labels = tf.ones(num_edges, dtype=tf.float32)

    num_customers = graph_tensor.node_sets["customer"].total_size
    num_items = graph_tensor.node_sets["item"].total_size

    negative_sources = tf.random.uniform(
        [num_edges * num_negative_samples], maxval=num_customers, dtype=tf.int32
    )
    negative_targets = tf.random.uniform(
        [num_edges * num_negative_samples], maxval=num_items, dtype=tf.int32
    )
    negative_labels = tf.zeros(num_edges * num_negative_samples, dtype=tf.float32)

    all_sources = tf.concat([source_nodes, negative_sources], axis=0)
    all_targets = tf.concat([target_nodes, negative_targets], axis=0)
    all_labels = tf.concat([positive_labels, negative_labels], axis=0)

    return all_sources, all_targets, all_labels


def train_step(model, graph, sources, targets, labels, optimizer):
    """Single training step for link prediction."""
    with tf.GradientTape() as tape:
        customer_embeddings = model(graph, training=True)
        source_embeds = tf.gather(customer_embeddings, sources)

        predictions = tf.keras.layers.Dense(1, activation="sigmoid")(source_embeds)
        predictions = tf.squeeze(predictions)

        loss = tf.keras.losses.binary_crossentropy(labels, predictions)
        loss = tf.reduce_mean(loss)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    return loss


def run_demo(epochs=20, embedding_dim=64, seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

    df = create_sample_transactions(seed=seed)
    graph_tensor, n_customers, n_items = create_bipartite_graph_tensor(df)

    model = create_simple_gnn_model(graph_tensor.spec, embedding_dim=embedding_dim)
    sources, targets, labels = create_training_data(graph_tensor)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    for epoch in range(epochs):
        loss = train_step(model, graph_tensor, sources, targets, labels, optimizer)
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    final_embeddings = model(graph_tensor, training=False)
    print(f"Graph: {n_customers} customers, {n_items} items")
    print(f"Final embedding shape: {final_embeddings.shape}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the GNN demo.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(epochs=args.epochs, embedding_dim=args.embedding_dim, seed=args.seed)
