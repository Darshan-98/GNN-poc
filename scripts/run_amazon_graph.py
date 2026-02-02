import argparse

from src.amazon_graph import build_graph_frames, load_amazon_data


def main(purchases_path, surveys_path):
    purchases_df, surveys_df = load_amazon_data(purchases_path, surveys_path)
    frames = build_graph_frames(purchases_df, surveys_df)
    print("Customers:", frames.customers.shape)
    print("Categories:", frames.categories.shape)
    print("Edges:", frames.edges.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build graph frames from the Amazon dataset."
    )
    parser.add_argument(
        "--purchases-path",
        default="data/raw/dataverse_files/amazon-purchases-sample.csv",
    )
    parser.add_argument(
        "--surveys-path",
        default="data/raw/dataverse_files/survey.csv",
    )
    args = parser.parse_args()
    main(args.purchases_path, args.surveys_path)
