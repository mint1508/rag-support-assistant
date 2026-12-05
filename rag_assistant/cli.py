import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .embeddings import build_embedder
from .index import build_index
from .upstream import UpstreamError


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="chunk, embed and index a folder of .md/.txt files")
    ingest.add_argument("source", type=Path)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings()

    if args.command == "ingest":
        embedder = build_embedder(settings)
        try:
            count = build_index(args.source, settings.index_dir, embedder,
                                settings.chunk_size, settings.chunk_overlap)
        except (UpstreamError, ValueError) as e:
            sys.exit(f"ingest failed: {e}")
        logging.info("indexed %d chunks from %s into %s", count, args.source, settings.index_dir)


if __name__ == "__main__":
    main()
