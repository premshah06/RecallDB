import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description="AI Memory Store CLI")
    subparsers = parser.add_subparsers(dest="command")

    # Add command
    add_parser = subparsers.add_parser("add", help="Add a memory")
    add_parser.add_argument("content", help="The text to store")
    add_parser.add_argument("--meta", help="Metadata as JSON string")

    # Search command
    search_parser = subparsers.add_parser("search", help="Search memories")
    search_parser.add_argument("query", help="The search query")
    search_parser.add_argument("-k", type=int, default=5, help="Number of results")
    search_parser.add_argument(
        "--threshold", type=float, default=0.0, help="Minimum similarity threshold"
    )

    # Save/Load commands
    save_parser = subparsers.add_parser("save", help="Save store to disk")
    save_parser.add_argument("--path", default="store.ams", help="File path")

    load_parser = subparsers.add_parser("load", help="Load store from disk")
    load_parser.add_argument("--path", default="store.ams", help="File path")

    # Stats command
    subparsers.add_parser("stats", help="Get store stats")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    from .client import AIMemoryClient

    client = AIMemoryClient()

    if args.command == "add":
        meta = json.loads(args.meta) if args.meta else {}
        memory_id = client.remember(args.content, **meta)
        print(f"Added memory with ID: {memory_id}")

    elif args.command == "search":
        results = client.recall(args.query, k=args.k)
        if not results:
            print("No results found.")
        for r in results:
            print(f"  [{r['score']:.4f}] {r['id']}: {r['content']}")

    elif args.command == "save":
        client.save(args.path)
        print(f"Store saved to {args.path}")

    elif args.command == "load":
        client.load(args.path)
        print(f"Store loaded from {args.path}")

    elif args.command == "stats":
        stats = client.store.get_stats()
        print(f"Entries:    {stats.total_entries}")
        print(f"Dimension:  {stats.dimension}")
        print(f"Memory:     {stats.memory_usage_bytes / 1024:.1f} KB")


if __name__ == "__main__":
    main()
