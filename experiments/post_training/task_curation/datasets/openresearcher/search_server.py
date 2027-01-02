# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer batches of retrieval requests from one open index.

The rollout's ``tool`` entry point opens the JVM and the index for the one call it serves, which is the
right trade for a single request and far too slow for an offline measurement job that runs thousands of
queries against an already downloaded copy. This entry point holds one searcher and one tokenizer open
and answers one JSON request per line:

    {"state": {…}, "queries": ["…", "…"]}
    {"state": {…}, "docid": "…"}

A query batch answers ``{"results": [[{"docid", "score", "snippet"}, …], …]}`` with one hit list per
query; a ``docid`` request answers ``{"document": {"docid", "text"} | null}``. It imports
``openresearcher.retrieval`` the way the image does, so a job puts this directory on ``PYTHONPATH``
and runs a runtime that provides Pyserini and the JVM:

    PYTHONPATH=.../datasets python -m openresearcher.search_server --root /tmp/openresearcher
"""

import argparse
import json
import sys
from pathlib import Path

from openresearcher.retrieval import STATE_NAME, document, open_index, open_tokenizer, search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    # The document count the index must report, when the caller has already checked its files.
    parser.add_argument("--documents", type=int)
    args = parser.parse_args()
    state = json.loads((args.root / STATE_NAME).read_text())
    index, tokenizer = open_index(args.root), open_tokenizer(args.root)
    if args.documents is not None and index.num_docs != args.documents:
        raise ValueError(f"Index contains {index.num_docs} documents; expected {args.documents}")
    try:
        for line in sys.stdin:
            request = json.loads(line)
            if request["state"] != state:
                raise ValueError("Requested retrieval state differs from the served index")
            if "docid" in request:
                answer = {"document": document(index, request["docid"])}
            else:
                answer = {
                    "results": [
                        search(index, tokenizer, query, state["top_k"], state["snippet_max_tokens"])
                        for query in request["queries"]
                    ]
                }
            sys.stdout.write(json.dumps(answer, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    finally:
        index.close()


if __name__ == "__main__":
    main()
