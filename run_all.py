"""Run the feature build, the column test, the grouping, and the profiles.

The number of groups is a decision. After the silhouette search exists, write
outputs/tables/k_decision.json, for example {"k": 4, "reason": "..."}.
Until that file exists, this script stops once the search has been written.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cluster import main as cluster_main
from src.config import TAB
from src.build_features import build
from src.profile import main as profile_main
from src.select_columns import main as select_main


def main() -> None:
    build()
    select_main()
    if not (TAB / "k_decision.json").exists():
        cluster_main(search_only=True)
        print(
            "\nThe silhouette search is in outputs/tables/k_search.csv.\n"
            "Write outputs/tables/k_decision.json with the chosen k, then run this again."
        )
        return
    cluster_main(search_only=False)
    profile_main()
    html = ROOT / "src" / "write_html.py"
    if html.exists():
        from src.write_html import main as write_html

        write_html()


if __name__ == "__main__":
    main()
