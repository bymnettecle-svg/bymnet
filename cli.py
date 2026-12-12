"""Usage: python cli.py AAPL MSFT NVDA [--no-brief]"""
import sys

from dotenv import load_dotenv

from cycle.classifier import classify
from cycle.data import load_prices

load_dotenv()


def main(argv: list[str]) -> None:
    brief = "--no-brief" not in argv
    tickers = [a.upper() for a in argv if not a.startswith("--")]
    if not tickers:
        sys.exit(__doc__)
    for t in tickers:
        try:
            res = classify(load_prices(t))
        except Exception as e:  # keep going on bad tickers
            print(f"\n{t}: error: {e}")
            continue
        print(f"\n=== {t}: {res.phase} (match {res.score:.0%}) ===")
        print("  scores:", {k: f"{v:.0%}" for k, v in res.scores.items()})
        for n in res.notes:
            print("  note:", n)
        if brief:
            from cycle.brief import fetch_context, write_brief

            src = fetch_context(t)
            print("\n" + write_brief(t, res, src))
            print("\nSources:")
            for s in src:
                print(f"  [{s['n']}] {s['title']} - {s['url']}")
    print("\nDescriptive only. Not investment advice or a forecast.")


if __name__ == "__main__":
    main(sys.argv[1:])
