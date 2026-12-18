"""AI Recruitment Screening Assistant - main program.

Runs the automated screening workflow (src/pipeline.py) once:
    Gmail -> application emails -> CV files (PDF/DOCX) -> CV text
          -> link each CV to its job -> candidate information (local LLM)
          -> comparison with the job requirements (rules + embeddings)
          -> Must-Have filtering and ranking -> one report per job for HR

The reports are recommendations for HR to review. Nobody is rejected.

Run:
    python main.py                    collect new CVs from Gmail and screen
    python main.py --offline          screen the CVs already stored (no Gmail)
    python main.py --max-emails 20    read at most 20 new emails
    python main.py --details          also print the evidence per candidate
    python main.py --top 10           shortlist the best 10 qualified candidates
"""
import argparse
import logging

from src.config import MAX_EMAILS_PER_RUN, SHORTLIST_SIZE
from src.pipeline import format_run_summary, run_screening
from src.ranking import format_report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Screen job applications from Gmail.")
    parser.add_argument("--offline", action="store_true",
                        help="do not read Gmail; screen the CVs already stored")
    parser.add_argument("--max-emails", type=int, default=MAX_EMAILS_PER_RUN,
                        help=f"most new emails to read (default {MAX_EMAILS_PER_RUN})")
    parser.add_argument("--top", type=int, default=SHORTLIST_SIZE,
                        help=f"shortlist size (default {SHORTLIST_SIZE}, 0 = all qualified)")
    parser.add_argument("--details", action="store_true",
                        help="print the evidence of every candidate")
    return parser.parse_args(argv)


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    # Hide a harmless notice printed by Google's library.
    logging.getLogger("googleapiclient.discovery_cache").setLevel(logging.ERROR)
    # Hide the network and model-loading chatter of the AI libraries.
    for noisy in ("httpx", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv=None):
    args = parse_args(argv)
    setup_logging()
    summary, reports = run_screening(use_gmail=not args.offline,
                                     max_emails=args.max_emails, shortlist_size=args.top)
    for report in reports.values():
        print("\n" + format_report(report, details=args.details))
    print("\n" + format_run_summary(summary))
    print("\nFull reports with all evidence are in the files listed above.")


if __name__ == "__main__":
    main()
