"""Run every Part 3 step in order and rebuild all outputs from the Part 2 feature table.

Usage (from the repository root, after `python part2_python/pipeline.py`):
    python part3_machine_learning/run_all.py            # about 2-3 minutes on a laptop CPU
    python part3_machine_learning/run_all.py --fresh    # also wipe the MLflow store and part3.log first

Each step is also runnable on its own (see README.md). Logs go to the console and
part3_machine_learning/part3.log.
"""
import argparse
import logging
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for sub in ("src", "recommendation_system", "monitoring", "deployment"):
    sys.path.insert(0, str(HERE / sub))

import common  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> int:
    p = argparse.ArgumentParser(description="Run all Part 3 steps")
    p.add_argument("--fresh", action="store_true", help="delete the MLflow store and part3.log first")
    args = p.parse_args()
    if args.fresh:
        shutil.rmtree(common.MLFLOW_DIR / "artifacts", ignore_errors=True)
        (common.MLFLOW_DIR / "mlflow.db").unlink(missing_ok=True)
        common.LOG_FILE.unlink(missing_ok=True)
    common.MLFLOW_DIR.mkdir(exist_ok=True)

    import deep_learning
    import fairness
    import monitor
    import recommender
    import train_supervised
    import unsupervised

    steps = [("Task 1 supervised models", train_supervised.main, []),
             ("Task 2 unsupervised learning", unsupervised.main, []),
             ("Task 3 LSTM + SHAP", deep_learning.main, []),
             ("Task 5 recommendation scenarios", recommender.main, ["--scenarios"]),
             ("Task 6 monitoring", monitor.main, []),
             ("Task 7 error distribution", fairness.main, [])]
    for name, fn, argv in steps:
        code = fn(argv)          # each step configures the shared console + file handlers
        if code != 0:
            logger.error("Stopped: %s exited with code %d", name, code)
            return code
        logger.info("Step complete: %s", name)
    logger.info("All Part 3 steps completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
