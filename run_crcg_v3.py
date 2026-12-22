"""Run the CRCG-Net v3 notebook from the command line (no browser needed).

Examples (from the folder that contains this file):
    python run_crcg_v3.py --profile smoke
    python run_crcg_v3.py --profile quick
    python run_crcg_v3.py --profile paper  --universe D1
    python run_crcg_v3.py --profile confirm --universe D2

Progress is written live to  crcg_v3_<profile>_<universe>/logs/run.log
The executed notebook (with all printed tables and figures) is saved as executed_<profile>_<universe>.ipynb
"""
import argparse
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Run CRCG-Net v3")
    ap.add_argument("--profile", default="smoke", choices=["smoke", "quick", "paper", "confirm"])
    ap.add_argument("--universe", default="D1", choices=["D1", "D2"])
    ap.add_argument("--end-date", default=None, help="freeze the sample end, e.g. 2026-11-27")
    a = ap.parse_args()
    if a.profile == "confirm" and a.universe != "D2":
        print("Note: the 'confirm' profile is designed for --universe D2.")

    os.environ["CRCG_PROFILE"] = a.profile
    os.environ["CRCG_UNIVERSE"] = a.universe
    if a.end_date:
        os.environ["CRCG_END_DATE"] = a.end_date

    if sys.platform.startswith("win"):
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    import nbformat
    from nbclient import NotebookClient

    here = Path(__file__).resolve().parent
    os.chdir(here)
    nb_path = here / "CRCG_Net_v3.ipynb"
    out_path = here / f"executed_{a.profile}_{a.universe}.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    log_file = here / f"crcg_v3_{a.profile}_{a.universe}" / "logs" / "run.log"
    print(f"Running {nb_path.name} with PROFILE={a.profile}, UNIVERSE={a.universe}")
    print(f"Live progress: {log_file}")
    t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(here)}})
    try:
        client.execute()
        print(f"Finished in {(time.time() - t0) / 60:.1f} min")
    except Exception as e:
        print(f"\nThe run stopped with an error after {(time.time() - t0) / 60:.1f} min:\n{e}\n"
              f"Re-running the same command resumes from the cached results.")
        raise
    finally:
        nbformat.write(nb, out_path)
        print(f"Executed notebook saved to {out_path.name}")


if __name__ == "__main__":
    main()
