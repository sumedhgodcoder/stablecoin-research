"""One-command reproduction.

  python main.py            run calibration, experiments, figures
  python main.py --test     run unit tests only
"""
import sys, subprocess

def run_tests():
    sys.path.insert(0, "tests")
    import test_model as t
    fns = [f for f in dir(t) if f.startswith("test_")]
    bad = []
    for f in fns:
        try:
            getattr(t, f)()
            print(f"  PASS  {f}")
        except Exception as e:
            bad.append(f); print(f"  FAIL  {f}: {type(e).__name__}")
    print(f"\n{len(fns)-len(bad)}/{len(fns)} passed")
    return 1 if bad else 0

if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(run_tests())
    print("[1/4] calibration"); subprocess.run([sys.executable, "calibration.py"])
    print("[2/4] experiments and figures"); subprocess.run([sys.executable, "experiments.py"])
    print("[3/4] exposure + wealth-loading block"); subprocess.run([sys.executable, "exposure_experiment.py"])
    print("[4/4] tests"); sys.exit(run_tests())
