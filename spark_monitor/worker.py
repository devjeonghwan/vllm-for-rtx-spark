"""Start the installed vLLM CLI inside the desktop manager's process tree."""
import os
import sys


def main():
    from .job import join

    join(os.environ.pop("RTX_SPARK_MONITOR_JOB"))
    from vllm._rtx_spark.runtime.monitor.web import PROTOCOL
    from vllm.entrypoints.cli.main import main as serve

    if PROTOCOL != 1:
        raise RuntimeError("Reinstall the matching RTX Spark engine and Monitor.")
    sys.argv[0] = "vllm"
    serve()


if __name__ == "__main__":
    main()
