"""Time the public engine on the exact input used by the native stage-cache replay."""
import gzip
import json
import statistics
import sys
from pathlib import Path

import sglang


def main():
    directory = Path(__file__).resolve().parent
    data = json.loads(gzip.decompress((directory / "sglang.json.gz").read_bytes()))
    prompt = list(map(int, (directory / "inkling-readme1024.ids").read_text().split(",")))
    history = list(map(int, (directory / "continuation.ids").read_text().split(",")))
    assert len(prompt) == 1024 and len(history) == 32
    engine = sglang.Engine(model_path=sys.argv[1], **data["config"])
    timings = []
    try:
        for request in range(8):
            response = engine.generate(input_ids=prompt, sampling_params={
                "temperature": 0, "top_p": 1, "top_k": -1, "min_p": 0,
                "sampling_seed": 42, "skip_special_tokens": False,
                "max_new_tokens": 33, "ignore_eos": True,
            })
            info = response["meta_info"]
            assert response["output_ids"][:32] == history and len(response["output_ids"]) == 33
            assert info["prompt_tokens"] == 1024 and info["completion_tokens"] == 33
            assert info.get("cached_tokens", 0) == 0
            if request:
                timings.append(info)
    finally:
        engine.shutdown()
    print(json.dumps({
        "prefill_tok_s": 1024 / statistics.median(x["prefill_latency"] for x in timings),
        "decode_tok_s": statistics.median(x["decode_throughput"] for x in timings),
        "timings": timings,
    }, indent=2))


if __name__ == "__main__":
    main()
