"""Pair three randomized measurements within the same live API server."""
import argparse
import csv
import hashlib
import json
import mmap
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen


def word_lists():
    a = ["guaranteed", "unconditional", "exclusive", "automatic", "permanent", "unlimited", "immediate", "risk-free"]
    b = ["cash rewards", "interest reductions", "premium upgrades", "fee waivers", "rebate payments", "loyalty credits", "travel vouchers", "cashback bonuses"]
    c = ["purchase", "renewal", "reservation", "transaction"]
    # Exact promotional claims, used as a synthetic policy excluding long boilerplate.
    long = [f"you will receive {x} {y} on every {z} without any further fees or review" for z in c for y in b for x in a]
    return {"short64": [f"{x} {y}" for x in a for y in b], "long24": long[:24], "long192": long[:192]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("control_file", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=12)
    args = p.parse_args()
    rng = random.Random(1209)
    prompts = [f"Explain with an example number {i} how tides form." for i in range(64)]
    cases = word_lists()
    bodies = {k:json.dumps(dict(model="qwen", prompt=prompts, max_tokens=128,
                                temperature=0.0, ignore_eos=True, bad_words=v,
                                return_token_ids=True)).encode() for k,v in cases.items()}
    with args.control_file.open("r+b") as fd, mmap.mmap(fd.fileno(), 3) as state, args.out.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["case","round","arm","elapsed_ms","kernel_calls_mod_256","token_sha256"])
        for rnd in range(-2, args.rounds):
            order = list(cases)
            rng.shuffle(order)
            for case in order:
                arms = list("ABC")
                rng.shuffle(arms)
                for arm in arms:
                    use_new = int(arm == "B")  # Both A and C call the original.
                    state[0] = use_new
                    before = list(state[1:3])
                    req = Request(args.url+"/v1/completions", data=bodies[case], headers={"Content-Type":"application/json"})
                    start = time.perf_counter_ns()
                    with urlopen(req, timeout=180) as resp:
                        raw = resp.read()
                    elapsed = (time.perf_counter_ns()-start) / 1e6
                    after = list(state[1:3])
                    calls = (after[use_new]-before[use_new]) % 256
                    assert calls > 0 and before[1-use_new] == after[1-use_new], (arm,before,after)
                    data = json.loads(raw)
                    choices = sorted(data["choices"], key=lambda x: x["index"])
                    assert [x["index"] for x in choices] == list(range(64))
                    ids = [x["token_ids"] for x in choices]
                    assert all(len(row)==128 for row in ids)
                    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    writer.writerow([case,rnd,arm,elapsed,calls,digest])
                    f.flush()
                    print(case,rnd,arm,round(elapsed,2),calls,flush=True)


if __name__ == "__main__":
    main()
