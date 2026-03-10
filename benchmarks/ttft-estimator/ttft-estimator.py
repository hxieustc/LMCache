# SPDX-License-Identifier: Apache-2.0
"""
Startup: 
- serving engine agnostic benchmark but example is with vllm, 
  where we can increase the max model length more by restricting
  the concurrency to 1 since this estimator will only send one request at a time
- load-format dummy to make weight loading faster and we don't care about the
  outputs only the prefill speed
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --max-model-len 130000 --port 8000 \
    --load-format dummy \
    --max-num-seqs 1

Example Usage: 
python ttft-estimator.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --host localhost --port 8000\
    --context-lengths 2000,5000,10000,20000,30000,50000,75000,100000,128000
"""

# Standard
import argparse
import time

# Third Party
from openai import OpenAI
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
import numpy as np

args = None
tokenizer = None
# the number of tokens in 10,000 "hi"s
hi_multiplier = None
context_length_ttfts = []

client = OpenAI(api_key="dummy-key", base_url="http://localhost:8000/v1")

# post an HTTP request to the /flush_cache endpoint (SGLang)
def flush_cache():
    import requests

    url = f"http://{args.host}:{args.port}/flush_cache"
    response = requests.post(url)
    if response.status_code == 200:
        return True
    else:
        print(f"Failed to flush cache. Status code: {response.status_code}")
        return False

# delete storage via the /clear_hicache_storage_backend endpoint (SGLang)
def clear_hicache_storage():
    import requests

    url = f"http://{args.host}:{args.port}/hicache/storage-backend/clear"
    response = requests.post(url)
    if response.status_code == 200:
        return True
    else:
        print(f"Failed to clear hicache storage. Status code: {response.status_code}")
        return False

def query_and_measure_ttft(prompt):
    start = time.perf_counter()
    ttft = None

    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=args.model,
        temperature=0.1,
        stream=True,
        max_completion_tokens=1,
    )

    for chunk in chat_completion:
        chunk_message = chunk.choices[0].delta.content

        if chunk_message is not None:
            if ttft is None:
                ttft = time.perf_counter()
            # print(chunk_message, end="", flush=True)

    # print("\n")
    return ttft - start

def warm_up_measurement():
    warm_up_prompt = "bye" * 50
    ttft_warmup = query_and_measure_ttft(warm_up_prompt)
    print(f"Warm up:\tISL: {len(tokenizer.encode(warm_up_prompt)):8}\tTTFT: {ttft_warmup}")

def one_round_measurement(experiment_id: int, context_length: int, rounds: int) -> float:
    """One round of measurement for a given context length."""

    number_of_his = context_length * hi_multiplier // 10_000
    # break the prefix with the enumeration
    prompt = f"exp-{experiment_id} ctx-len-{context_length}" + "hi" * number_of_his
    ttft_list = []
    isl_tokens = len(tokenizer.encode(prompt))
    
    for i in range(rounds):    
        if i == 0:
            # cold start measurement
            ttft_codestart = query_and_measure_ttft(prompt)
            continue

        ttft = query_and_measure_ttft(prompt)
        ttft_list.append(ttft)

    ttft_avg = sum(ttft_list) / len(ttft_list) if ttft_list else None
    print(f"\tcontent-length: {number_of_his}\tISL: {isl_tokens:8}\tTTFT: {ttft_codestart} {' '.join([str(t) for t in ttft_list])} avg: {ttft_avg}")

    return ttft_codestart, ttft_list, ttft_avg, isl_tokens

def main():
    global args
    
    print("Starting TTFT measurements...")

    for i, context_length in enumerate(
        map(int, (s.strip() for s in args.context_lengths.split(",")))
    ):
        print(f"\nExperiment {i+1}: Context Length = {context_length}")

        # 0. clear CPU cache and hicache storage backend
        ret = flush_cache()
        time.sleep(2)
        print("Cache flushed." if ret else "Cache flush failed.")

        ret = clear_hicache_storage()
        time.sleep(2)
        print("Hicache storage cleared." if ret else "Hicache storage clear failed.")

        # first send a dummy request
        # e.g. on vLLM the very first request sometimes has higher
        # TTFT due to kernel JIT compilation
        warm_up_measurement()

        # 1. average over multiple rounds
        ttft_codestart_before, ttft_list_before, ttft_avg_before, isl_tokens = one_round_measurement(i, context_length, args.cold_rounds)

        context_length_ttfts.append((context_length, ttft_avg_before))

        if args.flush:

            ttft_list_after = []
            ttft_avg_after = None
            
            # wait for completion of writting to cache storage backend
            time.sleep(60)

            for _ in range(args.warm_rounds):

                # 2. clear cache (radix cache + CPU cache) via flush_cache endpoint
                ret = flush_cache()
                time.sleep(2)
                print("Cache flushed." if ret else "Cache flush failed.")

                # 3. repeat (now CPU cache should be cold)
                ttft_codestart_after, _, _, _ = one_round_measurement(i, context_length, 1)
                print(f"\tTTFT after cache flush: content-length: {context_length}\tISL: {isl_tokens:8}\t{ttft_codestart_after}")
                ttft_list_after.append(ttft_codestart_after)
                ttft_avg_after = sum(ttft_list_after) / len(ttft_list_after) if ttft_list_after else None

        else:
            print(f"\tcontent-length: {context_length}\tISL: {isl_tokens:8}\tTTFT: before {ttft_codestart_before} {' '.join([str(t) for t in ttft_list_before])} avg: {ttft_avg_before} ")

        if args.key and args.key != "":
            # write to a csv file for later analysis
            with open(f"results.ttft-estimation.csv", "a") as f:
                f.write(
                    f"{args.key},{context_length},{isl_tokens},{ttft_codestart_before},{','.join([str(t) for t in ttft_list_before])}"
                )
                f.write(
                    f",{ttft_codestart_after},{','.join([str(t) for t in ttft_list_after])},{ttft_avg_after}" if args.flush else ""
                )
                f.write( "\n")

    if len(context_length_ttfts) >= 3:
        draw_quadratic_interpolation()


def set_hi_multiplier():
    global hi_multiplier
    prompt = "hi" * 10000
    hi_multiplier = len(tokenizer.encode(prompt))
    print(f'Compute hi_multiplier: tokens in 10,000 "hi\'s": {hi_multiplier}')


def parse_args():
    global tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--host", type=str, required=False, default="localhost")
    parser.add_argument("--port", type=str, required=False, default="8000")
    parser.add_argument("--context-lengths", type=str, required=False, default="1024")
    parser.add_argument("--cold-rounds", type=int, required=False, default=4, help="Number of cold-run rounds to average the TTFT over")
    parser.add_argument("--warm-rounds", type=int, required=False, default=4, help="Number of warm-run rounds to average the TTFT over, need --flush")
    parser.add_argument("--flush", action='store_true', help="flush cache, then repeat measurements")
    parser.add_argument("--key", type=str, required=False, default="", help="data recording key (primary key,secondary key)")
    return parser.parse_args()


def draw_quadratic_interpolation():
    # Note: this interpolation is completely speculative and should NOT be trusted
    # This is to visualize under the assumption that prefill is quadratic complexity
    xs = [context_length for context_length, _ in context_length_ttfts]
    ys = [ttft for _, ttft in context_length_ttfts]
    # degree 2
    coeffs = np.polyfit(xs, ys, 2)
    print(
        f"Interpolation is: Prefill Time = {coeffs[0]} * Context Length^2 +"
        f"{coeffs[1]} * Context Length + {coeffs[2]}"
    )
    quadratic = np.poly1d(coeffs)

    x_smooth = np.linspace(min(xs), max(xs), 200)
    y_smooth = quadratic(x_smooth)

    plt.scatter(xs, ys, color="red", label="Data Points")
    plt.plot(x_smooth, y_smooth, color="pink", label="Quadratic Interpolation")
    plt.legend()
    plt.xlabel("Context Length")
    plt.ylabel("TTFT (s)")
    plt.title("Quadratic Prefill Estimation")
    plt.savefig("prefill-estimation.png")


if __name__ == "__main__":
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    set_hi_multiplier()

    client.base_url = f"http://{args.host}:{args.port}/v1"

    main()
