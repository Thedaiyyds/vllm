import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.sample import bad_words
import base
import candidate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('out',type=Path)
    parser.add_argument('--rounds',type=int,default=8)
    parser.add_argument('--cases',nargs='+',default=['32/32','64/64','1/4'])
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--control',action='store_true',help='Run the base kernel in both alternating arms.')
    args=parser.parse_args()
    max_batch=max(int(case.split('/')[0]) for case in args.cases)
    llm=LLM(model=args.model, dtype='bfloat16', tensor_parallel_size=1, language_model_only=True,
            max_model_len=320, max_num_seqs=max_batch, max_num_batched_tokens=1024,
            gpu_memory_utilization=0.50, enable_prefix_caching=False, async_scheduling=False,
            seed=73)
    tok=llm.get_tokenizer()
    # A text generation policy filtering multi-token product and account phrases.
    prefixes=['confidential', 'private', 'restricted', 'internal', 'personal', 'sensitive', 'temporary','revoked']
    suffixes=['access token','account number','product identifier','recovery phrase',
              'contact address','tracking number','serial number','customer identifier']
    phrases=[f'{a} {b}' for b in suffixes for a in prefixes]
    base_phrases = phrases.copy()
    for domain in ('billing', 'insurance', 'procurement'):
        phrases.extend(f'{domain} {phrase}' for phrase in base_phrases)
    step=llm.llm_engine.step
    step_ends=[]
    def tracked_step(*a,**kw):
        result=step(*a,**kw)
        step_ends.append(time.perf_counter_ns())
        return result
    llm.llm_engine.step=tracked_step
    apply_calls=0
    real_arm=None
    def count(*args,**kwargs):
        nonlocal apply_calls
        apply_calls+=1
        return real_arm(*args,**kwargs)
    bad_words.apply_bad_words=count
    with args.out.open('w') as f:
        w=csv.writer(f)
        w.writerow(['batch','phrases','round','arm','elapsed_ms','after_first_step_ms','steps','kernel_calls'])
        for case in args.cases:
            batch,n=map(int,case.split('/'))
            params=SamplingParams(temperature=0,max_tokens=args.tokens,ignore_eos=True,bad_words=phrases[:n])
            params.update_from_tokenizer(tok)
            print('CASE',case,'encoded words',len(params.bad_words_token_ids), 'total word tokens',sum(map(len,params.bad_words_token_ids)),flush=True)
            prompts=[{'prompt_token_ids':tok.encode(f'Explain with an example number {k} how tides form.',add_special_tokens=False)} for k in range(batch)]
            ref=None
            for rnd in range(-2,args.rounds):
                for arm in (('A','B') if rnd%2==0 else ('B','A')):
                    real_arm=(base if arm=='A' or args.control else candidate).apply_bad_words
                    step_ends.clear(); apply_calls=0
                    torch.cuda.synchronize()
                    begin=time.perf_counter_ns()
                    res=llm.generate(prompts,params,use_tqdm=False)
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    ids=[list(x.outputs[0].token_ids) for x in res]
                    assert len(ids)==batch and all(len(row)==args.tokens for row in ids)
                    if ref is None:
                        ref=ids
                    assert ids==ref, (case,rnd,arm)
                    assert apply_calls and len(step_ends)>1,(apply_calls,len(step_ends))
                    ms=(end-begin)/1e6
                    after=(step_ends[-1]-step_ends[0])/1e6
                    w.writerow((batch,n,rnd,arm,ms,after,len(step_ends),apply_calls));f.flush()
                    print('ROUND',case,rnd,arm,round(ms,3),round(after,3),apply_calls,flush=True)
            print('IDENTICAL_GREEDY',case,batch*args.tokens,hashlib.sha256(json.dumps(ref).encode()).hexdigest(),flush=True)
    llm.llm_engine.step=step


if __name__=='__main__':
    main()
