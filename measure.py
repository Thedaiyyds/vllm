import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

import torch
import triton

import base
import candidate
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor, UvaBuffer


def make_case(batch, words, length, mode, drafts, heterogeneous=False):
    slots = list(reversed(range(batch)))
    vocab = 4096
    history_len = 128
    rng = random.Random(199)
    histories = [rng.choices(range(10, 128), k=history_len) for _ in slots]
    draft_ids = [rng.choices(range(10, 128), k=drafts) for _ in slots]
    lists = []
    offsets = []
    flattened = []
    for i in range(batch):
        phrases = []
        starts = [0]
        tokens = []
        count = (i * 7) % (words + 1) if heterogeneous and i != 0 else words
        for j in range(count):
            n = (j % (2 * length) + 1) if heterogeneous else length
            suffix = (histories[i] + draft_ids[i][:j % (drafts + 1)])[-(n-1):] if n > 1 else []
            phrase = list(suffix)
            if phrase and mode == 'miss':
                phrase[-1] = 1000
            if phrase and mode == 'mixed' and j % 4:
                phrase[rng.randrange(len(phrase))] = 1000
            phrase.append(200 + j % 51)
            phrases.append(phrase)
            tokens.extend(phrase)
            starts.append(len(tokens))
        lists.append(phrases)
        flattened.append(tokens + [0] * (words * 2 * length - len(tokens)))
        offsets.append(starts + [len(tokens)] * (words + 1 - len(starts)))
    dev = lambda data: torch.tensor(data, dtype=torch.int32, device='cuda')
    prompt = 3
    rows = batch * (drafts + 1)
    uva = UvaBackedTensor(batch, torch.int32)
    uva.np[:] = list(map(len, lists))
    uva.copy_to_uva()
    history_data = [[1] * prompt + h for h in histories]
    history = UvaBuffer((batch, prompt + history_len), torch.int32)
    history.cpu.copy_(torch.tensor(history_data,dtype=torch.int32))
    lens = UvaBackedTensor(batch,torch.int32)
    lens.np[:] = prompt
    lens.copy_to_uva()
    args = (dev([s for s in slots for _ in range(drafts + 1)]), dev(flattened), dev(offsets),
            uva.gpu, history.uva(), lens.gpu,
            dev([prompt + history_len] * batch), dev([t for s in slots for t in [histories[s][-1], *draft_ids[s]]]),
            dev(list(range(drafts + 1)) * batch), words)
    logits = torch.randn((rows, vocab), device='cuda')
    expected = logits.cpu()
    for index,s in enumerate(slots):
        for pos in range(drafts + 1):
            hist = histories[s] + draft_ids[s][:pos]
            for phrase in lists[s]:
                if len(phrase) == 1 or hist[-(len(phrase)-1):] == phrase[:-1]:
                    expected[index*(drafts+1)+pos,phrase[-1]] = -float('inf')
    for mod in (base,candidate):
        actual = logits.clone()
        mod.apply_bad_words(actual,*args)
        torch.testing.assert_close(actual.cpu(),expected,atol=0,rtol=0)
    return logits, args, (uva,history,lens)


def capture(fn, ops):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(ops):
            fn()
    return graph


def time_graph(graph, ops):
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(8):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (8 * ops)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    print(sys.version,torch.__version__,triton.__version__,torch.cuda.get_device_name(), flush=True)
    for b,w,n in [(4,33,5),(5,7,6),(2,65,1),(4,127,3)]:
        make_case(b,w,n,'mixed',3,True)
    print('CPU oracle passed with mixed lengths, request remapping and three draft tokens',flush=True)
    cases = [(b,w,n,'miss') for b in (1,8,32,64) for w,n in ((1,1),(4,3),(32,4),(128,1),(128,8))]
    cases += [(32,512,4,'miss'),(64,512,4,'miss'),(128,128,4,'miss'),(1,4,64,'match'),(8,32,4,'match'),(32,128,8,'match'),(32,128,8,'mixed'),(1,1,64,'match')]
    with args.out.open('w') as f:
        out=csv.writer(f)
        out.writerow(('batch','words','length','mode','round','A_us','B_us'))
        for b,w,n,mode in cases:
            logits, tensors, owner = make_case(b,w,n,mode,0)
            graphs=[capture(lambda mod=mod:mod.apply_bad_words(logits,*tensors),32) for mod in (base,candidate)]
            rounds=[]
            for i in range(9):
                times=[0,0]
                for arm in ((0,1) if i%2==0 else (1,0)):
                    times[arm]=time_graph(graphs[arm],32)
                out.writerow((b,w,n,mode,i,*times))
                rounds.append(times)
            f.flush()
            a,btime=map(statistics.median,zip(*rounds))
            print(b,w,n,mode,round(a,3),round(btime,3),round(a/btime,3),flush=True)


if __name__=='__main__':
    main()
