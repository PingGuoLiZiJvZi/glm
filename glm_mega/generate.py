"""Greedy text inference on one resident PP0 + PP1 replica, without replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys

from .back import BackStage
from .bridge import Channel,ports
from .g4_replay import measured
from .inputs import ROOT
from .protocol import CONTEXT
from .runtime import devices
from .stage import Stage
from .weights import Weights


def generate(channel,streams,max_tokens,*,times=None):
    """Stream actual commits. Each request ID is the zero-based input index."""
    sessions=channel.front.sessions+channel.back.sessions
    if not 0<len(streams)<=min(s.capacity for s in sessions):
        raise ValueError("request list is empty or exceeds the offer queue")
    if any(s.users for s in sessions):
        raise ValueError("expected a fresh offer queue")
    for i,ids in enumerate(streams):
        for s in sessions:
            s.offer(i,ids,max_tokens=max_tokens)
    # A sufficient bound for pre-posting receives. With less space,
    # wait for the device's admission decision before arming a receive.
    pages=sum((min(CONTEXT,len(ids)+max_tokens-1)+127)//128 for ids in streams)
    guaranteed=pages<=min(s.page_limit for s in sessions)
    can_pair=guaranteed and min(s.slots for s in sessions)>=128
    live=set(range(len(streams)))
    counts=[0]*len(streams)
    while live:
        if can_pair and len(live)>64:
            batches=channel.pair(times=times)
        elif guaranteed:
            batches=[channel.step(times=times)]
        else:
            batches=[channel.admit(times=times)]
        for pre,_,_,feedback in batches:
            for c in feedback.commits:
                i=c.request_id
                if i not in live:
                    raise RuntimeError("commit after request completion")
                counts[i]+=int(c.token is not None)
                done=c.finished or counts[i]==max_tokens
                if done:
                    live.remove(i)
                if c.token is not None or done:
                    yield dict(batch=feedback.batch_id,graph=pre[0].batch.graph,request=i,
                               position=c.position,token=c.token,finished=done)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt",nargs="+")
    parser.add_argument("--max-tokens",type=int,default=64)
    parser.add_argument("--library",type=Path,default=Path("build/joint/libglm_mega.so"))
    parser.add_argument("--curve",type=Path,help="Complete joint report for this library")
    args=parser.parse_args()
    if not 0<args.max_tokens<=CONTEXT or len(args.prompt)>256:
        parser.error("expected 1–256 requests and 1–1048576 output tokens")
    times=None
    if args.curve:
        data=json.loads(args.curve.read_bytes())
        version=sha256(args.library.read_bytes()).hexdigest()
        if not data["complete"] or not data["full"] or data["version"]!=version:
            parser.error("curve must come from a complete run of this library")
        times,_=measured(data["reports"],version,"joint")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT,local_files_only=True)
    streams=[tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                tokenize=True,add_generation_prompt=True,return_dict=True)["input_ids"]
             for prompt in args.prompt]
    if any(not 0<len(ids)<=CONTEXT for ids in streams):
        parser.error("prompt outside model context")
    output=[[] for _ in streams]
    stdout=sys.stdout
    with redirect_stdout(sys.stderr):
        weights=Weights()
        with devices(args.library,joint=True) as ranks,ports(ranks) as mapped,ThreadPoolExecutor(2) as workers:
            left=workers.submit(Stage,ranks[:4],weights,None,joint=True)
            back=BackStage(ranks[4:],weights,joint=True)
            front=left.result()
            channel=Channel(front,back,mapped)
            try:
                list(workers.map(lambda stage:stage.start(),(front,back)))
                for event in generate(channel,streams,args.max_tokens,times=times):
                    ids=output[event["request"]]
                    if event["token"] is not None:
                        ids.append(event["token"])
                    if event["finished"]:
                        event["text"]=tokenizer.decode(ids,skip_special_tokens=True)
                    print(json.dumps(event,ensure_ascii=False),file=stdout,flush=True)
            finally:
                for stage in (front,back):
                    if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                        stage.stop()


if __name__=="__main__":
    main()
