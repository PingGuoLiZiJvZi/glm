"""CPU checks of the token log and slot writes performed before PP0 replay."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from glm_mega.prefix import seed
from glm_mega.protocol import Batch, Request
from glm_mega.reference import state_key
from glm_mega.resident import Session


class Memory:
    """Keep CPU views for DMA destinations without materializing full KV pages."""
    def __init__(self):
        self.end = 4096
        self.writes = {}

    def alloc(self, n, zero=False):
        address = self.end
        self.end += n+128
        return address

    def put(self, tensor, address=None):
        if address is None:
            address = self.alloc(tensor.nbytes)
        self.writes[address] = tensor
        return address

    def get(self, address, n, dtype):
        if address not in self.writes:
            return torch.zeros(n, dtype=dtype)
        return self.writes[address].view(dtype).flatten()[:n].clone()


def fixture(count, rows=None):
    # Deliberately keep request IDs and generations distinct from slot numbers.
    requests = [Request(100-i, 9+i, 4096, 1, True, False) for i in range(count)]
    ids = torch.arange(count, dtype=torch.int32)
    prompts = {}
    if rows:
        fresh = Request(777, 55, 0, rows-count, False, False)
        requests.append(fresh)
        stream = torch.arange(8193, dtype=torch.int32)+123
        prompts[(777,55)] = stream.tolist()
        ids = torch.cat((ids, stream[:fresh.length]))
    slots = len(requests)
    batch = Batch(23, requests)
    d = Memory()
    p = SimpleNamespace(dev=d, ids=16, ops=[], state={}, pages_by_layer={}, r=2)
    pages = sum((r.end+127)//128 for r in requests)
    p.session = Session(p, slots, pages)
    state, history = {}, {}
    for layer in range(24):
        if layer%4 == 3:
            p.pages_by_layer[layer] = (d.alloc(pages*128*1024), d.alloc(pages*32*256),
                                       d.alloc(slots*3072))
        else:
            p.state[f"{layer}.conv"] = (d.alloc(slots*2), (slots,1,1,1), torch.bfloat16)
            p.state[f"{layer}.vk"] = (d.alloc(slots*4), (slots,1), torch.float32)
    for r in requests[:count]:
        history[r.request_id,r.generation] = torch.full((r.history,), r.request_id, dtype=torch.int32)
        for layer in range(24):
            base = state_key(r, layer)
            state[base+"position"] = torch.tensor([r.history], dtype=torch.int32)
            if layer%4 == 3:
                value = torch.tensor(r.request_id, dtype=torch.bfloat16)
                state[base+"kv"] = value.expand(r.history,512)
                state[base+"pools"] = value.expand(r.history//4,128)
                state[base+"tail"] = torch.empty(0,2,128)
            else:
                value = torch.arange(4)+r.request_id
                state[base+"conv"] = value.bfloat16().view(1,1,4)
                state[base+"vk"] = value.float()
    return p, batch, state, history, ids, prompts


class SeedTest(unittest.TestCase):
    def test_restore_prompt_with_unconsumed_suffix(self):
        p,batch,state,history,_,_=fixture(1,15)
        r=replace(batch.requests[0],decode=False,length=14,offset=4096)
        batch=Batch(7,(r,))
        key=(r.request_id,r.generation)
        prompt=torch.cat((history[key],torch.arange(15,dtype=torch.int32)))
        ids=prompt[r.history:r.end]
        bad=prompt.clone()
        bad[18]+=1
        with self.assertRaisesRegex(ValueError,"token log"):
            seed(p,batch,state,history,ids,1,{key:bad},prompt_lengths={key:len(prompt)})
        self.assertFalse(p.session.users)
        seed(p,batch,state,history,ids,1,{key:prompt},prompt_lengths={key:len(prompt)})
        s=p.session
        self.assertEqual(p.dev.writes[s.owners][:4].tolist(),[1,0,4096,len(prompt)])
        self.assertEqual(p.dev.writes[s.counter][:4].tolist(),[32,1,0,0])
        self.assertEqual(p.dev.writes[s.pages][0,32],-1)
        self.assertTrue(torch.equal(p.dev.writes[s.allocations[0][0]],prompt))

    def test_mixed_129_has_two_new_streams(self):
        p,batch,state,history,ids,_=fixture(33,129)
        a=Request(501,2,0,17,False,True)
        b=Request(502,3,0,80,False,False)
        batch=Batch(0,(*batch.requests[:32],a,b))
        streams={(501,2):torch.arange(17)+172,(502,3):torch.arange(81)+301}
        lengths={(501,2):17,(502,3):81}
        packed=torch.cat((ids[:32],streams[501,2],streams[502,3][:80])).int()
        bad=packed.clone()
        bad[49]+=1
        with self.assertRaisesRegex(ValueError,"prompt does not match"):
            seed(p,batch,state,history,bad,1,streams,prompt_lengths=lengths)
        self.assertFalse(p.session.users)
        seed(p,batch,state,history,packed,1,streams,prompt_lengths=lengths)
        self.assertEqual((batch.n,batch.y,batch.graph),(129,33,256))
        self.assertEqual(p.session.users[-2:],[(501,2),(502,3)])
        for i,length in enumerate((17,81),32):
            self.assertEqual(p.dev.writes[p.session.owners+128*i][:4].tolist(),[0,-1,0,length])

    def test_long_stream_and_individual_limits(self):
        p,batch,state,history,ids,prompts=fixture(63,8192)
        prompts[777,55]=list(range(123,123+16385))
        lengths={(777,55):16385}
        limits={key:2 for key in history}
        limits[100,9]=limits[777,55]=1
        seed(p,batch,state,history,ids,limits,prompts,prompt_lengths=lengths)
        s=p.session
        self.assertEqual(len(s.users),64)
        self.assertEqual([int(p.dev.writes[s.owners+128*i][5]) for i in range(64)],
                         [1]+[2]*62+[1])
        self.assertEqual(p.dev.writes[s.allocations[63][0]].tolist(),prompts[777,55])

    def test_decode_and_mixed(self):
        for count, rows in ((1,None), (32,128), (32,8192)):
            with self.subTest(rows=rows):
                p, batch, state, history, ids, prompts = fixture(count, rows)
                if rows:
                    seed(p, batch, state, history, ids, 1, prefill_tokens=prompts)
                else:
                    seed(p, batch, state, history, ids, 1)
                s, writes = p.session, p.dev.writes
                self.assertEqual(s.users, [(r.request_id,r.generation) for r in batch.requests])
                self.assertEqual(writes[s.counter][:4].tolist(), [32*count,count,0,0])
                for slot, r in enumerate(batch.requests):
                    owner = writes[s.owners+128*slot]
                    tokens = writes[s.allocations[slot][0]]
                    page = writes[s.pages][slot]
                    if not r.decode:
                        self.assertEqual(owner[:4].tolist(), [0,-1,0,8193])
                        self.assertEqual(tokens.tolist(), prompts[r.request_id,r.generation])
                        self.assertEqual(writes[s.counter][32+slot], 0)
                        self.assertTrue((page==-1).all())
                        continue
                    self.assertEqual(owner[:4].tolist(), [1,slot,4096,4096])
                    self.assertEqual(tokens[-1], ids[slot])
                    self.assertTrue(torch.equal(tokens[:-1], history[r.request_id,r.generation]))
                    self.assertEqual(writes[s.counter][32+slot], 1)
                    self.assertEqual(page[:32].tolist(), list(range(slot*32,slot*32+32)))
                    self.assertEqual(page[32], -1)
                    kv, pools, _ = p.pages_by_layer[3]
                    self.assertEqual(writes[kv+slot*4096*1024][0,0], r.request_id)
                    self.assertEqual(writes[pools+slot*1024*256][0,0], r.request_id)
                    for field, size in (("conv",2), ("vk",4)):
                        base = p.state[f"0.{field}"][0]
                        self.assertEqual(writes[base+slot*size].item(), r.request_id+p.r)

    def test_reject_before_offer(self):
        p, batch, state, history, ids, prompts = fixture(2,128)
        stream = prompts[777,55]
        last = replace(batch.requests[-1], last=True)
        for expected, tokens, owners, logs in (
            (batch, ids, None, history),
            (batch, ids, {(777,54):stream}, history),
            (batch, ids, {(777,55):stream[:-1]}, history),
            (batch, ids.roll(1), prompts, history),
            (batch, ids, prompts, {(100,9):history[100,9], (99,9):history[99,10]}),
            (Batch(23, (*batch.requests[:-1],last)), ids, prompts, history),
        ):
            with self.assertRaises(ValueError):
                seed(p, expected, state, logs, tokens, 1, prefill_tokens=owners)
            self.assertFalse(p.session.users)
        p.session.page_limit -= 1
        with self.assertRaisesRegex(ValueError,"capacity"):
            seed(p, batch, state, history, ids, 1, prefill_tokens=prompts)
        self.assertFalse(p.session.users)
