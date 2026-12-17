import unittest
import torch
from glm_mega.native_ties import projection_swap,projection_cutoff,exp_tie_break
from glm_mega.score_audit import detail, top


class ProjectionOrderTest(unittest.TestCase):
    def test_exponential_resolves_only_tied_cpu_cutoff(self):
        # G2/63 layer 7 row 3040. Preserve the lower ID of expert 212.
        z=torch.tensor([0.]*7+[1.0065253973007202,0.7160678505897522])
        bias=torch.tensor([15.,14.,13.,12.,11.,10.,9.,6.964670658111572,7.025269985198975])
        native=(-z.double()).exp().float()
        cpu=native.clone()
        cpu[7:]=torch.tensor([0.36548668146133423,0.4886699914932251])
        score=1/(1+cpu)+bias
        actual=1/(1+native)+bias
        order=top(score[None])
        high=dict(ranked=list(range(7))+[8,7])
        ids=top(actual[None])[0,:8]
        c=dict(ordered64=high,ordered_logits64=high,
               cpu_on_ordered_logits32=detail(ids[None],order,score[None],0))
        proof=exp_tie_break(z,bias,cpu,native,actual,ids,c)
        self.assertEqual(proof["ids"],[8,7])
        with self.assertRaises(ValueError):
            exp_tie_break(z,bias,cpu,cpu,actual,ids,c)
        with self.assertRaises(ValueError):
            exp_tie_break(z,bias,cpu,native,actual,order[0,:8],c)

    def test_exp_rounding_reproduces_only_the_same_adjacent_pair(self):
        # G1-M8191 layer 23, original experts 54 and 231 in slots 6 and 7.
        logits=torch.tensor([0.]*6+[1.0263197422027588,1.0510965585708618,0.])
        bias=torch.tensor([18.,17.,16.,15.,14.,13.,11.062909126281738,11.058125495910645,0.])
        native=(-logits.double()).exp().float()
        cpu=native.clone()
        cpu[6]=0.35832327604293823
        score=1/(1+cpu)+bias
        actual=1/(1+native)+bias
        order=top(score[None])
        high=dict(ranked=[0,1,2,3,4,5,7,6,8])
        c=dict(ordered64=high,ordered_logits64=high,
               cpu_on_ordered_logits32=detail(order[:,:8],order,score[None],0))
        proof=exp_tie_break(logits,bias,cpu,native,actual,order[0,:8],c)
        self.assertEqual(proof["ids"],[6,7])
        with self.assertRaises(ValueError):
            exp_tie_break(logits,bias,cpu,cpu,actual,order[0,:8],c)
        with self.assertRaises(ValueError):
            exp_tie_break(logits,bias,cpu,native,score,order[0,:8],c)

    def test_only_strict_eighth_and_ninth_crossing(self):
        x=torch.ones((1,1))
        w=torch.arange(9.,0.,-1.).view(-1,1)
        bias=torch.zeros(9)
        def check(perm, *, stale=False):
            logits=w.T.clone()
            logits[:,perm]=logits[:,perm[::-1]]
            scores=logits.sigmoid()
            order=top(scores)
            base=dict(ranked=list(range(9)))
            actual=dict(ranked=order[0].tolist())
            c=dict(ordered64=base,ordered_logits64=actual,
                   cpu_on_ordered_logits32=base if stale else actual)
            return projection_cutoff(x,w,bias,logits,scores,order[:,:8],0,c)
        self.assertEqual(check([7,8])["ids"],[8,7])
        with self.assertRaises(ValueError):
            check([6,8])
        with self.assertRaises(ValueError):
            check([7,8],stale=True)

    def test_canonical_cutoff_checks_stored_rank_and_scores(self):
        x=torch.ones((1,1))
        w=torch.arange(9.,0.,-1.).view(-1,1)
        bias=torch.zeros(9)
        logits=w.T.clone()
        logits[:,[7,8]]=logits[:,[8,7]]
        scores=logits.sigmoid()
        order=top(scores)
        ids=order[:,:8]
        c=dict(cpu64=dict(ranked=list(range(9))),cpu32=detail(ids,order,scores,0))
        def check():
            return projection_cutoff(x,w,bias,logits,scores,ids,0,c,canonical=True)
        self.assertEqual(check()["ids"],[8,7])
        c["cpu32"]["scores"][8]=0.
        with self.assertRaises(ValueError):
            check()

    def test_canonical_swap_requires_same_set_and_all_saved_scores(self):
        x=torch.ones((1,1))
        w=torch.arange(9.,0.,-1.).view(-1,1)
        bias=torch.zeros(9)
        def check(perm, *, stale=False):
            logits=w.T.clone()
            logits[:,perm]=logits[:,perm[::-1]]
            scores=logits.sigmoid()
            order=top(scores)
            ids=order[:,:8]
            c=dict(cpu64=dict(ranked=list(range(9))),cpu32=detail(ids,order,scores,0))
            if stale:
                c["cpu32"]["scores"][0]=0.
            return projection_swap(x,w,bias,logits,scores,ids,0,c,canonical=True)
        self.assertEqual(check([3,4])[0]["ids"],[4,3])
        with self.assertRaises(ValueError):
            check([7,8])
        with self.assertRaises(ValueError):
            check([3,4],stale=True)

    def test_only_a_reproduced_strict_inversion_inside_the_set(self):
        x=torch.ones((1,1))
        w=torch.arange(9.,0.,-1.).view(-1,1)
        bias=torch.zeros(9)
        logits=w.T.clone()
        logits[:,[6,7]]=logits[:,[7,6]]
        scores=logits.sigmoid()
        ids=top(scores)[:,:8].int()
        order=top(scores)[0].tolist()
        critical=dict(ordered64=dict(ranked=list(range(9))),
                      ordered_logits64=dict(ranked=order),
                      cpu_on_ordered_logits32=dict(ranked=order))
        pair,=projection_swap(x,w,bias,logits,scores,ids,0,critical)
        self.assertEqual(pair["ids"],[7,6])
        with self.assertRaises(ValueError):
            projection_swap(x,w,bias,w.T,scores,ids,0,critical)
        with self.assertRaises(ValueError):
            projection_swap(x,w,bias,logits,scores,ids,0,
                            dict(critical,cpu_on_ordered_logits32=critical["ordered64"]))
        other=logits.clone()
        other[:,[7,8]]=other[:,[8,7]]
        different=top(other.sigmoid())
        altered=dict(ranked=different[0].tolist())
        with self.assertRaises(ValueError):
            projection_swap(x,w,bias,other,other.sigmoid(),different[:,:8].int(),0,
                            dict(critical,ordered_logits64=altered,cpu_on_ordered_logits32=altered))
